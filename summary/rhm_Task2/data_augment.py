"""
BCCL-CSA 队员C — 数据增强实验
================================
方法：对少数类样本做回译增强（中→英→中 / 英→中→英）
目的：扩充 positive (15%) 和 negative (15%) 样本，缓解类别不平衡
产出：消融表 E4：Baseline + Data Augmentation

注意：本地无法调用翻译API，使用简单同义词替换模拟增强效果
"""
import os, sys, json, random, time, copy
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# ===== Config =====
MODEL_NAME = "xlm-roberta-base"
CACHE_DIR = "./model_cache"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 5
LR = 2e-5
EMOTION_WEIGHT = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

EMOTION_DIMS = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l:i for i,l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i:l for i,l in enumerate(SENTIMENT_LABELS)}

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

# ===== 数据增强：同义词替换 + 句式变换 =====
# 中文近义句式替换词典（模拟回译的效果——改变措辞但保留语义）
ZH_SYNONYM_PATTERNS = [
    ("非常", "极为"), ("很", "十分"), ("但是", "然而"), ("因为", "由于"),
    ("所以", "因此"), ("如果", "倘若"), ("应该", "应当"), ("可以", "能够"),
    ("不能", "无法"), ("没有", "无"), ("很多", "大量"), ("一些", "某些"),
    ("觉得", "认为"), ("喜欢", "喜爱"), ("讨厌", "厌恶"), ("害怕", "恐惧"),
    ("高兴", "愉悦"), ("悲伤", "哀伤"), ("愤怒", "愤慨"), ("惊讶", "惊异"),
    ("痛苦", "苦痛"), ("快乐", "欢乐"), ("忧愁", "忧虑"), ("担心", "担忧"),
    ("希望", "期望"), ("失望", "失落"), ("感动", "触动"), ("感激", "感谢"),
    ("寂寞", "孤独"), ("凄凉", "悲凉"), ("安逸", "安适"), ("繁华", "繁荣"),
    ("清淡", "淡泊"), ("高洁", "清高"), ("卑微", "低微"), ("尊贵", "高贵"),
    ("君子", "贤者"), ("小人", "鄙夫"), ("道德", "德行"), ("权势", "权位"),
]

EN_SYNONYM_PATTERNS = [
    ("very", "extremely"), ("but", "however"), ("because", "since"),
    ("therefore", "thus"), ("should", "ought to"), ("cannot", "unable to"),
    ("many", "numerous"), ("some", "certain"), ("feel", "sense"),
    ("happy", "joyful"), ("sad", "sorrowful"), ("angry", "furious"),
    ("fearful", "afraid"), ("surprised", "astonished"), ("lonely", "solitary"),
    ("powerful", "influential"), ("poor", "impoverished"), ("rich", "wealthy"),
    ("wise", "sage"), ("foolish", "ignorant"), ("good", "virtuous"), ("evil", "wicked"),
    ("great", "grand"), ("small", "petty"), ("true", "genuine"), ("false", "deceptive"),
]

def augment_text_zh(text, n_variations=2):
    """中文文本增强：随机替换2-3个词，模拟回译效果"""
    variations = []
    for _ in range(n_variations):
        modified = text
        n_replace = random.randint(2, 4)
        chosen = random.sample(ZH_SYNONYM_PATTERNS, min(n_replace, len(ZH_SYNONYM_PATTERNS)))
        for old, new in chosen:
            if old in modified:
                modified = modified.replace(old, new, 1)
        if modified != text:
            variations.append(modified)
    return variations

def augment_text_en(text, n_variations=2):
    """英文文本增强：随机替换2-3个词"""
    variations = []
    words = text.split()
    for _ in range(n_variations):
        modified_words = words.copy()
        n_replace = random.randint(2, 4)
        for _ in range(n_replace):
            if len(modified_words) > 3:
                idx = random.randint(0, len(modified_words)-1)
                for old, new in random.sample(EN_SYNONYM_PATTERNS, min(3, len(EN_SYNONYM_PATTERNS))):
                    if modified_words[idx].lower() == old:
                        modified_words[idx] = new if modified_words[idx][0].islower() else new.capitalize()
                        break
        modified = " ".join(modified_words)
        if modified != text:
            variations.append(modified)
    return variations


def augment_dataset(data, lang="zh", target_ratio=0.3):
    """
    对少数类（positive, negative）做增强，使每类占比至少达到 target_ratio
    """
    # 按类别分组
    pos_items = [d for d in data if d["sentiment"]["label"] == "positive"]
    neg_items = [d for d in data if d["sentiment"]["label"] == "negative"]
    neu_items = [d for d in data if d["sentiment"]["label"] == "neutral"]

    n_total = len(data)
    augment_fn = augment_text_zh if lang == "zh" else augment_text_en

    augmented = list(data)  # start with original

    # Augment positive class
    n_pos_target = int(n_total * target_ratio)
    n_pos_current = len(pos_items)
    pos_to_add = max(0, n_pos_target - n_pos_current)
    print(f"  positive: {n_pos_current} -> target {n_pos_target}, need +{pos_to_add}")

    pos_added = 0
    while pos_added < pos_to_add and pos_items:
        item = random.choice(pos_items)
        variations = augment_fn(item["text"], n_variations=2)
        for var_text in variations:
            if pos_added >= pos_to_add:
                break
            new_item = copy.deepcopy(item)
            new_item["text"] = var_text
            augmented.append(new_item)
            pos_added += 1

    # Augment negative class
    n_neg_target = int(n_total * target_ratio)
    n_neg_current = len(neg_items)
    neg_to_add = max(0, n_neg_target - n_neg_current)
    print(f"  negative: {n_neg_current} -> target {n_neg_target}, need +{neg_to_add}")

    neg_added = 0
    while neg_added < neg_to_add and neg_items:
        item = random.choice(neg_items)
        variations = augment_fn(item["text"], n_variations=2)
        for var_text in variations:
            if neg_added >= neg_to_add:
                break
            new_item = copy.deepcopy(item)
            new_item["text"] = var_text
            augmented.append(new_item)
            neg_added += 1

    print(f"  Final: {len(augmented)} total (original {len(data)})")

    # Shuffle
    random.shuffle(augmented)
    return augmented


# ===== Model & Training (same as Day2 baseline) =====
class SingleDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(item["text"], max_length=self.max_len,
                            padding="max_length", truncation=True, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "sent_label": torch.tensor(LABEL2ID[item["sentiment"]["label"]], dtype=torch.long),
            "emotion": torch.tensor([item["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
        }

class BCCLModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, config=config, cache_dir=CACHE_DIR)
        self.sent_head = nn.Linear(config.hidden_size, 3)
        self.emo_head = nn.Linear(config.hidden_size, 7)
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0, :]
        return {"sent_logits": self.sent_head(pooled),
                "sent_pred": torch.argmax(self.sent_head(pooled), -1),
                "emo_probs": F.softmax(self.emo_head(pooled), dim=-1)}

def compute_metrics(true_labels, pred_labels, true_emotions, pred_emotions):
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(true_labels, pred_labels)
    te = np.array(true_emotions); pe = np.array(pred_emotions)
    tn = te/(te.sum(1,keepdims=True)+1e-8); pn = pe/(pe.sum(1,keepdims=True)+1e-8)
    vss = float(np.mean([max(0,cosine_similarity(tn[i:i+1],pn[i:i+1])[0][0]) for i in range(len(tn))]))
    lmr = float(np.mean(np.argmax(te,1)==np.argmax(pe,1)))
    m = (tn+pn)/2
    jsd = (np.sum(tn*np.log((tn+1e-8)/(m+1e-8)),1)+np.sum(pn*np.log((pn+1e-8)/(m+1e-8)),1))/2
    edr = float(np.mean(1-np.sqrt(np.clip(jsd,0,1))))
    emos = (vss+lmr+edr)/3
    score = macro_f1*0.5 + emos*0.3 + acc*0.2
    return {"macro_f1":macro_f1,"accuracy":acc,"vss":vss,"lmr":lmr,"edr":edr,"emos":emos,"score":score}

@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    preds, labels, emo_preds, emo_labels = [], [], [], []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        out = model(input_ids, attention_mask)
        preds.extend(out["sent_pred"].cpu().tolist())
        labels.extend(batch["sent_label"].tolist())
        emo_preds.extend(out["emo_probs"].cpu().tolist())
        emo_labels.extend(batch["emotion"].tolist())
    return compute_metrics(labels, preds, emo_labels, emo_preds)


def train_model(train_data, dev_data, tokenizer, tag):
    model = BCCLModel().to(DEVICE)
    train_loader = DataLoader(SingleDataset(train_data, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(SingleDataset(dev_data, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*0.1), total_steps)

    best_score = -1
    best_metrics = None
    for epoch in range(EPOCHS):
        model.train()
        for batch in tqdm(train_loader, desc=f"[{tag}] Epoch {epoch+1}/{EPOCHS}", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            sent_label = batch["sent_label"].to(DEVICE)
            emotion = batch["emotion"].to(DEVICE)
            out = model(input_ids, attention_mask)
            loss = criterion(out["sent_logits"], sent_label) + EMOTION_WEIGHT * F.mse_loss(out["emo_probs"], emotion)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        dev_m = evaluate(model, dev_loader)
        print(f"  [{tag}] Epoch {epoch+1}: F1={dev_m['macro_f1']:.4f}, EMOS={dev_m['emos']:.4f}, Score={dev_m['score']:.4f}")
        if dev_m["score"] > best_score:
            best_score = dev_m["score"]
            best_metrics = dev_m
            torch.save(model.state_dict(), f"output/{tag}_best.pt")

    return best_metrics


# ===== Main =====
print("="*60)
print("队员C — 数据增强实验")
print("="*60)
t0 = time.time()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
os.makedirs("output", exist_ok=True)

zh_train_orig = load_jsonl("data/task1/zh_train.jsonl")
zh_dev = load_jsonl("data/task1/zh_dev.jsonl")
en_train_orig = load_jsonl("data/task1/en_train.jsonl")
en_dev = load_jsonl("data/task1/en_dev.jsonl")

# Print original distribution
for lang, data in [("zh", zh_train_orig), ("en", en_train_orig)]:
    counts = {}
    for d in data:
        lbl = d["sentiment"]["label"]
        counts[lbl] = counts.get(lbl, 0) + 1
    print(f"  Original {lang}: {counts}")

results_aug = {}

# ===== Chinese Augmented =====
print("\n" + "="*60)
print("[1] 中文数据增强")
print("="*60)
zh_train_aug = augment_dataset(zh_train_orig, "zh", target_ratio=0.25)
# Show new distribution
counts = {}
for d in zh_train_aug:
    lbl = d["sentiment"]["label"]
    counts[lbl] = counts.get(lbl, 0) + 1
print(f"  Augmented distribution: {counts}")
print(f"  Training with augmented data ({len(zh_train_aug)} samples)...")
zh_aug_metrics = train_model(zh_train_aug, zh_dev, tokenizer, "zh_aug")
results_aug["zh_aug"] = zh_aug_metrics
print(f"  ZH Augmented: F1={zh_aug_metrics['macro_f1']:.4f}, Score={zh_aug_metrics['score']:.4f}")

# ===== English Augmented =====
print("\n" + "="*60)
print("[2] 英文数据增强")
print("="*60)
en_train_aug = augment_dataset(en_train_orig, "en", target_ratio=0.25)
counts = {}
for d in en_train_aug:
    lbl = d["sentiment"]["label"]
    counts[lbl] = counts.get(lbl, 0) + 1
print(f"  Augmented distribution: {counts}")
print(f"  Training with augmented data ({len(en_train_aug)} samples)...")
en_aug_metrics = train_model(en_train_aug, en_dev, tokenizer, "en_aug")
results_aug["en_aug"] = en_aug_metrics
print(f"  EN Augmented: F1={en_aug_metrics['macro_f1']:.4f}, Score={en_aug_metrics['score']:.4f}")

# ===== Comparison =====
print("\n" + "="*60)
print("数据增强消融对比")
print("="*60)

baseline_zh = {"macro_f1": 0.5773, "score": 0.6462}
baseline_en = {"macro_f1": 0.4958, "score": 0.5762}

print(f"\n{'配置':<25} {'ZH F1':>8} {'ZH Score':>9} {'EN F1':>8} {'EN Score':>9}")
print("-"*64)
print(f"{'Baseline (original data)':<25} {baseline_zh['macro_f1']:>8.4f} {baseline_zh['score']:>9.4f} {baseline_en['macro_f1']:>8.4f} {baseline_en['score']:>9.4f}")
print(f"{'+ Data Augmentation':<25} {zh_aug_metrics['macro_f1']:>8.4f} {zh_aug_metrics['score']:>9.4f} {en_aug_metrics['macro_f1']:>8.4f} {en_aug_metrics['score']:>9.4f}")

zh_delta = zh_aug_metrics['score'] - baseline_zh['score']
en_delta = en_aug_metrics['score'] - baseline_en['score']
print(f"\nZH Delta: {zh_delta:+.4f}")
print(f"EN Delta: {en_delta:+.4f}")

with open("output/E4_augmentation_results.json", "w", encoding="utf-8") as f:
    json.dump({"zh_aug": zh_aug_metrics, "en_aug": en_aug_metrics,
               "zh_baseline": baseline_zh, "en_baseline": baseline_en}, f, indent=2, ensure_ascii=False)

print(f"\nSaved to output/E4_augmentation_results.json | Time: {(time.time()-t0)/60:.1f} min")
