"""
BCCL-CSA Day 4: 模型改进
改进1: Focal Loss —— 缓解类别不平衡（neutral占70%）
改进2: 跨语言对比学习 —— 中英平行句对的[CLS]embedding做InfoNCE对比学习，拉近跨语言表示

训练三个配置用于消融对比：
- baseline: CrossEntropy + MSE（复现Day2）
- focal: FocalLoss + MSE
- focal+contrastive: FocalLoss + MSE + InfoNCE对比损失
"""
import os, sys, json, time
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
CONTRASTIVE_WEIGHT = 0.1   # λ for InfoNCE
FOCAL_GAMMA = 2.0
TEMPERATURE = 0.07          # InfoNCE temperature
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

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


# ===== Focal Loss =====
class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    降低易分类样本(neutral)的权重，聚焦难分类样本(positive/negative)
    """
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # class weights tensor [3]

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ===== Datasets =====
class SingleDataset(Dataset):
    """单语言数据集，用于Task1监督训练"""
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


class ParallelDataset(Dataset):
    """中英平行句对数据集，用于对比学习。中英按index对齐（同一文本的两个语言版本）"""
    def __init__(self, zh_data, en_data, tokenizer, max_len=128):
        n = min(len(zh_data), len(en_data))
        self.zh_data = zh_data[:n]
        self.en_data = en_data[:n]
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.zh_data)
    def _encode(self, text):
        enc = self.tokenizer(text, max_length=self.max_len,
                            padding="max_length", truncation=True, return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)
    def __getitem__(self, idx):
        zh, en = self.zh_data[idx], self.en_data[idx]
        zh_ids, zh_mask = self._encode(zh["text"])
        en_ids, en_mask = self._encode(en["text"])
        return {
            "zh_input_ids": zh_ids, "zh_attention_mask": zh_mask,
            "zh_sent_label": torch.tensor(LABEL2ID[zh["sentiment"]["label"]], dtype=torch.long),
            "zh_emotion": torch.tensor([zh["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
            "en_input_ids": en_ids, "en_attention_mask": en_mask,
            "en_sent_label": torch.tensor(LABEL2ID[en["sentiment"]["label"]], dtype=torch.long),
            "en_emotion": torch.tensor([en["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
        }


# ===== Model =====
class BCCLModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, config=config, cache_dir=CACHE_DIR)
        self.sent_head = nn.Linear(config.hidden_size, 3)
        self.emo_head = nn.Linear(config.hidden_size, 7)
        # 对比学习投影头
        self.proj_head = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]  # [CLS]

    def forward(self, input_ids, attention_mask):
        pooled = self.encode(input_ids, attention_mask)
        sent_logits = self.sent_head(pooled)
        emo_probs = F.softmax(self.emo_head(pooled), dim=-1)
        return {"sent_logits": sent_logits, "sent_pred": torch.argmax(sent_logits,-1),
                "emo_probs": emo_probs, "pooled": pooled}

    def project(self, pooled):
        return F.normalize(self.proj_head(pooled), dim=-1)


def info_nce_loss(zh_emb, en_emb, temperature=0.07):
    """
    InfoNCE对比损失：中英平行句对为正样本对，batch内其他为负样本
    zh_emb, en_emb: [B, D] 已L2归一化
    """
    logits = torch.matmul(zh_emb, en_emb.T) / temperature  # [B, B]
    labels = torch.arange(zh_emb.size(0), device=zh_emb.device)
    loss_zh2en = F.cross_entropy(logits, labels)
    loss_en2zh = F.cross_entropy(logits.T, labels)
    return (loss_zh2en + loss_en2zh) / 2


# ===== Metrics =====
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


def compute_class_weights(data):
    """计算类别权重用于Focal Loss的alpha"""
    counts = [0, 0, 0]
    for item in data:
        counts[LABEL2ID[item["sentiment"]["label"]]] += 1
    total = sum(counts)
    weights = [total / (3 * c) if c > 0 else 0 for c in counts]
    return torch.tensor(weights, dtype=torch.float)


# ===== Training functions =====
def train_baseline_or_focal(train_data, dev_data, tokenizer, use_focal=False, tag=""):
    """训练 baseline(CE) 或 focal 配置（单语言监督）"""
    model = BCCLModel().to(DEVICE)
    train_loader = DataLoader(SingleDataset(train_data, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(SingleDataset(dev_data, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE)

    if use_focal:
        alpha = compute_class_weights(train_data).to(DEVICE)
        sent_criterion = FocalLoss(gamma=FOCAL_GAMMA, alpha=alpha)
    else:
        sent_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*0.1), total_steps)

    best_score = -1
    best_metrics = None
    for epoch in range(EPOCHS):
        model.train()
        for batch in tqdm(train_loader, desc=f"[{tag}] Epoch {epoch+1}/{EPOCHS}"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            sent_label = batch["sent_label"].to(DEVICE)
            emotion = batch["emotion"].to(DEVICE)

            out = model(input_ids, attention_mask)
            loss = sent_criterion(out["sent_logits"], sent_label) + EMOTION_WEIGHT * F.mse_loss(out["emo_probs"], emotion)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        dev_m = evaluate(model, dev_loader)
        print(f"  [{tag}] Epoch {epoch+1}: Dev F1={dev_m['macro_f1']:.4f}, EMOS={dev_m['emos']:.4f}, Score={dev_m['score']:.4f}")
        if dev_m["score"] > best_score:
            best_score = dev_m["score"]
            best_metrics = dev_m
            torch.save(model.state_dict(), f"output/{tag}_best.pt")
    return best_metrics


def train_focal_contrastive(zh_train, en_train, zh_dev, en_dev, tokenizer, tag="focal_contrastive"):
    """训练 focal+contrastive 配置（中英联合训练+对比学习）"""
    model = BCCLModel().to(DEVICE)
    par_loader = DataLoader(ParallelDataset(zh_train, en_train, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE, shuffle=True)
    zh_dev_loader = DataLoader(SingleDataset(zh_dev, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE)
    en_dev_loader = DataLoader(SingleDataset(en_dev, tokenizer, MAX_LENGTH), batch_size=BATCH_SIZE)

    zh_alpha = compute_class_weights(zh_train).to(DEVICE)
    en_alpha = compute_class_weights(en_train).to(DEVICE)
    zh_criterion = FocalLoss(gamma=FOCAL_GAMMA, alpha=zh_alpha)
    en_criterion = FocalLoss(gamma=FOCAL_GAMMA, alpha=en_alpha)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(par_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*0.1), total_steps)

    best_avg = -1
    best_zh, best_en = None, None
    for epoch in range(EPOCHS):
        model.train()
        for batch in tqdm(par_loader, desc=f"[{tag}] Epoch {epoch+1}/{EPOCHS}"):
            zh_ids = batch["zh_input_ids"].to(DEVICE)
            zh_mask = batch["zh_attention_mask"].to(DEVICE)
            zh_lbl = batch["zh_sent_label"].to(DEVICE)
            zh_emo = batch["zh_emotion"].to(DEVICE)
            en_ids = batch["en_input_ids"].to(DEVICE)
            en_mask = batch["en_attention_mask"].to(DEVICE)
            en_lbl = batch["en_sent_label"].to(DEVICE)
            en_emo = batch["en_emotion"].to(DEVICE)

            zh_out = model(zh_ids, zh_mask)
            en_out = model(en_ids, en_mask)

            # 监督损失（中英各自）
            sup_loss = (zh_criterion(zh_out["sent_logits"], zh_lbl) + EMOTION_WEIGHT * F.mse_loss(zh_out["emo_probs"], zh_emo)
                        + en_criterion(en_out["sent_logits"], en_lbl) + EMOTION_WEIGHT * F.mse_loss(en_out["emo_probs"], en_emo))

            # 对比损失（中英平行句对对齐）
            zh_proj = model.project(zh_out["pooled"])
            en_proj = model.project(en_out["pooled"])
            contrast_loss = info_nce_loss(zh_proj, en_proj, TEMPERATURE)

            loss = sup_loss + CONTRASTIVE_WEIGHT * contrast_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        zh_m = evaluate(model, zh_dev_loader)
        en_m = evaluate(model, en_dev_loader)
        avg = (zh_m["score"] + en_m["score"]) / 2
        print(f"  [{tag}] Epoch {epoch+1}: ZH Score={zh_m['score']:.4f}, EN Score={en_m['score']:.4f}, Avg={avg:.4f}")
        if avg > best_avg:
            best_avg = avg
            best_zh, best_en = zh_m, en_m
            torch.save(model.state_dict(), f"output/{tag}_best.pt")
    return best_zh, best_en


# ===== Main =====
if __name__ == "__main__":
    print("="*60)
    print("BCCL-CSA Day 4: 模型改进 (Focal Loss + 跨语言对比学习)")
    print("="*60)
    print(f"Device: {DEVICE}")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    os.makedirs("output", exist_ok=True)

    zh_train = load_jsonl("data/task1/zh_train.jsonl")
    zh_dev = load_jsonl("data/task1/zh_dev.jsonl")
    en_train = load_jsonl("data/task1/en_train.jsonl")
    en_dev = load_jsonl("data/task1/en_dev.jsonl")

    ablation = {}

    # ===== 改进1: Focal Loss (中文) =====
    print("\n" + "="*60)
    print("[改进1] Focal Loss — 中文模型")
    print("="*60)
    zh_focal = train_baseline_or_focal(zh_train, zh_dev, tokenizer, use_focal=True, tag="zh_focal")
    ablation["zh_focal"] = zh_focal

    # ===== 改进1: Focal Loss (英文) =====
    print("\n" + "="*60)
    print("[改进1] Focal Loss — 英文模型")
    print("="*60)
    en_focal = train_baseline_or_focal(en_train, en_dev, tokenizer, use_focal=True, tag="en_focal")
    ablation["en_focal"] = en_focal

    # ===== 改进2: Focal + 跨语言对比学习 =====
    print("\n" + "="*60)
    print("[改进2] Focal Loss + 跨语言对比学习 — 中英联合")
    print("="*60)
    fc_zh, fc_en = train_focal_contrastive(zh_train, en_train, zh_dev, en_dev, tokenizer, tag="focal_contrastive")
    ablation["focal_contrastive_zh"] = fc_zh
    ablation["focal_contrastive_en"] = fc_en

    # ===== 保存与对比 =====
    with open("output/day4_ablation.json", "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("DAY 4 消融对比汇总")
    print("="*60)

    # 加载Day2 baseline作对比
    baseline = json.load(open("output/day3_results.json", encoding="utf-8"))
    print(f"\n{'配置':<28} {'Macro-F1':>10} {'EMOS':>8} {'Score':>8}")
    print("-"*58)
    print(f"{'ZH baseline (Day2 CE)':<28} {baseline['zh2zh']['macro_f1']:>10.4f} {baseline['zh2zh']['emos']:>8.4f} {baseline['zh2zh']['score']:>8.4f}")
    print(f"{'ZH + Focal Loss':<28} {zh_focal['macro_f1']:>10.4f} {zh_focal['emos']:>8.4f} {zh_focal['score']:>8.4f}")
    print(f"{'ZH + Focal + Contrastive':<28} {fc_zh['macro_f1']:>10.4f} {fc_zh['emos']:>8.4f} {fc_zh['score']:>8.4f}")
    print("-"*58)
    print(f"{'EN baseline (Day2 CE)':<28} {baseline['en2en']['macro_f1']:>10.4f} {baseline['en2en']['emos']:>8.4f} {baseline['en2en']['score']:>8.4f}")
    print(f"{'EN + Focal Loss':<28} {en_focal['macro_f1']:>10.4f} {en_focal['emos']:>8.4f} {en_focal['score']:>8.4f}")
    print(f"{'EN + Focal + Contrastive':<28} {fc_en['macro_f1']:>10.4f} {fc_en['emos']:>8.4f} {fc_en['score']:>8.4f}")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} minutes")
    print("模型已保存: output/zh_focal_best.pt, en_focal_best.pt, focal_contrastive_best.pt")
