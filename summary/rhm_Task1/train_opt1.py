"""
OPT-1: WeightedRandomSampler — 解决类别采样不平衡
基于 quick_train.py，新增：
  - WeightedRandomSampler：让每个 batch 中三类标签趋于均匀
  - 早停（patience=2）：防止过拟合
其余超参与 Day2 baseline 完全一致，方便直接对比分数。
"""
import os, sys, json, time
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
from tqdm import tqdm

# ===== Config（与 Day2 baseline 完全一致）=====
MODEL_NAME = "xlm-roberta-base"
CACHE_DIR = "./model_cache"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 5
LR = 2e-5
EMOTION_WEIGHT = 1.0
PATIENCE = 2          # 早停：dev score 连续 PATIENCE 轮不提升则停止
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l:i for i,l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i:l for i,l in enumerate(SENTIMENT_LABELS)}

# ===== Data =====
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

class BCCLDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(
            item["text"], max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "sent_label": torch.tensor(LABEL2ID[item["sentiment"]["label"]], dtype=torch.long),
            "emotion": torch.tensor([item["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
        }

# ===== OPT-1 核心：构建 WeightedRandomSampler =====
def build_weighted_sampler(data):
    """
    对每个样本按类别频率赋予逆频率权重。
    neutral 占 70% → 权重低；positive/negative 占 15% → 权重高。
    这样每个 batch 中三类样本数量趋于均匀。
    """
    labels = [LABEL2ID[item["sentiment"]["label"]] for item in data]
    class_counts = Counter(labels)
    total = len(labels)
    # 逆频率权重：类别越少，权重越大
    class_weights = {cls: total / (len(class_counts) * cnt) for cls, cnt in class_counts.items()}
    sample_weights = [class_weights[lbl] for lbl in labels]

    print(f"  类别分布: { {SENTIMENT_LABELS[k]: v for k, v in class_counts.items()} }")
    print(f"  采样权重: { {SENTIMENT_LABELS[k]: f'{v:.3f}' for k, v in class_weights.items()} }")

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True   # 允许重复采样少数类
    )

# ===== Model（与 Day2 完全一致）=====
class BCCLModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, config=config, cache_dir=CACHE_DIR, local_files_only=True)
        self.sent_head = nn.Linear(config.hidden_size, 3)
        self.emo_head = nn.Linear(config.hidden_size, 7)

    def forward(self, input_ids, attention_mask, sent_label=None, emotion=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0, :]
        sent_logits = self.sent_head(pooled)
        emo_probs = F.softmax(self.emo_head(pooled), dim=-1)
        loss = None
        if sent_label is not None and emotion is not None:
            loss = F.cross_entropy(sent_logits, sent_label) + EMOTION_WEIGHT * F.mse_loss(emo_probs, emotion)
        return {"loss": loss, "sent_pred": torch.argmax(sent_logits, -1), "emo_probs": emo_probs}

# ===== Metrics（与 Day2 完全一致）=====
def compute_metrics(true_labels, pred_labels, true_emotions, pred_emotions):
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(true_labels, pred_labels)
    te = np.array(true_emotions); pe = np.array(pred_emotions)
    tn = te / (te.sum(1, keepdims=True) + 1e-8)
    pn = pe / (pe.sum(1, keepdims=True) + 1e-8)
    vss = float(np.mean([max(0, cosine_similarity(tn[i:i+1], pn[i:i+1])[0][0]) for i in range(len(tn))]))
    lmr = float(np.mean(np.argmax(te, 1) == np.argmax(pe, 1)))
    m = (tn + pn) / 2
    jsd = (np.sum(tn * np.log((tn + 1e-8) / (m + 1e-8)), 1) +
           np.sum(pn * np.log((pn + 1e-8) / (m + 1e-8)), 1)) / 2
    edr = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos = (vss + lmr + edr) / 3
    score = macro_f1 * 0.5 + emos * 0.3 + acc * 0.2
    return {"macro_f1": macro_f1, "accuracy": acc, "vss": vss,
            "lmr": lmr, "edr": edr, "emos": emos, "score": score}

# ===== Main =====
print("=" * 60)
print("OPT-1: WeightedRandomSampler + 早停")
print("=" * 60)

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True)
print(f"Tokenizer loaded ({time.time()-t0:.1f}s)")

zh_train_data = load_jsonl("data/task1/zh_train.jsonl")
zh_dev_data   = load_jsonl("data/task1/zh_dev.jsonl")
en_train_data = load_jsonl("data/task1/en_train.jsonl")
en_dev_data   = load_jsonl("data/task1/en_dev.jsonl")
print(f"Data: zh_train={len(zh_train_data)}, zh_dev={len(zh_dev_data)}, "
      f"en_train={len(en_train_data)}, en_dev={len(en_dev_data)}")

results = {}

for lang, train_data, dev_data in [("zh", zh_train_data, zh_dev_data),
                                    ("en", en_train_data, en_dev_data)]:
    print(f"\n{'='*60}")
    print(f"Training {lang.upper()} — OPT-1 (WeightedSampler + EarlyStopping)")
    print(f"{'='*60}")

    model = BCCLModel().to(DEVICE)
    train_ds = BCCLDataset(train_data, tokenizer, MAX_LENGTH)
    dev_ds   = BCCLDataset(dev_data,   tokenizer, MAX_LENGTH)

    # OPT-1：用 WeightedRandomSampler 替代 shuffle=True
    sampler = build_weighted_sampler(train_data)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    dev_loader   = DataLoader(dev_ds,   batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_score = -1
    no_improve = 0
    history = []

    for epoch in range(EPOCHS):
        # Train
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        all_emo_preds, all_emo_labels = [], []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [{lang}]"):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            sent_label     = batch["sent_label"].to(DEVICE)
            emotion        = batch["emotion"].to(DEVICE)

            out = model(input_ids, attention_mask, sent_label, emotion)
            optimizer.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += out["loss"].item()
            all_preds.extend(out["sent_pred"].tolist())
            all_labels.extend(batch["sent_label"].tolist())
            all_emo_preds.extend(out["emo_probs"].detach().tolist())
            all_emo_labels.extend(batch["emotion"].tolist())

        train_m = compute_metrics(all_labels, all_preds, all_emo_labels, all_emo_preds)
        train_m["loss"] = total_loss / len(train_loader)

        # Eval
        model.eval()
        ev_preds, ev_labels = [], []
        ev_emo_preds, ev_emo_labels = [], []
        with torch.no_grad():
            for batch in dev_loader:
                out = model(batch["input_ids"].to(DEVICE),
                            batch["attention_mask"].to(DEVICE))
                ev_preds.extend(out["sent_pred"].tolist())
                ev_labels.extend(batch["sent_label"].tolist())
                ev_emo_preds.extend(out["emo_probs"].tolist())
                ev_emo_labels.extend(batch["emotion"].tolist())

        dev_m = compute_metrics(ev_labels, ev_preds, ev_emo_labels, ev_emo_preds)
        history.append({"epoch": epoch+1, "train": train_m, "dev": dev_m})

        print(f"  Epoch {epoch+1}: Train Score={train_m['score']:.4f} | "
              f"Dev F1={dev_m['macro_f1']:.4f} EMOS={dev_m['emos']:.4f} Score={dev_m['score']:.4f}")

        if dev_m["score"] > best_score:
            best_score = dev_m["score"]
            no_improve = 0
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), f"output/{lang}_opt1_best.pt")
            print(f"  => New best! Score={best_score:.4f} — saved to output/{lang}_opt1_best.pt")
        else:
            no_improve += 1
            print(f"  => No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"  => Early stopping triggered at epoch {epoch+1}")
                break

    results[lang] = {"best_score": best_score, "history": history}

# ===== Summary =====
print("\n" + "=" * 60)
print("OPT-1 COMPLETE — 与 Day2 Baseline 对比")
print("=" * 60)
baseline = {"zh": 0.6462, "en": 0.6310}
for lang in ["zh", "en"]:
    b = baseline[lang]
    s = results[lang]["best_score"]
    delta = s - b
    sign = "↑" if delta > 0 else "↓"
    print(f"  {lang.upper()}: Baseline={b:.4f} → OPT-1={s:.4f}  ({sign}{abs(delta):.4f})")

with open("output/opt1_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nResults saved to output/opt1_results.json")
print(f"Total time: {(time.time()-t0)/60:.1f} minutes")
