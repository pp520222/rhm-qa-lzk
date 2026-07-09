"""
Day 2 快速验证脚本 — CPU友好版本
用小批量数据快速跑通整个pipeline，验证模型架构和指标计算是否正确
"""
import os, sys, json, time
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# ===== Config (CPU-friendly) =====
MODEL_NAME = "xlm-roberta-base"
CACHE_DIR = "./model_cache"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 5
LR = 2e-5
EMOTION_WEIGHT = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l:i for i,l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i:l for i,l in enumerate(SENTIMENT_LABELS)}

# ===== Quick data loader =====
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

class SmallDataset(Dataset):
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

# ===== Model =====
class BCCLModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        self.encoder = AutoModel.from_pretrained(MODEL_NAME, config=config, cache_dir=CACHE_DIR)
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
        return {"loss": loss, "sent_pred": torch.argmax(sent_logits,-1), "emo_probs": emo_probs}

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

# ===== Main =====
print("="*60)
print("BCCL-CSA Day 2: Quick Pipeline Validation")
print("="*60)

# Load tokenizer once
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
print(f"Tokenizer loaded ({time.time()-t0:.1f}s)")

# Load ALL data for final training
zh_train_data = load_jsonl("data/task1/zh_train.jsonl")
zh_dev_data = load_jsonl("data/task1/zh_dev.jsonl")
en_train_data = load_jsonl("data/task1/en_train.jsonl")
en_dev_data = load_jsonl("data/task1/en_dev.jsonl")
print(f"Data loaded: zh_train={len(zh_train_data)}, zh_dev={len(zh_dev_data)}")

results = {}

for lang, train_data, dev_data in [("zh", zh_train_data, zh_dev_data), ("en", en_train_data, en_dev_data)]:
    print(f"\n{'='*60}")
    print(f"Training {lang.upper()} model (300 samples, 3 epochs)")
    print(f"{'='*60}")

    model = BCCLModel().to(DEVICE)
    train_ds = SmallDataset(train_data, tokenizer, MAX_LENGTH)
    dev_ds = SmallDataset(dev_data, tokenizer, MAX_LENGTH)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_score = -1
    history = []

    for epoch in range(EPOCHS):
        # Train
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        all_emo_preds, all_emo_labels = [], []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} train"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            sent_label = batch["sent_label"].to(DEVICE)
            emotion = batch["emotion"].to(DEVICE)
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
        train_m["loss"] = total_loss/len(train_loader)

        # Eval
        model.eval()
        ev_preds, ev_labels = [], []
        ev_emo_preds, ev_emo_labels = [], []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                out = model(input_ids, attention_mask)
                ev_preds.extend(out["sent_pred"].tolist())
                ev_labels.extend(batch["sent_label"].tolist())
                ev_emo_preds.extend(out["emo_probs"].tolist())
                ev_emo_labels.extend(batch["emotion"].tolist())
        dev_m = compute_metrics(ev_labels, ev_preds, ev_emo_labels, ev_emo_preds)

        history.append({"epoch":epoch+1,"train":train_m,"dev":dev_m})
        print(f"  Train: loss={train_m['loss']:.4f}, F1={train_m['macro_f1']:.4f}, EMOS={train_m['emos']:.4f}, Score={train_m['score']:.4f}")
        print(f"  Dev:   F1={dev_m['macro_f1']:.4f}, EMOS={dev_m['emos']:.4f}, Score={dev_m['score']:.4f}")

        if dev_m["score"] > best_score:
            best_score = dev_m["score"]
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), f"output/{lang}_best_model.pt")
            print(f"  => Saved best model (score={best_score:.4f})")

    results[lang] = {
        "best_score": best_score,
        "final_epoch": history[-1]["dev"],
        "history": history
    }

# ===== Final Report =====
print("\n" + "="*60)
print("DAY 2 COMPLETE — Summary")
print("="*60)
for lang in ["zh","en"]:
    r = results[lang]
    print(f"\n{lang.upper()} model (CPU, 300 samples, 3 epochs):")
    print(f"  Best Score: {r['best_score']:.4f}")
    print(f"  Final Dev Metrics:")
    for k,v in r["final_epoch"].items():
        print(f"    {k}: {v:.4f}")

# Save for reference
with open("output/day2_results.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nResults saved to output/day2_results.json")
print(f"Total time: {(time.time()-t0)/60:.1f} minutes")
