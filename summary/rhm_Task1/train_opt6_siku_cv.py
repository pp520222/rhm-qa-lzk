"""
OPT-6: SikuRoBERTa + 3折交叉验证
====================================
底座：SIKU-BERT/sikuroberta（《四库全书》专用预训练）
策略：3折分层交叉验证（StratifiedKFold），确保每折类别比例一致
改进：
  - 从本地 snapshot 直接加载（绕过 PyTorch 2.5.1 .bin 限制）
  - 3折CV 等效于数据量扩大3倍，显著降低方差
  - 每折训练结束后评测 dev，取3折平均分和最优模型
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
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

# ===== 路径配置 =====
CACHE_DIR = "./model_cache"
SIKU_SNAP_CONFIG = os.path.join(
    CACHE_DIR,
    "models--SIKU-BERT--sikuroberta",
    "snapshots",
    "bb25260d5c321924fe4fb353c09191c0aaf5c5c6"   # config.json + vocab.txt
)
SIKU_SNAP_MODEL = os.path.join(
    CACHE_DIR,
    "models--SIKU-BERT--sikuroberta",
    "snapshots",
    "63a5aed2491557e3a18b43c65a7826deae3b3030"    # model.safetensors
)
XLM_MODEL_NAME = "xlm-roberta-base"  # 英文保持不变

# ===== 超参 =====
MAX_LENGTH_ZH = 64
MAX_LENGTH_EN = 128
BATCH_SIZE    = 8
EPOCHS        = 5
LR            = 2e-5
EMOTION_WEIGHT= 1.0
PATIENCE      = 2     # 早停
N_FOLDS       = 3     # 3折CV
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS     = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(SENTIMENT_LABELS)}


# ===== Data =====
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class BCCLDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data, self.tokenizer, self.max_len = data, tokenizer, max_len

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc  = self.tokenizer(
            item["text"], max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "sent_label": torch.tensor(LABEL2ID[item["sentiment"]["label"]], dtype=torch.long),
            "emotion":    torch.tensor([item["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
        }


# ===== Model =====
class BCCLModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder   = encoder
        h = encoder.config.hidden_size
        self.sent_head = nn.Linear(h, 3)
        self.emo_head  = nn.Linear(h, 7)

    def forward(self, input_ids, attention_mask, sent_label=None, emotion=None):
        out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0, :]
        sent_logits = self.sent_head(pooled)
        emo_probs   = F.softmax(self.emo_head(pooled), dim=-1)
        loss = None
        if sent_label is not None and emotion is not None:
            loss = (F.cross_entropy(sent_logits, sent_label)
                    + EMOTION_WEIGHT * F.mse_loss(emo_probs, emotion))
        return {"loss": loss,
                "sent_pred": torch.argmax(sent_logits, -1),
                "emo_probs": emo_probs}


# ===== Metrics =====
def compute_metrics(true_labels, pred_labels, true_emotions, pred_emotions):
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(true_labels, pred_labels)
    te = np.array(true_emotions); pe = np.array(pred_emotions)
    tn = te / (te.sum(1, keepdims=True) + 1e-8)
    pn = pe / (pe.sum(1, keepdims=True) + 1e-8)
    vss = float(np.mean([
        max(0, cosine_similarity(tn[i:i+1], pn[i:i+1])[0][0])
        for i in range(len(tn))
    ]))
    lmr = float(np.mean(np.argmax(te, 1) == np.argmax(pe, 1)))
    m   = (tn + pn) / 2
    jsd = (np.sum(tn * np.log((tn+1e-8)/(m+1e-8)), 1) +
           np.sum(pn * np.log((pn+1e-8)/(m+1e-8)), 1)) / 2
    edr  = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos = (vss + lmr + edr) / 3
    score = macro_f1 * 0.5 + emos * 0.3 + acc * 0.2
    return {"macro_f1": macro_f1, "accuracy": acc,
            "vss": vss, "lmr": lmr, "edr": edr, "emos": emos, "score": score}


# ===== 单折训练 =====
def train_one_fold(fold_idx, train_data, val_data, dev_data,
                   tokenizer, encoder_fn, max_len, tag):
    """
    训练一折，验证集用该折的 val_data（CV内部验证），
    最终评测用完整 dev 集。
    """
    model = BCCLModel(encoder_fn()).to(DEVICE)
    tr_ds  = BCCLDataset(train_data, tokenizer, max_len)
    val_ds = BCCLDataset(val_data,   tokenizer, max_len)
    dev_ds = BCCLDataset(dev_data,   tokenizer, max_len)

    tr_loader  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_val  = -1
    no_improve = 0
    best_dev_metrics = None

    for epoch in range(EPOCHS):
        # Train
        model.train()
        total_loss = 0
        for batch in tqdm(tr_loader, desc=f"  Fold{fold_idx+1} Ep{epoch+1} [{tag}]", leave=False):
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            slbl = batch["sent_label"].to(DEVICE)
            emo  = batch["emotion"].to(DEVICE)
            out  = model(ids, mask, slbl, emo)
            optimizer.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += out["loss"].item()

        # Val（CV内部验证，决定早停）
        model.eval()
        val_p, val_l, val_ep, val_el = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                out = model(batch["input_ids"].to(DEVICE),
                            batch["attention_mask"].to(DEVICE))
                val_p.extend(out["sent_pred"].cpu().tolist())
                val_l.extend(batch["sent_label"].tolist())
                val_ep.extend(out["emo_probs"].cpu().tolist())
                val_el.extend(batch["emotion"].tolist())
        val_m = compute_metrics(val_l, val_p, val_el, val_ep)

        # Dev（最终评测指标）
        dev_p, dev_l, dev_ep, dev_el = [], [], [], []
        with torch.no_grad():
            for batch in dev_loader:
                out = model(batch["input_ids"].to(DEVICE),
                            batch["attention_mask"].to(DEVICE))
                dev_p.extend(out["sent_pred"].cpu().tolist())
                dev_l.extend(batch["sent_label"].tolist())
                dev_ep.extend(out["emo_probs"].cpu().tolist())
                dev_el.extend(batch["emotion"].tolist())
        dev_m = compute_metrics(dev_l, dev_p, dev_el, dev_ep)

        print(f"  Fold{fold_idx+1} Ep{epoch+1}: "
              f"loss={total_loss/len(tr_loader):.4f} | "
              f"val={val_m['score']:.4f} | "
              f"dev F1={dev_m['macro_f1']:.4f} EMOS={dev_m['emos']:.4f} Score={dev_m['score']:.4f}")

        if val_m["score"] > best_val:
            best_val = val_m["score"]
            no_improve = 0
            best_dev_metrics = dev_m
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(),
                       f"output/siku_fold{fold_idx+1}_{tag}_best.pt")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  => Early stop at epoch {epoch+1}")
                break

    print(f"  Fold{fold_idx+1} [{tag}] best dev Score = {best_dev_metrics['score']:.4f}")
    return best_dev_metrics


# ===== 3折CV主函数 =====
def run_3fold_cv(all_train, dev_data, tokenizer, encoder_fn, max_len, tag):
    """分层3折CV：确保每折中 pos/neg/neutral 比例一致"""
    labels = np.array([LABEL2ID[d["sentiment"]["label"]] for d in all_train])
    skf    = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_results = []
    best_overall_score = -1
    best_fold = -1

    print(f"\n{'='*60}")
    print(f"{tag} — SikuRoBERTa + {N_FOLDS}折CV")
    print(f"  训练集：{len(all_train)}条，dev：{len(dev_data)}条")
    print(f"{'='*60}")

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(all_train, labels)):
        train_fold = [all_train[i] for i in tr_idx]
        val_fold   = [all_train[i] for i in val_idx]
        print(f"\n  [Fold {fold_idx+1}/{N_FOLDS}] "
              f"train={len(train_fold)}, val={len(val_fold)}")

        fold_m = train_one_fold(
            fold_idx, train_fold, val_fold, dev_data,
            tokenizer, encoder_fn, max_len, tag
        )
        fold_results.append(fold_m)

        if fold_m["score"] > best_overall_score:
            best_overall_score = fold_m["score"]
            best_fold = fold_idx + 1

    # 3折平均
    avg = {k: float(np.mean([r[k] for r in fold_results]))
           for k in fold_results[0]}
    std_score = float(np.std([r["score"] for r in fold_results]))

    print(f"\n  {tag} 3折CV汇总：")
    print(f"  {'Fold':<8} {'F1':>8} {'EMOS':>8} {'Score':>8}")
    for i, r in enumerate(fold_results):
        print(f"  Fold{i+1:<4} {r['macro_f1']:>8.4f} {r['emos']:>8.4f} {r['score']:>8.4f}")
    print(f"  {'平均':<8} {avg['macro_f1']:>8.4f} {avg['emos']:>8.4f} {avg['score']:>8.4f}"
          f"  (±{std_score:.4f})")
    print(f"  最优折：Fold{best_fold}（Score={best_overall_score:.4f}）")
    print(f"  最优模型：output/siku_fold{best_fold}_{tag}_best.pt")

    return avg, fold_results, best_fold


# ===== Main =====
print("=" * 60)
print("OPT-6: SikuRoBERTa + 3折交叉验证")
print("=" * 60)
t0 = time.time()

# 数据
zh_train = load_jsonl("data/task1/zh_train.jsonl")
en_train = load_jsonl("data/task1/en_train.jsonl")
zh_dev   = load_jsonl("data/task1/zh_dev.jsonl")
en_dev   = load_jsonl("data/task1/en_dev.jsonl")
print(f"数据：zh_train={len(zh_train)}, en_train={len(en_train)}, "
      f"zh_dev={len(zh_dev)}, en_dev={len(en_dev)}")

# ===== 中文：SikuRoBERTa =====
print(f"\n底座：SikuRoBERTa（《四库全书》专用）")
print(f"  Config : {SIKU_SNAP_CONFIG[-20:]}")
print(f"  Weights: {SIKU_SNAP_MODEL[-20:]}")

siku_tok = AutoTokenizer.from_pretrained(SIKU_SNAP_CONFIG)
siku_cfg = AutoConfig.from_pretrained(SIKU_SNAP_CONFIG)
print(f"  hidden_size={siku_cfg.hidden_size}, "
      f"num_layers={siku_cfg.num_hidden_layers}")

def make_siku_encoder():
    return AutoModel.from_pretrained(SIKU_SNAP_MODEL, config=siku_cfg)

zh_avg, zh_folds, zh_best_fold = run_3fold_cv(
    zh_train, zh_dev, siku_tok, make_siku_encoder, MAX_LENGTH_ZH, "ZH"
)

# ===== 英文：XLM-RoBERTa（保持不变）=====
print(f"\n底座：XLM-RoBERTa-base（英文保持不变）")

xlm_tok = AutoTokenizer.from_pretrained(
    XLM_MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
)
def make_xlm_encoder():
    return AutoModel.from_pretrained(
        XLM_MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
    )

en_avg, en_folds, en_best_fold = run_3fold_cv(
    en_train, en_dev, xlm_tok, make_xlm_encoder, MAX_LENGTH_EN, "EN"
)

# ===== 汇总 =====
print(f"\n{'='*60}")
print("OPT-6 COMPLETE — 与基准对比")
print(f"{'='*60}")
baselines = {"ZH": 0.6462, "EN": 0.6310}
opt2      = {"ZH": 0.6911, "EN": 0.6478}
avgs      = {"ZH": zh_avg["score"], "EN": en_avg["score"]}

print(f"  {'':4} {'Baseline':>10} {'OPT-2(Guwen)':>14} {'OPT-6(Siku+3CV)':>16}")
for lang in ["ZH", "EN"]:
    b = baselines[lang]; g = opt2[lang]; s = avgs[lang]
    sign = "↑" if s > g else "↓"
    print(f"  {lang:<4} {b:>10.4f} {g:>14.4f} {s:>16.4f} ({sign}{abs(s-g):.4f} vs OPT-2)")

results = {
    "zh": {"avg": zh_avg, "folds": zh_folds, "best_fold": zh_best_fold},
    "en": {"avg": en_avg, "folds": en_folds, "best_fold": en_best_fold},
    "baselines": baselines, "opt2": opt2,
}
os.makedirs("output", exist_ok=True)
with open("output/opt6_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果 → output/opt6_results.json")
print(f"总耗时：{(time.time()-t0)/60:.1f} 分钟")
