"""
OPT-5: Task3 联合双语单模型训练（路线三）
===========================================
核心思路：
  用一个共享编码器同时处理中英文，强制学习语言无关的情感表示。
  损失函数 = ZH监督 + EN监督 + InfoNCE对比（拉近表示）+ KL散度（对齐输出）

优势：
  - 中英文共享同一决策边界 → LabelConsistency 天然提升
  - 不需要两个独立模型 → 推理时输出天然一致

复用组件（来自 src/task2/improve.py）：
  - ParallelDataset
  - BCCLModel (含 proj_head)
  - info_nce_loss
  - compute_metrics
"""

import os, sys, json, time
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModel, AutoConfig,
                          get_linear_schedule_with_warmup)
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# ===== Config =====
MODEL_NAME  = "xlm-roberta-base"
CACHE_DIR   = "./model_cache"
MAX_LENGTH  = 128
BATCH_SIZE  = 8
EPOCHS      = 5
LR          = 2e-5
WARMUP_RATIO     = 0.1
EMOTION_WEIGHT   = 1.0
CONTRASTIVE_WEIGHT = 0.1   # λ1: InfoNCE 权重
KL_WEIGHT        = 0.05    # λ2: KL 一致性损失权重
TEMPERATURE      = 0.07    # InfoNCE 温度
PATIENCE         = 2       # 早停 patience
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS     = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l:i for i,l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i:l for i,l in enumerate(SENTIMENT_LABELS)}


# ===== Data =====
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class ParallelDataset(Dataset):
    """
    中英平行句对数据集。
    中英按 index 对齐（同一篇文本的两个语言版本），训练时同时喂入模型。
    """
    def __init__(self, zh_data, en_data, tokenizer, max_len=MAX_LENGTH):
        n = min(len(zh_data), len(en_data))
        self.zh_data = zh_data[:n]
        self.en_data = en_data[:n]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.zh_data)

    def _encode(self, text):
        enc = self.tokenizer(
            text, max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        zh = self.zh_data[idx]
        en = self.en_data[idx]
        zh_ids, zh_mask = self._encode(zh["text"])
        en_ids, en_mask = self._encode(en["text"])
        return {
            "zh_input_ids":      zh_ids,
            "zh_attention_mask": zh_mask,
            "zh_sent_label": torch.tensor(LABEL2ID[zh["sentiment"]["label"]], dtype=torch.long),
            "zh_emotion":    torch.tensor([zh["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
            "en_input_ids":      en_ids,
            "en_attention_mask": en_mask,
            "en_sent_label": torch.tensor(LABEL2ID[en["sentiment"]["label"]], dtype=torch.long),
            "en_emotion":    torch.tensor([en["emotion"][d] for d in EMOTION_DIMS], dtype=torch.float),
        }


class SingleDataset(Dataset):
    """单语言数据集，用于 dev 评测（Task1 指标）"""
    def __init__(self, data, tokenizer, max_len=MAX_LENGTH):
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
class JointBCCLModel(nn.Module):
    """
    联合双语单模型：共享 XLM-RoBERTa 编码器 + 共享分类头。
    中英文输入同一个模型 → 共享决策边界 → LabelConsistency 提升。
    """
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained(
            MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
        )
        self.encoder = AutoModel.from_pretrained(
            MODEL_NAME, config=config, cache_dir=CACHE_DIR, local_files_only=True
        )
        h = config.hidden_size
        self.sent_head = nn.Linear(h, 3)
        self.emo_head  = nn.Linear(h, 7)
        # 对比学习投影头（复用 Day4 设计）
        self.proj_head = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Linear(256, 128)
        )

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]  # [CLS]

    def forward(self, input_ids, attention_mask, sent_label=None, emotion=None):
        pooled      = self.encode(input_ids, attention_mask)
        sent_logits = self.sent_head(pooled)
        emo_probs   = F.softmax(self.emo_head(pooled), dim=-1)

        loss = None
        if sent_label is not None and emotion is not None:
            loss = (F.cross_entropy(sent_logits, sent_label)
                    + EMOTION_WEIGHT * F.mse_loss(emo_probs, emotion))

        return {
            "loss":       loss,
            "sent_logits": sent_logits,
            "sent_pred":  torch.argmax(sent_logits, -1),
            "emo_probs":  emo_probs,
            "pooled":     pooled,
        }

    def project(self, pooled):
        return F.normalize(self.proj_head(pooled), dim=-1)


# ===== Loss functions =====
def info_nce_loss(zh_emb, en_emb, temperature=TEMPERATURE):
    """
    InfoNCE 对比损失：中英平行句对为正样本，batch 内其余为负样本。
    zh_emb, en_emb: [B, 128]，已 L2 归一化。
    """
    logits = torch.matmul(zh_emb, en_emb.T) / temperature  # [B, B]
    labels = torch.arange(zh_emb.size(0), device=zh_emb.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def kl_consistency_loss(zh_emo, en_emo, eps=1e-8):
    """
    KL 散度一致性损失：惩罚中英情绪分布不一致。
    zh_emo, en_emo: [B, 7]，已经过 softmax。
    对称版：(KL(zh‖en) + KL(en‖zh)) / 2
    """
    zh = zh_emo + eps
    en = en_emo + eps
    kl_zh2en = F.kl_div(zh.log(), en, reduction="batchmean")
    kl_en2zh = F.kl_div(en.log(), zh, reduction="batchmean")
    return (kl_zh2en + kl_en2zh) / 2


# ===== Metrics =====
def compute_metrics(true_labels, pred_labels, true_emotions, pred_emotions):
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(true_labels, pred_labels)
    te = np.array(true_emotions); pe = np.array(pred_emotions)
    tn = te/(te.sum(1,keepdims=True)+1e-8)
    pn = pe/(pe.sum(1,keepdims=True)+1e-8)
    vss = float(np.mean([
        max(0, cosine_similarity(tn[i:i+1], pn[i:i+1])[0][0])
        for i in range(len(tn))
    ]))
    lmr = float(np.mean(np.argmax(te,1) == np.argmax(pe,1)))
    m   = (tn+pn)/2
    jsd = (np.sum(tn*np.log((tn+1e-8)/(m+1e-8)),1) +
           np.sum(pn*np.log((pn+1e-8)/(m+1e-8)),1)) / 2
    edr  = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos = (vss+lmr+edr)/3
    score = macro_f1*0.5 + emos*0.3 + acc*0.2
    return {"macro_f1":macro_f1,"accuracy":acc,"vss":vss,
            "lmr":lmr,"edr":edr,"emos":emos,"score":score}


def compute_task3_metrics(zh_preds, en_preds, zh_emos, en_emos,
                          zh_labels=None, en_labels=None):
    """计算 Task3 一致性指标"""
    n = len(zh_preds)
    # LabelConsistency
    label_con = sum(z == e for z, e in zip(zh_preds, en_preds)) / n

    # EMOS_cross
    zh_e = np.array(zh_emos); en_e = np.array(en_emos)
    zh_n = zh_e/(zh_e.sum(1,keepdims=True)+1e-8)
    en_n = en_e/(en_e.sum(1,keepdims=True)+1e-8)
    vss  = float(np.mean([
        max(0, cosine_similarity(zh_n[i:i+1], en_n[i:i+1])[0][0])
        for i in range(n)
    ]))
    lmr  = float(np.mean(np.argmax(zh_e,1) == np.argmax(en_e,1)))
    m    = (zh_n+en_n)/2
    jsd  = (np.sum(zh_n*np.log((zh_n+1e-8)/(m+1e-8)),1) +
            np.sum(en_n*np.log((en_n+1e-8)/(m+1e-8)),1)) / 2
    edr  = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos_cross = (vss+lmr+edr)/3

    result = {"label_consistency": label_con, "emos_cross": emos_cross}

    # CorrectnessAnchor（仅在 dev 集有标签时可计算）
    if zh_labels is not None and en_labels is not None:
        ca_count = sum(
            1 for i in range(n)
            if zh_preds[i] == en_preds[i]
            and (zh_preds[i] == zh_labels[i] or en_preds[i] == en_labels[i])
        )
        ca = ca_count / n
        score = label_con*0.4 + emos_cross*0.3 + ca*0.3
        result.update({"correctness_anchor": ca, "score": score})
    else:
        # test 集无标签，用 non-neutral 替代
        nn_con = sum(
            1 for z, e in zip(zh_preds, en_preds)
            if z == e and z != LABEL2ID["neutral"]
        ) / n
        score = label_con*0.4 + emos_cross*0.3 + nn_con*0.3
        result.update({"nn_consistency": nn_con, "score_proxy": score})

    return result


# ===== Evaluation =====
@torch.no_grad()
def evaluate_task1(model, data, tokenizer, tag=""):
    """Task1 单语言评测"""
    model.eval()
    ds     = SingleDataset(data, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE)
    preds, labels, emo_preds, emo_labels = [], [], [], []
    for batch in loader:
        out = model(
            batch["input_ids"].to(DEVICE),
            batch["attention_mask"].to(DEVICE)
        )
        preds.extend(out["sent_pred"].cpu().tolist())
        labels.extend(batch["sent_label"].tolist())
        emo_preds.extend(out["emo_probs"].cpu().tolist())
        emo_labels.extend(batch["emotion"].tolist())
    m = compute_metrics(labels, preds, emo_labels, emo_preds)
    if tag:
        print(f"  {tag}: F1={m['macro_f1']:.4f} EMOS={m['emos']:.4f} Score={m['score']:.4f}")
    return m


@torch.no_grad()
def evaluate_task3(model, zh_data, en_data, tokenizer, tag=""):
    """Task3 一致性评测（用 dev 集有标签版本）"""
    model.eval()
    n = min(len(zh_data), len(en_data))
    zh_preds, en_preds = [], []
    zh_emos,  en_emos  = [], []

    for i in range(0, n, BATCH_SIZE):
        zh_batch = zh_data[i:i+BATCH_SIZE]
        en_batch = en_data[i:i+BATCH_SIZE]

        zh_enc = tokenizer(
            [d["text"] for d in zh_batch],
            max_length=MAX_LENGTH, padding=True,
            truncation=True, return_tensors="pt"
        )
        en_enc = tokenizer(
            [d["text"] for d in en_batch],
            max_length=MAX_LENGTH, padding=True,
            truncation=True, return_tensors="pt"
        )
        zh_out = model(zh_enc["input_ids"].to(DEVICE),
                       zh_enc["attention_mask"].to(DEVICE))
        en_out = model(en_enc["input_ids"].to(DEVICE),
                       en_enc["attention_mask"].to(DEVICE))

        zh_preds.extend(zh_out["sent_pred"].cpu().tolist())
        en_preds.extend(en_out["sent_pred"].cpu().tolist())
        zh_emos.extend(zh_out["emo_probs"].cpu().tolist())
        en_emos.extend(en_out["emo_probs"].cpu().tolist())

    zh_labels = [LABEL2ID[d["sentiment"]["label"]] for d in zh_data[:n]]
    en_labels = [LABEL2ID[d["sentiment"]["label"]] for d in en_data[:n]]

    t3 = compute_task3_metrics(
        zh_preds, en_preds, zh_emos, en_emos, zh_labels, en_labels
    )
    if tag:
        print(f"  {tag}: LC={t3['label_consistency']:.4f} "
              f"EMOS_x={t3['emos_cross']:.4f} "
              f"CA={t3['correctness_anchor']:.4f} "
              f"Score={t3['score']:.4f}")
    return t3


# ===== Training =====
def train_joint(zh_train, en_train, zh_dev, en_dev, tokenizer):
    """
    联合双语单模型训练主函数。
    每个 batch 同时处理中英文平行句对，四项损失联合优化。
    """
    model = JointBCCLModel().to(DEVICE)
    ds     = ParallelDataset(zh_train, en_train, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )

    best_t3_score = -1
    no_improve    = 0
    history       = []

    print(f"\n联合双语训练开始")
    print(f"  数据：zh={len(zh_train)}, en={len(en_train)} 平行对")
    print(f"  Epochs={EPOCHS}, BatchSize={BATCH_SIZE}, LR={LR}")
    print(f"  损失权重：CE+MSE | λ1(InfoNCE)={CONTRASTIVE_WEIGHT}"
          f" | λ2(KL)={KL_WEIGHT}")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = loss_sup = loss_nce = loss_kl = 0
        n_batches  = 0

        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            # ── forward 中文 ──
            zh_out = model(
                batch["zh_input_ids"].to(DEVICE),
                batch["zh_attention_mask"].to(DEVICE),
                batch["zh_sent_label"].to(DEVICE),
                batch["zh_emotion"].to(DEVICE),
            )
            # ── forward 英文 ──
            en_out = model(
                batch["en_input_ids"].to(DEVICE),
                batch["en_attention_mask"].to(DEVICE),
                batch["en_sent_label"].to(DEVICE),
                batch["en_emotion"].to(DEVICE),
            )

            # 1. 监督损失（中英各自对真实标签）
            L_sup = zh_out["loss"] + en_out["loss"]

            # 2. InfoNCE 跨语言对比损失（拉近中英 CLS 表示）
            zh_proj = model.project(zh_out["pooled"])
            en_proj = model.project(en_out["pooled"])
            L_nce   = info_nce_loss(zh_proj, en_proj)

            # 3. KL 情绪分布一致性损失（直接对齐输出分布）
            L_kl = kl_consistency_loss(zh_out["emo_probs"], en_out["emo_probs"])

            # 4. 联合损失
            L = L_sup + CONTRASTIVE_WEIGHT * L_nce + KL_WEIGHT * L_kl

            optimizer.zero_grad()
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += L.item()
            loss_sup   += L_sup.item()
            loss_nce   += L_nce.item()
            loss_kl    += L_kl.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches
        print(f"\nEpoch {epoch+1} loss={avg_loss:.4f} "
              f"(sup={loss_sup/n_batches:.4f}, "
              f"nce={loss_nce/n_batches:.4f}, "
              f"kl={loss_kl/n_batches:.4f})")

        # ── 评测 ──
        zh_m = evaluate_task1(model, zh_dev, tokenizer, tag="ZH")
        en_m = evaluate_task1(model, en_dev, tokenizer, tag="EN")
        t3_m = evaluate_task3(model, zh_dev, en_dev, tokenizer, tag="Task3")

        history.append({
            "epoch": epoch+1, "loss": avg_loss,
            "zh": zh_m, "en": en_m, "task3": t3_m
        })

        # 以 Task3 Score 为早停指标（这就是我们要优化的目标）
        if t3_m["score"] > best_t3_score:
            best_t3_score = t3_m["score"]
            no_improve    = 0
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), "output/joint_best_model.pt")
            print(f"  => New best Task3! Score={best_t3_score:.4f} "
                  f"(LC={t3_m['label_consistency']:.4f} "
                  f"CA={t3_m['correctness_anchor']:.4f})")
        else:
            no_improve += 1
            print(f"  => No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"  => Early stopping at epoch {epoch+1}")
                break

    return best_t3_score, history


# ===== Main =====
print("="*60)
print("OPT-5: Task3 联合双语单模型训练")
print("="*60)
t0 = time.time()

# 加载数据
zh_train = load_jsonl("data/task1/zh_train.jsonl")
en_train = load_jsonl("data/task1/en_train.jsonl")
zh_dev   = load_jsonl("data/task1/zh_dev.jsonl")
en_dev   = load_jsonl("data/task1/en_dev.jsonl")
print(f"数据：zh_train={len(zh_train)}, en_train={len(en_train)}, "
      f"zh_dev={len(zh_dev)}, en_dev={len(en_dev)}")

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
)

# 基准：用原来两个独立模型的 Task3 分数对比
print(f"\n基准 Task3 Score（两个独立模型）：0.6240")
print(f"目标 Task3 Score（联合单模型）  ：≥0.70")

# 训练
best_score, history = train_joint(
    zh_train, en_train, zh_dev, en_dev, tokenizer
)

# 汇总
print(f"\n{'='*60}")
print(f"OPT-5 COMPLETE")
print(f"{'='*60}")
print(f"  最佳 Task3 Score = {best_score:.4f}")
print(f"  基准             = 0.6240")
delta = best_score - 0.6240
sign  = "↑" if delta > 0 else "↓"
print(f"  变化             = {sign}{abs(delta):.4f}")

# 保存结果
result = {
    "best_task3_score": best_score,
    "baseline_task3":   0.6240,
    "delta": delta,
    "history": history,
}
with open("output/opt5_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存 → output/opt5_results.json")
print(f"模型已保存 → output/joint_best_model.pt")
print(f"总耗时：{(time.time()-t0)/60:.1f} 分钟")
