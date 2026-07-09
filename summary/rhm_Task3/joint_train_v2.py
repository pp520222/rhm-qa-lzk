"""
OPT-7: Task3 联合双语训练 + 标签对齐损失（思路一）
====================================================
在 OPT-5 基础上新增：
  L_label_align：直接惩罚中英 logits 分布不一致（温度软化 KL）
  这直接优化 LabelConsistency，目标把 LC 从 83% → 90%+，Task3 Score 突破 0.88

损失函数（共5项）：
  L = L_zh_sup + L_en_sup          # 监督：中英对真实标签
    + λ1 × InfoNCE                 # 对比：拉近 CLS 表示
    + λ2 × KL_emo                  # 情绪：对齐7维分布
    + λ3 × L_label_align           # 新增：直接对齐标签logits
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
WARMUP_RATIO       = 0.1
EMOTION_WEIGHT     = 1.0
CONTRASTIVE_WEIGHT = 0.1    # λ1: InfoNCE
KL_WEIGHT          = 0.05   # λ2: 情绪KL
LABEL_ALIGN_WEIGHT = 0.2    # λ3: 标签对齐（新增，稍大以确保生效）
ALIGN_TEMPERATURE  = 2.0    # 软标签温度：越大越平滑，越小越尖锐
TEMPERATURE        = 0.07   # InfoNCE 温度
PATIENCE           = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS     = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(SENTIMENT_LABELS)}


# ===== Data =====
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class ParallelDataset(Dataset):
    def __init__(self, zh_data, en_data, tokenizer, max_len=MAX_LENGTH):
        n = min(len(zh_data), len(en_data))
        self.zh_data = zh_data[:n]
        self.en_data = en_data[:n]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.zh_data)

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
        self.proj_head = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Linear(256, 128)
        )

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]

    def forward(self, input_ids, attention_mask, sent_label=None, emotion=None):
        pooled      = self.encode(input_ids, attention_mask)
        sent_logits = self.sent_head(pooled)
        emo_probs   = F.softmax(self.emo_head(pooled), dim=-1)
        loss = None
        if sent_label is not None and emotion is not None:
            loss = (F.cross_entropy(sent_logits, sent_label)
                    + EMOTION_WEIGHT * F.mse_loss(emo_probs, emotion))
        return {
            "loss":        loss,
            "sent_logits": sent_logits,
            "sent_pred":   torch.argmax(sent_logits, -1),
            "emo_probs":   emo_probs,
            "pooled":      pooled,
        }

    def project(self, pooled):
        return F.normalize(self.proj_head(pooled), dim=-1)


# ===== Loss functions =====
def info_nce_loss(zh_emb, en_emb, temperature=TEMPERATURE):
    logits = torch.matmul(zh_emb, en_emb.T) / temperature
    labels = torch.arange(zh_emb.size(0), device=zh_emb.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def kl_consistency_loss(zh_emo, en_emo, eps=1e-8):
    zh = zh_emo + eps
    en = en_emo + eps
    return (F.kl_div(zh.log(), en, reduction="batchmean") +
            F.kl_div(en.log(), zh, reduction="batchmean")) / 2


def label_alignment_loss(zh_logits, en_logits, temperature=ALIGN_TEMPERATURE):
    """
    核心新增损失：直接对齐中英情感标签分布。

    原理：
      - 用温度 T 对 logits 做软化（T>1 使分布更平滑，减少硬标签的噪声影响）
      - 用对称 KL 散度让中英软标签互相靠近
      - 用 detach() 防止梯度循环（A 学 B 的方向，B 也学 A 的方向，互相引导）

    为什么有效：
      - 监督损失只让模型对真实标签负责，无法直接对齐中英预测
      - 这个损失直接让"中文模型的判断"和"英文模型的判断"在概率层面趋于一致
      - 直接提升 LabelConsistency
    """
    zh_soft = F.softmax(zh_logits / temperature, dim=-1)
    en_soft = F.softmax(en_logits / temperature, dim=-1)

    # 中文向英文靠拢（以英文的软标签为目标）
    loss_zh2en = F.kl_div(
        (zh_soft + 1e-8).log(),
        en_soft.detach(),           # detach：不反传到英文分支
        reduction="batchmean"
    )
    # 英文向中文靠拢（以中文的软标签为目标）
    loss_en2zh = F.kl_div(
        (en_soft + 1e-8).log(),
        zh_soft.detach(),           # detach：不反传到中文分支
        reduction="batchmean"
    )
    return (loss_zh2en + loss_en2zh) / 2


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


def compute_task3_metrics(zh_preds, en_preds, zh_emos, en_emos,
                          zh_labels=None, en_labels=None):
    n = len(zh_preds)
    label_con = sum(z == e for z, e in zip(zh_preds, en_preds)) / n

    zh_e = np.array(zh_emos); en_e = np.array(en_emos)
    zh_n = zh_e / (zh_e.sum(1, keepdims=True) + 1e-8)
    en_n = en_e / (en_e.sum(1, keepdims=True) + 1e-8)
    vss  = float(np.mean([
        max(0, cosine_similarity(zh_n[i:i+1], en_n[i:i+1])[0][0])
        for i in range(n)
    ]))
    lmr  = float(np.mean(np.argmax(zh_e, 1) == np.argmax(en_e, 1)))
    m    = (zh_n + en_n) / 2
    jsd  = (np.sum(zh_n * np.log((zh_n+1e-8)/(m+1e-8)), 1) +
            np.sum(en_n * np.log((en_n+1e-8)/(m+1e-8)), 1)) / 2
    edr  = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos_cross = (vss + lmr + edr) / 3

    result = {"label_consistency": label_con, "emos_cross": emos_cross}

    if zh_labels is not None and en_labels is not None:
        ca_count = sum(
            1 for i in range(n)
            if zh_preds[i] == en_preds[i]
            and (zh_preds[i] == zh_labels[i] or en_preds[i] == en_labels[i])
        )
        ca    = ca_count / n
        score = label_con * 0.4 + emos_cross * 0.3 + ca * 0.3
        result.update({"correctness_anchor": ca, "score": score})
    else:
        nn_con = sum(
            1 for z, e in zip(zh_preds, en_preds)
            if z == e and z != LABEL2ID["neutral"]
        ) / n
        result.update({"nn_consistency": nn_con,
                        "score_proxy": label_con*0.4 + emos_cross*0.3 + nn_con*0.3})
    return result


# ===== Evaluation =====
@torch.no_grad()
def evaluate_task1(model, data, tokenizer, tag=""):
    model.eval()
    ds     = SingleDataset(data, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE)
    preds, labels, emo_preds, emo_labels = [], [], [], []
    for batch in loader:
        out = model(batch["input_ids"].to(DEVICE),
                    batch["attention_mask"].to(DEVICE))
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
    model.eval()
    n = min(len(zh_data), len(en_data))
    zh_preds, en_preds, zh_emos, en_emos = [], [], [], []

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
def train_joint_v2(zh_train, en_train, zh_dev, en_dev, tokenizer):
    model  = JointBCCLModel().to(DEVICE)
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

    print(f"\n联合双语训练 v2（含标签对齐损失）")
    print(f"  数据：zh={len(zh_train)}, en={len(en_train)} 平行对")
    print(f"  Epochs={EPOCHS}, BS={BATCH_SIZE}, LR={LR}")
    print(f"  损失权重：CE+MSE | "
          f"λ1(InfoNCE)={CONTRASTIVE_WEIGHT} | "
          f"λ2(KL_emo)={KL_WEIGHT} | "
          f"λ3(LabelAlign)={LABEL_ALIGN_WEIGHT} T={ALIGN_TEMPERATURE}")
    print(f"  基准 Task3 Score（OPT-5）：0.8210")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = loss_sup = loss_nce = loss_kl = loss_align = 0
        n_batches  = 0

        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            # forward 中英
            zh_out = model(
                batch["zh_input_ids"].to(DEVICE),
                batch["zh_attention_mask"].to(DEVICE),
                batch["zh_sent_label"].to(DEVICE),
                batch["zh_emotion"].to(DEVICE),
            )
            en_out = model(
                batch["en_input_ids"].to(DEVICE),
                batch["en_attention_mask"].to(DEVICE),
                batch["en_sent_label"].to(DEVICE),
                batch["en_emotion"].to(DEVICE),
            )

            # 1. 监督损失
            L_sup = zh_out["loss"] + en_out["loss"]

            # 2. InfoNCE 对比损失（表示层对齐）
            zh_proj = model.project(zh_out["pooled"])
            en_proj = model.project(en_out["pooled"])
            L_nce   = info_nce_loss(zh_proj, en_proj)

            # 3. KL 情绪分布一致性
            L_kl = kl_consistency_loss(zh_out["emo_probs"], en_out["emo_probs"])

            # 4. 标签对齐损失（新增）—— 直接优化 LabelConsistency
            L_align = label_alignment_loss(
                zh_out["sent_logits"], en_out["sent_logits"]
            )

            # 5. 联合损失
            L = (L_sup
                 + CONTRASTIVE_WEIGHT * L_nce
                 + KL_WEIGHT          * L_kl
                 + LABEL_ALIGN_WEIGHT * L_align)

            optimizer.zero_grad()
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss  += L.item()
            loss_sup    += L_sup.item()
            loss_nce    += L_nce.item()
            loss_kl     += L_kl.item()
            loss_align  += L_align.item()
            n_batches   += 1

        avg = lambda x: x / n_batches
        print(f"\nEpoch {epoch+1} loss={avg(total_loss):.4f} "
              f"(sup={avg(loss_sup):.4f} "
              f"nce={avg(loss_nce):.4f} "
              f"kl={avg(loss_kl):.4f} "
              f"align={avg(loss_align):.4f})")

        # 评测
        zh_m = evaluate_task1(model, zh_dev, tokenizer, tag="ZH")
        en_m = evaluate_task1(model, en_dev, tokenizer, tag="EN")
        t3_m = evaluate_task3(model, zh_dev, en_dev, tokenizer, tag="Task3")

        history.append({
            "epoch": epoch+1,
            "loss": avg(total_loss),
            "loss_align": avg(loss_align),
            "zh": zh_m, "en": en_m, "task3": t3_m
        })

        if t3_m["score"] > best_t3_score:
            best_t3_score = t3_m["score"]
            no_improve    = 0
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), "output/joint_v2_best_model.pt")
            print(f"  => New best! Task3={best_t3_score:.4f} "
                  f"(LC={t3_m['label_consistency']:.4f} "
                  f"CA={t3_m['correctness_anchor']:.4f})")
        else:
            no_improve += 1
            print(f"  => No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"  => Early stop at epoch {epoch+1}")
                break

    return best_t3_score, history


# ===== Main =====
print("=" * 60)
print("OPT-7: 联合双语训练 + 标签对齐损失")
print("=" * 60)
t0 = time.time()

zh_train = load_jsonl("data/task1/zh_train.jsonl")
en_train = load_jsonl("data/task1/en_train.jsonl")
zh_dev   = load_jsonl("data/task1/zh_dev.jsonl")
en_dev   = load_jsonl("data/task1/en_dev.jsonl")
print(f"数据：zh_train={len(zh_train)}, en_train={len(en_train)}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
)

best_score, history = train_joint_v2(
    zh_train, en_train, zh_dev, en_dev, tokenizer
)

print(f"\n{'='*60}")
print(f"OPT-7 COMPLETE")
print(f"{'='*60}")
baseline_opt5 = 0.8210
delta = best_score - baseline_opt5
sign  = "up" if delta > 0 else "down"
print(f"  OPT-5 基准   = {baseline_opt5:.4f}")
print(f"  OPT-7 最优   = {best_score:.4f}")
print(f"  变化         = {sign} {abs(delta):.4f}")
print(f"  突破0.9？    = {'YES' if best_score >= 0.9 else 'NO  (need more work)'}")

result = {
    "best_task3_score": best_score,
    "baseline_opt5":    baseline_opt5,
    "delta":            delta,
    "history":          history,
    "config": {
        "label_align_weight": LABEL_ALIGN_WEIGHT,
        "align_temperature":  ALIGN_TEMPERATURE,
        "contrastive_weight": CONTRASTIVE_WEIGHT,
        "kl_weight":          KL_WEIGHT,
    }
}
with open("output/opt7_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"\n结果 -> output/opt7_results.json")
print(f"模型 -> output/joint_v2_best_model.pt")
print(f"耗时：{(time.time()-t0)/60:.1f} 分钟")
