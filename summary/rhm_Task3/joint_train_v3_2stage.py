"""
OPT-8: Task3 两阶段训练（思路二）
阶段一：从 OPT-5 权重初始化，用纯监督损失精调准确率（3 epoch）
阶段二：冻结 encoder，只更新分类头，加入全套一致性损失（3 epoch）
目标：CA 从 0.65 -> 0.78+，Task3 Score >= 0.88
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

MODEL_NAME  = "xlm-roberta-base"
CACHE_DIR   = "./model_cache"
MAX_LENGTH  = 128
BATCH_SIZE  = 8
LR_S1       = 2e-5   # 阶段一学习率（精调准确率）
LR_S2       = 5e-5   # 阶段二学习率（头部微调，稍大）
EPOCHS_S1   = 3      # 阶段一轮数
EPOCHS_S2   = 3      # 阶段二轮数
WARMUP_RATIO       = 0.1
EMOTION_WEIGHT     = 1.0
CONTRASTIVE_WEIGHT = 0.1
KL_WEIGHT          = 0.05
LABEL_ALIGN_WEIGHT = 0.3   # 阶段二加大标签对齐权重
ALIGN_TEMPERATURE  = 2.0
TEMPERATURE        = 0.07
PATIENCE           = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS     = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS = ["positive","negative","neutral"]
LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(SENTIMENT_LABELS)}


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
    zh_soft = F.softmax(zh_logits / temperature, dim=-1)
    en_soft = F.softmax(en_logits / temperature, dim=-1)
    loss_zh2en = F.kl_div((zh_soft + 1e-8).log(), en_soft.detach(), reduction="batchmean")
    loss_en2zh = F.kl_div((en_soft + 1e-8).log(), zh_soft.detach(), reduction="batchmean")
    return (loss_zh2en + loss_en2zh) / 2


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
    return result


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
        zh_out = model(zh_enc["input_ids"].to(DEVICE), zh_enc["attention_mask"].to(DEVICE))
        en_out = model(en_enc["input_ids"].to(DEVICE), en_enc["attention_mask"].to(DEVICE))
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


# ===== 阶段一：精调准确率 =====
def stage1_accuracy(model, zh_train, en_train, zh_dev, en_dev, tokenizer):
    """
    从已有权重出发，只用监督损失精调，不加任何一致性约束。
    目标：把 Task1 准确率拉高，减少同错陷阱。
    """
    print("\n" + "="*60)
    print("阶段一：精调准确率（纯监督，无一致性损失）")
    print(f"  初始权重：output/joint_best_model.pt（OPT-5 最优）")
    print(f"  Epochs={EPOCHS_S1}, LR={LR_S1}")
    print("="*60)

    ds     = ParallelDataset(zh_train, en_train, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_S1)
    total_steps  = len(loader) * EPOCHS_S1
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 先评测初始状态
    print("\n  [初始状态]")
    zh_init = evaluate_task1(model, zh_dev, tokenizer, tag="ZH init")
    en_init = evaluate_task1(model, en_dev, tokenizer, tag="EN init")
    t3_init = evaluate_task3(model, zh_dev, en_dev, tokenizer, tag="Task3 init")

    best_zh_score = zh_init["score"]
    history = [{"stage": "init", "zh": zh_init, "en": en_init, "task3": t3_init}]

    for epoch in range(EPOCHS_S1):
        model.train()
        total_loss = 0
        n_batches  = 0
        for batch in tqdm(loader, desc=f"  S1 Epoch {epoch+1}/{EPOCHS_S1}"):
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
            # 只用监督损失
            L = zh_out["loss"] + en_out["loss"]
            optimizer.zero_grad()
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += L.item()
            n_batches  += 1

        print(f"\n  S1 Epoch {epoch+1}: loss={total_loss/n_batches:.4f}")
        zh_m = evaluate_task1(model, zh_dev, tokenizer, tag="ZH")
        en_m = evaluate_task1(model, en_dev, tokenizer, tag="EN")
        t3_m = evaluate_task3(model, zh_dev, en_dev, tokenizer, tag="Task3")
        history.append({"stage": f"s1_ep{epoch+1}", "zh": zh_m, "en": en_m, "task3": t3_m})

        if zh_m["score"] > best_zh_score:
            best_zh_score = zh_m["score"]
            torch.save(model.state_dict(), "output/joint_s1_best.pt")
            print(f"  => S1 best ZH={best_zh_score:.4f}, saved")

    # 加载阶段一最优权重进入阶段二
    model.load_state_dict(torch.load("output/joint_s1_best.pt", map_location=DEVICE))
    print(f"\n  阶段一完成，加载最优权重 (ZH Score={best_zh_score:.4f})")
    return history


# ===== 阶段二：冻结 encoder，只更新分类头 + 全套一致性损失 =====
def stage2_consistency(model, zh_train, en_train, zh_dev, en_dev, tokenizer):
    """
    冻结 encoder（固定已学到的高精度特征），
    只微调分类头 sent_head + emo_head + proj_head，
    加入全套一致性损失（InfoNCE + KL_emo + LabelAlign）。
    """
    print("\n" + "="*60)
    print("阶段二：冻结 encoder，精调分类头 + 全套一致性损失")
    print(f"  Epochs={EPOCHS_S2}, LR={LR_S2}")
    print(f"  lambda: InfoNCE={CONTRASTIVE_WEIGHT}, KL={KL_WEIGHT}, LabelAlign={LABEL_ALIGN_WEIGHT}")
    print("="*60)

    # 冻结 encoder，只训练分类头
    for param in model.encoder.parameters():
        param.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"  可训练参数：{n_trainable:,}（仅分类头，encoder 已冻结）")

    ds     = ParallelDataset(zh_train, en_train, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(trainable, lr=LR_S2)
    total_steps  = len(loader) * EPOCHS_S2
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_t3_score = -1
    no_improve    = 0
    history       = []

    for epoch in range(EPOCHS_S2):
        model.train()
        total_loss = loss_sup = loss_nce = loss_kl = loss_align = 0
        n_batches  = 0

        for batch in tqdm(loader, desc=f"  S2 Epoch {epoch+1}/{EPOCHS_S2}"):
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
            L_sup   = zh_out["loss"] + en_out["loss"]
            zh_proj = model.project(zh_out["pooled"])
            en_proj = model.project(en_out["pooled"])
            L_nce   = info_nce_loss(zh_proj, en_proj)
            L_kl    = kl_consistency_loss(zh_out["emo_probs"], en_out["emo_probs"])
            L_align = label_alignment_loss(zh_out["sent_logits"], en_out["sent_logits"])

            L = (L_sup
                 + CONTRASTIVE_WEIGHT * L_nce
                 + KL_WEIGHT          * L_kl
                 + LABEL_ALIGN_WEIGHT * L_align)

            optimizer.zero_grad()
            L.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()

            total_loss  += L.item()
            loss_sup    += L_sup.item()
            loss_nce    += L_nce.item()
            loss_kl     += L_kl.item()
            loss_align  += L_align.item()
            n_batches   += 1

        avg = lambda x: x / n_batches
        print(f"\n  S2 Epoch {epoch+1}: loss={avg(total_loss):.4f} "
              f"(sup={avg(loss_sup):.4f} nce={avg(loss_nce):.4f} "
              f"kl={avg(loss_kl):.4f} align={avg(loss_align):.4f})")

        zh_m = evaluate_task1(model, zh_dev, tokenizer, tag="ZH")
        en_m = evaluate_task1(model, en_dev, tokenizer, tag="EN")
        t3_m = evaluate_task3(model, zh_dev, en_dev, tokenizer, tag="Task3")
        history.append({
            "stage": f"s2_ep{epoch+1}",
            "loss": avg(total_loss),
            "zh": zh_m, "en": en_m, "task3": t3_m
        })

        if t3_m["score"] > best_t3_score:
            best_t3_score = t3_m["score"]
            no_improve    = 0
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), "output/joint_2stage_best.pt")
            print(f"  => New best! Task3={best_t3_score:.4f} "
                  f"(LC={t3_m['label_consistency']:.4f} "
                  f"CA={t3_m['correctness_anchor']:.4f})")
        else:
            no_improve += 1
            print(f"  => No improve ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"  => Early stop at S2 epoch {epoch+1}")
                break

    # 解冻（恢复 encoder 梯度）
    for param in model.encoder.parameters():
        param.requires_grad = True

    return best_t3_score, history


# ===== Main =====
print("=" * 60)
print("OPT-8: Task3 两阶段训练")
print("  阶段一：精调准确率（从 OPT-5 权重热启动）")
print("  阶段二：冻结 encoder + 全套一致性损失")
print("=" * 60)
t0 = time.time()

zh_train = load_jsonl("data/task1/zh_train.jsonl")
en_train = load_jsonl("data/task1/en_train.jsonl")
zh_dev   = load_jsonl("data/task1/zh_dev.jsonl")
en_dev   = load_jsonl("data/task1/en_dev.jsonl")
print(f"数据：zh={len(zh_train)}, en={len(en_train)}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True
)

# 加载 OPT-5 最优权重（高 Task3 分，已有一致性基础）
model = JointBCCLModel().to(DEVICE)
ckpt  = "output/joint_best_model.pt"
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
print(f"已加载：{ckpt}（OPT-5 最优，Task3=0.8210）")

# 阶段一
s1_history = stage1_accuracy(
    model, zh_train, en_train, zh_dev, en_dev, tokenizer
)

# 阶段二
best_score, s2_history = stage2_consistency(
    model, zh_train, en_train, zh_dev, en_dev, tokenizer
)

# 汇总
print(f"\n{'='*60}")
print("OPT-8 COMPLETE")
print(f"{'='*60}")
refs = {"OPT-5": 0.8210, "OPT-7": 0.8259}
for name, ref in refs.items():
    delta = best_score - ref
    sign  = "up" if delta > 0 else "down"
    print(f"  {name} baseline: {ref:.4f} -> OPT-8: {best_score:.4f} ({sign} {abs(delta):.4f})")
print(f"  突破0.9: {'YES' if best_score >= 0.9 else 'NO'}")

result = {
    "best_task3_score": best_score,
    "refs": refs,
    "s1_history": s1_history,
    "s2_history": s2_history,
}
with open("output/opt8_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"\n结果 -> output/opt8_results.json")
print(f"模型 -> output/joint_2stage_best.pt")
print(f"耗时：{(time.time()-t0)/60:.1f} 分钟")
