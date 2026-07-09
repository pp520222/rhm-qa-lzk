"""
OPT-2: GuwenBERT 替换中文底座
- 中文：ethanyt/guwenbert-base（古汉语专用）
- 英文：XLM-RoBERTa-base（保持不变，GuwenBERT不支持英文）
- 直接从本地 snapshot 路径加载，绕过 Windows 符号链接限制
"""
import os, sys, json, time
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig, BertConfig, BertModel
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# ===== 路径配置 =====
CACHE_DIR = "./model_cache"

# GuwenBERT 两个 snapshot 的路径
GUWEN_SNAP_TOKENIZER = os.path.join(
    CACHE_DIR,
    "models--ethanyt--guwenbert-base",
    "snapshots",
    "eff0d4a5196d7bf7b8be746c5c6437e89d8b9061"
)  # 包含 config.json + vocab.txt
GUWEN_SNAP_MODEL = os.path.join(
    CACHE_DIR,
    "models--ethanyt--guwenbert-base",
    "snapshots",
    "8ea8c7e43dceb9e91e08226f0afecf38bc651d7a"
)  # 包含 model.safetensors

XLM_MODEL_NAME = "xlm-roberta-base"   # 英文保持不变

# ===== 超参（与 Day2 baseline 一致）=====
MAX_LENGTH_ZH = 64    # GuwenBERT按字切分，中文23字 → 约23 tokens，64够用
MAX_LENGTH_EN = 128   # XLM-RoBERTa 英文
BATCH_SIZE    = 8
EPOCHS        = 5
LR            = 2e-5
EMOTION_WEIGHT= 1.0
PATIENCE      = 2
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

EMOTION_DIMS      = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
SENTIMENT_LABELS  = ["positive","negative","neutral"]
LABEL2ID = {l:i for i,l in enumerate(SENTIMENT_LABELS)}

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
        enc  = self.tokenizer(item["text"], max_length=self.max_len,
                              padding="max_length", truncation=True, return_tensors="pt")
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
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.sent_head = nn.Linear(hidden, 3)
        self.emo_head  = nn.Linear(hidden, 7)

    def forward(self, input_ids, attention_mask, sent_label=None, emotion=None):
        out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0, :]
        sent_logits = self.sent_head(pooled)
        emo_probs   = F.softmax(self.emo_head(pooled), dim=-1)
        loss = None
        if sent_label is not None and emotion is not None:
            loss = (F.cross_entropy(sent_logits, sent_label)
                    + EMOTION_WEIGHT * F.mse_loss(emo_probs, emotion))
        return {"loss": loss, "sent_pred": torch.argmax(sent_logits,-1), "emo_probs": emo_probs}

# ===== Metrics（与 Day2 完全一致）=====
def compute_metrics(true_labels, pred_labels, true_emotions, pred_emotions):
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(true_labels, pred_labels)
    te = np.array(true_emotions); pe = np.array(pred_emotions)
    tn = te/(te.sum(1,keepdims=True)+1e-8); pn = pe/(pe.sum(1,keepdims=True)+1e-8)
    vss = float(np.mean([max(0,cosine_similarity(tn[i:i+1],pn[i:i+1])[0][0]) for i in range(len(tn))]))
    lmr = float(np.mean(np.argmax(te,1)==np.argmax(pe,1)))
    m   = (tn+pn)/2
    jsd = (np.sum(tn*np.log((tn+1e-8)/(m+1e-8)),1)+np.sum(pn*np.log((pn+1e-8)/(m+1e-8)),1))/2
    edr = float(np.mean(1-np.sqrt(np.clip(jsd,0,1))))
    emos  = (vss+lmr+edr)/3
    score = macro_f1*0.5 + emos*0.3 + acc*0.2
    return {"macro_f1":macro_f1,"accuracy":acc,"vss":vss,"lmr":lmr,"edr":edr,"emos":emos,"score":score}

# ===== 训练函数 =====
def train_one_lang(lang, train_data, dev_data, tokenizer, encoder, max_len):
    model = BCCLModel(encoder).to(DEVICE)
    ds_train = BCCLDataset(train_data, tokenizer, max_len)
    ds_dev   = BCCLDataset(dev_data,   tokenizer, max_len)
    loader_tr = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
    loader_dv = DataLoader(ds_dev,   batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_score, no_improve, history = -1, 0, []
    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        total_loss = 0
        all_preds, all_labels, all_ep, all_el = [], [], [], []
        for batch in tqdm(loader_tr, desc=f"Ep{epoch+1} [{lang}]"):
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            slbl = batch["sent_label"].to(DEVICE)
            emo  = batch["emotion"].to(DEVICE)
            out  = model(ids, mask, slbl, emo)
            optimizer.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += out["loss"].item()
            all_preds.extend(out["sent_pred"].tolist())
            all_labels.extend(slbl.tolist())
            all_ep.extend(out["emo_probs"].detach().tolist())
            all_el.extend(emo.tolist())
        tr_m = compute_metrics(all_labels, all_preds, all_el, all_ep)
        tr_m["loss"] = total_loss / len(loader_tr)

        # --- Eval ---
        model.eval()
        ev_p, ev_l, ev_ep, ev_el = [], [], [], []
        with torch.no_grad():
            for batch in loader_dv:
                out = model(batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE))
                ev_p.extend(out["sent_pred"].tolist())
                ev_l.extend(batch["sent_label"].tolist())
                ev_ep.extend(out["emo_probs"].tolist())
                ev_el.extend(batch["emotion"].tolist())
        dv_m = compute_metrics(ev_l, ev_p, ev_el, ev_ep)
        history.append({"epoch":epoch+1,"train":tr_m,"dev":dv_m})
        print(f"  Epoch {epoch+1}: TrainScore={tr_m['score']:.4f} | "
              f"Dev F1={dv_m['macro_f1']:.4f} EMOS={dv_m['emos']:.4f} Score={dv_m['score']:.4f}")

        if dv_m["score"] > best_score:
            best_score, no_improve = dv_m["score"], 0
            os.makedirs("output", exist_ok=True)
            torch.save(model.state_dict(), f"output/{lang}_opt2_guwen_best.pt")
            print(f"  => New best! Score={best_score:.4f}")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  => Early stop at epoch {epoch+1}"); break

    return best_score, history

# ===== Main =====
print("="*60)
print("OPT-2: GuwenBERT（中文）+ XLM-RoBERTa（英文）")
print("="*60)
t0 = time.time()

# 加载数据
zh_train = load_jsonl("data/task1/zh_train.jsonl")
zh_dev   = load_jsonl("data/task1/zh_dev.jsonl")
en_train = load_jsonl("data/task1/en_train.jsonl")
en_dev   = load_jsonl("data/task1/en_dev.jsonl")
print(f"数据加载完成: zh={len(zh_train)}/{len(zh_dev)}, en={len(en_train)}/{len(en_dev)}")

results = {}

# -------- 中文：GuwenBERT --------
print(f"\n{'='*60}")
print("中文模型 — GuwenBERT (古汉语专用底座)")
print(f"  Tokenizer: {GUWEN_SNAP_TOKENIZER}")
print(f"  Model:     {GUWEN_SNAP_MODEL}")
print(f"{'='*60}")

guwen_tok = AutoTokenizer.from_pretrained(GUWEN_SNAP_TOKENIZER)
# config 在 tokenizer snapshot，权重在 model snapshot，分开加载
guwen_cfg = AutoConfig.from_pretrained(GUWEN_SNAP_TOKENIZER)
guwen_enc = AutoModel.from_pretrained(GUWEN_SNAP_MODEL, config=guwen_cfg)
print(f"GuwenBERT hidden_size={guwen_enc.config.hidden_size}, "
      f"num_layers={guwen_enc.config.num_hidden_layers}")

zh_score, zh_hist = train_one_lang("zh", zh_train, zh_dev, guwen_tok, guwen_enc, MAX_LENGTH_ZH)
results["zh"] = {"best_score": zh_score, "model": "GuwenBERT", "history": zh_hist}

# -------- 英文：XLM-RoBERTa（不变）--------
print(f"\n{'='*60}")
print("英文模型 — XLM-RoBERTa-base（保持不变，GuwenBERT不支持英文）")
print(f"{'='*60}")

xlm_tok = AutoTokenizer.from_pretrained(XLM_MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True)
xlm_enc = AutoModel.from_pretrained(XLM_MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True)

en_score, en_hist = train_one_lang("en", en_train, en_dev, xlm_tok, xlm_enc, MAX_LENGTH_EN)
results["en"] = {"best_score": en_score, "model": "XLM-RoBERTa", "history": en_hist}

# ===== Summary =====
print("\n" + "="*60)
print("OPT-2 COMPLETE — 与 Day2 Baseline 对比")
print("="*60)
baseline = {"zh": 0.6462, "en": 0.6310}
for lang in ["zh","en"]:
    b = baseline[lang]
    s = results[lang]["best_score"]
    delta = s - b
    sign  = "↑" if delta > 0 else "↓"
    print(f"  {lang.upper()} [{results[lang]['model']}]: "
          f"Baseline={b:.4f} → OPT-2={s:.4f}  ({sign}{abs(delta):.4f})")

with open("output/opt2_results.json","w",encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nResults → output/opt2_results.json")
print(f"Total time: {(time.time()-t0)/60:.1f} min")
