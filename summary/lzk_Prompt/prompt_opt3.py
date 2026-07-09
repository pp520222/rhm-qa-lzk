"""
OPT-3: Few-shot book_diverse 策略
改进点：
  1. 示例覆盖全部11本书（book_diverse），替代原来5个固定示例
  2. 严格 JSON 输出格式，彻底解决解析失败（原48%失败率）
  3. 失败时自动重试最多2次
  4. 保留 Zero-shot 和 CoT 作为对照
"""
import os, sys, json, re, time
sys.path.insert(0, ".")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
CACHE_DIR  = "./model_cache"
N_SAMPLES  = 50
MAX_RETRY  = 2
DEVICE     = "cuda"
EMOTION_DIMS = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
LABEL2ID     = {"positive":0,"negative":1,"neutral":2}

def load_jsonl(p):
    with open(p, 'r', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

# ===== OPT-3 核心：严格 JSON 解析 =====
def parse_json_output(text):
    """
    期望模型输出纯 JSON，如：
    {"sentiment":"positive","emotions":{"angry":0.1,...}}
    解析失败返回 None（触发重试）。
    """
    # 先尝试找 JSON 块
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

    # 验证字段
    sent = obj.get("sentiment", "").lower()
    if sent not in ("positive", "negative", "neutral"):
        return None
    emo_raw = obj.get("emotions", obj.get("emotion", ))
    if not isinstance(emo_raw, dict):
        return None

    emo = {}
    for d in EMOTION_DIMS:
        v = emo_raw.get(d, 0.0)
        try:
            emo[d] = float(v)
        except (TypeError, ValueError):
            emo[d] = 0.0

    tot = sum(emo.values())
    if tot > 0:
        emo = {k: v / tot for k, v in emo.items()}
    else:
        emo["neutral"] = 1.0

    return {"sentiment": sent, "emotion": emo, "ok": True}

# ===== 构建 book_diverse 示例块 =====
def build_book_diverse_block(examples, lang):
    """用11本书各1个示例构建 Few-shot 前缀"""
    lines = []
    for i, e in enumerate(examples, 1):
        text  = e["en_text"] if lang == "en" else e["zh_text"]
        sent  = e["sent"]
        emo   = e["emotion"]
        emo_s = ", ".join(f'"{k}":{v:.2f}' for k, v in emo.items())
        lines.append(
            f'Example {i} [{e["book"]}]:\n'
            f'Text: {text}\n'
            f'Output: {{"sentiment":"{sent}","emotions":{{{emo_s}}}}}'
        )
    return "\n\n".join(lines)

# ===== Prompt 模板 =====
def make_few_prompt(text, examples_block, lang):
    if lang == "zh":
        return (
            "你是情感分析专家。以下是来自不同中国古典名著的标注示例，"
            "学习后对新文本进行标注。\n\n"
            f"{examples_block}\n\n"
            "Now label the following text. "
            "Output ONLY valid JSON with keys 'sentiment' (positive/negative/neutral) "
            "and 'emotions' (dict with keys: angry, disgusted, fearful, happy, sad, surprised, neutral; values sum to 1.0). "
            "NO other text.\n\n"
            f'Text: {text}\nOutput:'
        )
    else:
        return (
            "You are a sentiment analysis expert. "
            "Below are annotated examples from different Chinese literary classics.\n\n"
            f"{examples_block}\n\n"
            "Now label the following text. "
            "Output ONLY valid JSON with keys 'sentiment' (positive/negative/neutral) "
            "and 'emotions' (dict with keys: angry, disgusted, fearful, happy, sad, surprised, neutral; values sum to 1.0). "
            "NO other text.\n\n"
            f'Text: {text}\nOutput:'
        )

def make_zero_prompt(text, lang):
    if lang == "zh":
        return (
            "判断以下中文文本的情感极性和七种情绪比例（七项之和=1.0）。\n"
            "输出格式：仅输出 JSON，键为 'sentiment'（positive/negative/neutral）"
            "和 'emotions'（含 angry, disgusted, fearful, happy, sad, surprised, neutral），"
            "不得有任何其他内容。\n\n"
            f"Text: {text}\nOutput:"
        )
    else:
        return (
            "Determine the sentiment (positive/negative/neutral) and 7 emotion proportions "
            "(sum=1.0) for this text.\n"
            "Output ONLY valid JSON: {\"sentiment\":\"...\","
            "\"emotions\":{\"angry\":X.XX,\"disgusted\":X.XX,\"fearful\":X.XX,"
            "\"happy\":X.XX,\"sad\":X.XX,\"surprised\":X.XX,\"neutral\":X.XX}}. "
            "NO other text.\n\n"
            f"Text: {text}\nOutput:"
        )

# ===== 推理函数（含重试）=====
@torch.no_grad()
def run_one(model, tokenizer, prompt, gen_kwargs, max_retry=MAX_RETRY):
    for attempt in range(max_retry + 1):
        msgs = [{"role": "user", "content": prompt}]
        fmt  = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            fmt, return_tensors="pt", truncation=True, max_length=4096
        ).to(DEVICE)
        out_ids = model.generate(**inputs, **gen_kwargs)
        resp = tokenizer.decode(
            out_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        parsed = parse_json_output(resp)
        if parsed is not None:
            return parsed, attempt + 1  # 成功
    # 所有重试失败，返回默认值
    return {"sentiment": "neutral",
            "emotion": {d: (1.0 if d == "neutral" else 0.0) for d in EMOTION_DIMS},
            "ok": False}, max_retry + 1

# ===== 评测函数 =====
def evaluate(model, tokenizer, data, prompt_fn, gen_kwargs, tag):
    results, retry_counts = [], []
    for item in tqdm(data, desc=f"  {tag}", leave=False):
        prompt = prompt_fn(item["text"])
        parsed, tries = run_one(model, tokenizer, prompt, gen_kwargs)
        pred_id = LABEL2ID.get(parsed["sentiment"], 2)
        results.append({
            "label": LABEL2ID[item["sentiment"]["label"]],
            "pred":  pred_id,
            "emo_true": [item["emotion"][d] for d in EMOTION_DIMS],
            "emo_pred": [parsed["emotion"][d] for d in EMOTION_DIMS],
            "ok": parsed["ok"]
        })
        retry_counts.append(tries)

    labels = [r["label"] for r in results]
    preds  = [r["pred"]  for r in results]
    te = np.array([r["emo_true"] for r in results])
    pe = np.array([r["emo_pred"] for r in results])
    n  = len(results)

    mf1 = f1_score(labels, preds, average="macro", zero_division=0)
    acc = accuracy_score(labels, preds)
    tn  = te / (te.sum(1, keepdims=True) + 1e-8)
    pn  = pe / (pe.sum(1, keepdims=True) + 1e-8)
    vss = float(np.mean([
        max(0, cosine_similarity(tn[i:i+1], pn[i:i+1])[0][0]) for i in range(n)
    ]))
    lmr = float(np.mean(np.argmax(te, 1) == np.argmax(pe, 1)))
    m   = (tn + pn) / 2
    jsd = (np.sum(tn*np.log((tn+1e-8)/(m+1e-8)), 1) +
           np.sum(pn*np.log((pn+1e-8)/(m+1e-8)), 1)) / 2
    edr  = float(np.mean(1 - np.sqrt(np.clip(jsd, 0, 1))))
    emos = (vss + lmr + edr) / 3
    score = mf1 * 0.5 + emos * 0.3 + acc * 0.2

    parse_fail = sum(1 for r in results if not r["ok"]) / n
    avg_retry  = sum(retry_counts) / n

    return {
        "macro_f1": mf1, "accuracy": acc,
        "vss": vss, "lmr": lmr, "edr": edr, "emos": emos, "score": score,
        "parse_fail": parse_fail, "avg_retry": avg_retry
    }

# ===== Main =====
print("=" * 60)
print("OPT-3: Few-shot book_diverse + JSON 严格输出")
print("=" * 60)
t0 = time.time()

# 加载示例库
with open("output/book_diverse_examples.json", "r", encoding="utf-8") as f:
    examples = json.load(f)
print(f"示例库：{len(examples)} 条，覆盖 {len(set(e['book'] for e in examples))} 本书")

# 加载模型
print("\n加载 Qwen2.5-7B-Instruct (4-bit)...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb,
    torch_dtype=torch.float16, device_map="auto",
    trust_remote_code=True, cache_dir=CACHE_DIR
)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, trust_remote_code=True, cache_dir=CACHE_DIR
)
tokenizer.pad_token = tokenizer.eos_token
gen_kwargs = {
    "max_new_tokens": 120,
    "temperature": 0.05,   # 更低温度，输出更稳定
    "do_sample": True,
    "top_p": 0.9,
    "pad_token_id": tokenizer.pad_token_id
}
vram = torch.cuda.memory_allocated() / 1e9
print(f"模型加载完成：{vram:.1f}GB VRAM ({time.time()-t0:.0f}s)")

# 数据
zh_data = load_jsonl("data/task1/zh_dev.jsonl")[:N_SAMPLES]
en_data = load_jsonl("data/task1/en_dev.jsonl")[:N_SAMPLES]

# 构建 book_diverse prompt 块
zh_block = build_book_diverse_block(examples, "zh")
en_block  = build_book_diverse_block(examples, "en")

# 定义所有实验配置
experiments = [
    # tag,  data,     prompt_fn
    ("ZH Zero-shot",      zh_data, lambda t: make_zero_prompt(t, "zh")),
    ("ZH Few-book_diverse", zh_data, lambda t: make_few_prompt(t, zh_block, "zh")),
    ("EN Zero-shot",      en_data, lambda t: make_zero_prompt(t, "en")),
    ("EN Few-book_diverse", en_data, lambda t: make_few_prompt(t, en_block, "en")),
]

results = {}
print("\n开始实验...\n")
for tag, data, prompt_fn in experiments:
    t1 = time.time()
    r  = evaluate(model, tokenizer, data, prompt_fn, gen_kwargs, tag)
    results[tag] = r
    elapsed = time.time() - t1
    print(
        f"  {tag:<25}: F1={r['macro_f1']:.4f}  EMOS={r['emos']:.4f}  "
        f"Score={r['score']:.4f}  "
        f"ParseFail={r['parse_fail']:.0%}  AvgRetry={r['avg_retry']:.2f}  "
        f"({elapsed:.0f}s)"
    )

# ===== 与原结果对比 =====
print(f"\n{'='*60}")
print("OPT-3 vs 原始 Few-shot 对比（工作日志 Day 7）")
print(f"{'='*60}")
orig = {"ZH Zero-shot": 0.6637, "ZH Few-shot(原)": 0.4228,
        "EN Zero-shot": 0.7684, "EN Few-shot(原)": 0.4442}
print(f"  {'方法':<25} {'新Score':>9} {'原Score':>9} {'变化':>8}")
print("-" * 55)
for tag, r in results.items():
    new_s = r["score"]
    # 映射到原始记录
    if "Zero" in tag and "ZH" in tag:
        orig_s = orig["ZH Zero-shot"]
    elif "Zero" in tag and "EN" in tag:
        orig_s = orig["EN Zero-shot"]
    elif "Few" in tag and "ZH" in tag:
        orig_s = orig["ZH Few-shot(原)"]
    else:
        orig_s = orig["EN Few-shot(原)"]
    delta = new_s - orig_s
    sign  = "↑" if delta > 0 else "↓"
    print(f"  {tag:<25} {new_s:>9.4f} {orig_s:>9.4f} {sign}{abs(delta):.4f}")

os.makedirs("output", exist_ok=True)
with open("output/opt3_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存 → output/opt3_results.json")
print(f"总耗时: {(time.time()-t0)/60:.1f} 分钟")
