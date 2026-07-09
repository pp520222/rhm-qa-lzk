"""
BCCL-CSA 队员B — Prompt 工程完整实验（优化版）
N=50条/组，6组共300次推理，预计15-20分钟
"""
import os, sys, json, re, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 150
N_SAMPLES = 50
DEVICE = "cuda"
GENERATE_KWARGS = {"max_new_tokens": 150, "temperature": 0.1, "do_sample": True,
                    "top_p": 0.9, "pad_token_id": None}  # set after tokenizer loaded

EMOTION_DIMS = ["angry","disgusted","fearful","happy","sad","surprised","neutral"]
LABEL2ID = {"positive":0,"negative":1,"neutral":2}

def load_jsonl(path):
    with open(path,"r",encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def parse_output(text, lang="zh"):
    r = {"sentiment": "neutral", "emotion": {d:0.0 for d in EMOTION_DIMS}, "ok":False}
    if lang=="zh":
        if "正面" in text: r["sentiment"]="positive"
        elif "负面" in text: r["sentiment"]="negative"
        elif "中性" in text: r["sentiment"]="neutral"
    else:
        m = re.search(r'sentiment[\s:]+(positive|negative|neutral)', text.lower())
        if m: r["sentiment"]=m.group(1)
    pats = [
        ("angry", r'(angry|愤怒)[\s=：:]+([\d.]+)'),
        ("disgusted", r'(disgust|厌恶)[\sa-z]*[\s=：:]+([\d.]+)'),
        ("fearful", r'(fear|恐惧)[\sa-z]*[\s=：:]+([\d.]+)'),
        ("happy", r'(happy|愉悦)[\s=：:]+([\d.]+)'),
        ("sad", r'(sad|悲伤)[\s=：:]+([\d.]+)'),
        ("surprised", r'(surpris|惊讶)[\sa-z]*[\s=：:]+([\d.]+)'),
        ("neutral", r'(neutral|中性)[\s=：:]+([\d.]+)'),
    ]
    found = 0
    for dim, pat in pats:
        m = re.search(pat, text.lower())
        if m:
            r["emotion"][dim] = float(m.group(2))
            found += 1
    tot = sum(r["emotion"].values())
    if tot > 0: r["emotion"] = {k:v/tot for k,v in r["emotion"].items()}
    else: r["emotion"]["neutral"] = 1.0
    r["ok"] = found > 0
    return r


# ===== PROMPT TEMPLATES =====

ZERO_ZH = "判断文本情感极性(正面/负面/中性)和七种情绪(愤怒、厌恶、恐惧、愉悦、悲伤、惊讶、中性)比例，七项之和=1.0。\n文本：{text}\n严格按格式输出：\n情感极性：[正面/负面/中性]\n情绪分布：愤怒=X.XX, 厌恶=X.XX, 恐惧=X.XX, 愉悦=X.XX, 悲伤=X.XX, 惊讶=X.XX, 中性=X.XX"

FEW_ZH = """参考以下5个示例，学习情感分析的标注方式：

示例1: 文本: 怒雨疾风，禽鸟戚戚；光风霁日，草木欣欣。可见天地不可一日无和气，人心不可一日无喜神。
标注: 情感极性：[正面] 情绪分布：愤怒=0.10, 厌恶=0.05, 恐惧=0.05, 愉悦=0.40, 悲伤=0.10, 惊讶=0.10, 中性=0.20

示例2: 文本: 耳中常闻逆耳之言，心中常有拂心之事，才是进德修行的砥石。
标注: 情感极性：[中性] 情绪分布：愤怒=0.10, 厌恶=0.05, 恐惧=0.10, 愉悦=0.00, 悲伤=0.15, 惊讶=0.00, 中性=0.60

示例3: 文本: 商女不知亡国恨，隔江犹唱后庭花。
标注: 情感极性：[负面] 情绪分布：愤怒=0.10, 厌恶=0.05, 恐惧=0.10, 愉悦=0.00, 悲伤=0.45, 惊讶=0.05, 中性=0.25

示例4: 文本: 德者事业之基，未有基不固而栋宇坚久者。
标注: 情感极性：[中性] 情绪分布：愤怒=0.00, 厌恶=0.00, 恐惧=0.00, 愉悦=0.10, 悲伤=0.00, 惊讶=0.00, 中性=0.90

示例5: 文本: 夸逞功业，炫耀文章，皆是靠外物做人。
标注: 情感极性：[负面] 情绪分布：愤怒=0.15, 厌恶=0.20, 恐惧=0.05, 愉悦=0.00, 悲伤=0.10, 惊讶=0.05, 中性=0.45

现在请为以下新文本标注：
文本: {text}
标注:"""

COT_ZH = "请分两步分析以下文本的情感：\n第一步：识别该文本中的情感关键词或意象，简要说明整体情感基调。\n第二步：输出情感极性和七种情绪比例。\n文本：{text}\n\n最终必须包含一行格式化输出：\n情感极性：[正面/负面/中性]\n情绪分布：愤怒=X.XX, 厌恶=X.XX, 恐惧=X.XX, 愉悦=X.XX, 悲伤=X.XX, 惊讶=X.XX, 中性=X.XX"

ZERO_EN = "Determine sentiment (positive/negative/neutral) and 7 emotion proportions (angry, disgusted, fearful, happy, sad, surprised, neutral; sum=1.0) for this text.\nText: {text}\nOutput STRICTLY in this format:\nSentiment: [positive/negative/neutral]\nEmotion: angry=X.XX, disgusted=X.XX, fearful=X.XX, happy=X.XX, sad=X.XX, surprised=X.XX, neutral=X.XX"

FEW_EN = """Learn from these 5 annotated examples, then label the last text:

Example 1: Text: When plunder becomes a way of life for a group of men living together in society, they create for themselves a legal system that authorizes it and a moral code that glorifies it.
Label: Sentiment: [negative] Emotion: angry=0.25, disgusted=0.25, fearful=0.10, happy=0.00, sad=0.15, surprised=0.05, neutral=0.20

Example 2: Text: The singing girl does not know the sorrow of a conquered kingdom; across the river she still sings the song of the Jade Tree and the Courtyard Flower.
Label: Sentiment: [negative] Emotion: angry=0.05, disgusted=0.05, fearful=0.10, happy=0.00, sad=0.50, surprised=0.05, neutral=0.25

Example 3: Text: A true man finds joy even in hardship; a petty man complains even in paradise.
Label: Sentiment: [positive] Emotion: angry=0.00, disgusted=0.00, fearful=0.00, happy=0.45, sad=0.05, surprised=0.10, neutral=0.40

Example 4: Text: The wise man looks on the world with a cold discerning eye and is careful not to be swayed by hot temper or impulse.
Label: Sentiment: [neutral] Emotion: angry=0.05, disgusted=0.00, fearful=0.05, happy=0.05, sad=0.05, surprised=0.05, neutral=0.75

Example 5: Text: If you strive to make Truth your home you may sometimes be lonely but fawning on the powerful and influential you will feel the chill of solitude for the ages.
Label: Sentiment: [negative] Emotion: angry=0.15, disgusted=0.10, fearful=0.15, happy=0.00, sad=0.30, surprised=0.05, neutral=0.25

Now label:
Text: {text}
Label:"""

COT_EN = "Analyze this text in two steps:\nStep 1: Identify emotional keywords/imagery and describe the overall emotional tone.\nStep 2: Output sentiment and 7 emotion proportions.\nText: {text}\n\nFinal output MUST include one formatted line:\nSentiment: [positive/negative/neutral]\nEmotion: angry=X.XX, disgusted=X.XX, fearful=X.XX, happy=X.XX, sad=X.XX, surprised=X.XX, neutral=X.XX"


print("="*60)
print("队员B — Prompt 完整对比实验")
print(f"N={N_SAMPLES} x 6 configs")
print("="*60)

# Load model
t0 = time.time()
print("\nLoading Qwen2.5-7B (4-bit)...")
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb,
    dtype=torch.float16, device_map="auto", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
GENERATE_KWARGS["pad_token_id"] = tokenizer.pad_token_id
print(f"Loaded: {torch.cuda.memory_allocated()/1e9:.1f}GB VRAM ({time.time()-t0:.0f}s)")

zh_data = load_jsonl("data/task1/zh_dev.jsonl")[:N_SAMPLES]
en_data = load_jsonl("data/task1/en_dev.jsonl")[:N_SAMPLES]

@torch.no_grad()
def run_experiment(data, template, lang, tag):
    results = []
    for item in tqdm(data, desc=f"  {tag}", leave=False):
        text = item["text"]
        prompt = template.format(text=text)
        msgs = [{"role":"user","content":prompt}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
        out_ids = model.generate(**inputs, **GENERATE_KWARGS)
        resp = tokenizer.decode(out_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        parsed = parse_output(resp, lang)
        pred_id = LABEL2ID.get(parsed["sentiment"], 2)
        results.append({
            "label": LABEL2ID[item["sentiment"]["label"]],
            "pred": pred_id,
            "emo_true": [item["emotion"][d] for d in EMOTION_DIMS],
            "emo_pred": [parsed["emotion"][d] for d in EMOTION_DIMS],
            "ok": parsed["ok"]
        })
    labels = [r["label"] for r in results]
    preds = [r["pred"] for r in results]
    te = np.array([r["emo_true"] for r in results])
    pe = np.array([r["emo_pred"] for r in results])
    mf1 = f1_score(labels, preds, average="macro", zero_division=0)
    acc = accuracy_score(labels, preds)
    tn = te/(te.sum(1,keepdims=True)+1e-8); pn = pe/(pe.sum(1,keepdims=True)+1e-8)
    vss = float(np.mean([max(0,cosine_similarity(tn[i:i+1],pn[i:i+1])[0][0]) for i in range(N_SAMPLES)]))
    lmr = float(np.mean(np.argmax(te,1)==np.argmax(pe,1)))
    m = (tn+pn)/2
    jsd = (np.sum(tn*np.log((tn+1e-8)/(m+1e-8)),1)+np.sum(pn*np.log((pn+1e-8)/(m+1e-8)),1))/2
    edr = float(np.mean(1-np.sqrt(np.clip(jsd,0,1))))
    emos = (vss+lmr+edr)/3
    score = mf1*0.5 + emos*0.3 + acc*0.2
    pf = sum(1 for r in results if not r["ok"])/N_SAMPLES
    return {"macro_f1":mf1,"accuracy":acc,"vss":vss,"lmr":lmr,"edr":edr,"emos":emos,"score":score,"parse_fail":pf}

# Run all 6 experiments
all_templates = {
    "zh": {"zero": ZERO_ZH, "few": FEW_ZH, "cot": COT_ZH},
    "en": {"zero": ZERO_EN, "few": FEW_EN, "cot": COT_EN},
}
all_data = {"zh": zh_data, "en": en_data}
results = {}

print("\nRunning experiments...\n")
for lang in ["zh", "en"]:
    print(f"{'='*60}")
    data = all_data[lang]
    for ptype in ["zero", "few", "cot"]:
        t1 = time.time()
        r = run_experiment(data, all_templates[lang][ptype], lang, f"{lang}/{ptype}")
        key = f"{lang}_{ptype}"
        results[key] = r
        print(f"  {'Zero-Shot' if ptype=='zero' else 'Few-Shot(5)' if ptype=='few' else 'CoT':>15}: "
              f"F1={r['macro_f1']:.4f}, EMOS={r['emos']:.4f}, "
              f"Score={r['score']:.4f}, Parse={1-r['parse_fail']:.0%}, Time={time.time()-t1:.0f}s")

# Final table
print(f"\n{'='*60}")
print("Prompt 对比实验结果")
print(f"{'='*60}")
print(f"\n{'Method':<17} {'ZH F1':>8} {'ZH Score':>9} {'EN F1':>8} {'EN Score':>9}")
print("-"*56)
names = {"zero":"Zero-shot","few":"Few-shot (5)","cot":"CoT"}
for ptype, name in names.items():
    zh = results[f"zh_{ptype}"]
    en = results[f"en_{ptype}"]
    print(f"{name:<17} {zh['macro_f1']:>8.4f} {zh['score']:>9.4f} {en['macro_f1']:>8.4f} {en['score']:>9.4f}")

# Best
best_zh_type = max(["zero","few","cot"], key=lambda p: results[f"zh_{p}"]["score"])
best_en_type = max(["zero","few","cot"], key=lambda p: results[f"en_{p}"]["score"])
print(f"\nZH Best: {names[best_zh_type]} (Score={results[f'zh_{best_zh_type}']['score']:.4f})")
print(f"EN Best: {names[best_en_type]} (Score={results[f'en_{best_en_type}']['score']:.4f})")

os.makedirs("output", exist_ok=True)
with open("output/B_prompt_results.json","w",encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

mins = (time.time()-t0)/60
print(f"\nSaved to output/B_prompt_results.json | Total: {mins:.1f} min")
