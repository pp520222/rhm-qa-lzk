"""Chinese QLoRA strategy search script."""
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(os.getcwd(), "model_cache"))

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

REMOTE_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_MODEL_DIR = Path("model_cache") / "Qwen2.5-7B-Instruct"
MODEL_NAME = str(LOCAL_MODEL_DIR) if (LOCAL_MODEL_DIR / "config.json").exists() else REMOTE_MODEL_NAME

SEED = 20260707
BATCH_SIZE = 1
EPOCHS = 1
LOG_EVERY = 20
EMOTION_DIMS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_rows(rows, limit, seed):
    if not limit or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    sampled = rows[:]
    rng.shuffle(sampled)
    return sampled[:limit]


def build_prompt(text, style):
    if style == "zh":
        return (
            "判断文本情感极性和七种情绪分布。"
            "情绪为 angry, disgusted, fearful, happy, sad, surprised, neutral。"
            "请严格只输出两行：\n"
            "情感极性: [positive/negative/neutral]\n"
            "情绪分布: angry=X.XX, disgusted=X.XX, fearful=X.XX, happy=X.XX, sad=X.XX, surprised=X.XX, neutral=X.XX\n\n"
            f"文本: {text}\n\n请输出:"
        )
    return (
        "Analyze sentiment polarity and emotion distribution for the Chinese text. "
        "Emotions: angry, disgusted, fearful, happy, sad, surprised, neutral. "
        "Strictly output two lines:\n"
        "Sentiment: [positive/negative/neutral]\n"
        "Emotion: angry=X.XX, disgusted=X.XX, fearful=X.XX, happy=X.XX, sad=X.XX, surprised=X.XX, neutral=X.XX\n\n"
        f"Text: {text}\n\nOutput:"
    )


def build_target(label, emotion, style):
    emo = ", ".join(f"{dim}={float(emotion[dim]):.2f}" for dim in EMOTION_DIMS)
    if style == "zh":
        return f"情感极性: {label}\n情绪分布: {emo}"
    return f"Sentiment: {label}\nEmotion: {emo}"


class PromptDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len, style):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.style = style

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        prompt = build_prompt(row["text"], self.style)
        target = build_target(row["sentiment"]["label"], row["emotion"], self.style)
        prompt_ids = self.tokenizer(f"{prompt}\n", add_special_tokens=False)["input_ids"]
        target_ids = self.tokenizer(f"{target}{self.tokenizer.eos_token}", add_special_tokens=False)["input_ids"]
        target_ids = target_ids[: min(len(target_ids), self.max_len // 2)]
        prompt_ids = prompt_ids[-(self.max_len - len(target_ids)) :]
        input_ids = prompt_ids + target_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + target_ids.copy()
        pad_len = self.max_len - len(input_ids)
        if pad_len > 0:
            input_ids += [self.tokenizer.pad_token_id] * pad_len
            attention_mask += [0] * pad_len
            labels += [-100] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def validate_dataset(dataset):
    counts = [int((dataset[i]["labels"] != -100).sum().item()) for i in range(min(20, len(dataset)))]
    if not counts or min(counts) <= 0:
        raise RuntimeError(f"Invalid supervised token counts: {counts}")
    print(f"supervised token check: min={min(counts)}, max={max(counts)}", flush=True)


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[name.strip() for name in args.target_modules.split(",") if name.strip()],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--style", choices=["zh", "en"], default="zh")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    random.seed(SEED)
    torch.manual_seed(SEED)
    all_rows = load_jsonl("data/task1/zh_train.jsonl")
    train_rows = sample_rows(all_rows, args.limit, SEED)
    label_counts = Counter(row["sentiment"]["label"] for row in train_rows)
    output_dir = Path(args.output_dir)
    print(
        f"zh strategy config: tag={args.tag}, style={args.style}, samples={len(train_rows)}/{len(all_rows)}, "
        f"counts={dict(label_counts)}, max_length={args.max_length}, grad_accum={args.grad_accum}, "
        f"lr={args.lr}, r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}, "
        f"modules={args.target_modules}, output={output_dir}",
        flush=True,
    )

    model, tokenizer = load_model(args)
    dataset = PromptDataset(train_rows, tokenizer, args.max_length, args.style)
    validate_dataset(dataset)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, (len(loader) // args.grad_accum) * EPOCHS)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.05), total_steps)

    start = time.time()
    total_loss = 0.0
    optimizer.zero_grad()
    for epoch in range(EPOCHS):
        progress = tqdm(loader, desc=f"{args.tag} epoch {epoch+1}/{EPOCHS}", mininterval=1.0)
        for i, batch in enumerate(progress):
            out = model(
                input_ids=batch["input_ids"].cuda(),
                attention_mask=batch["attention_mask"].cuda(),
                labels=batch["labels"].cuda(),
            )
            loss = out.loss / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {i+1}")
            loss.backward()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            current_loss = float(loss.item()) * args.grad_accum
            total_loss += current_loss
            progress.set_postfix(loss=f"{current_loss:.4f}")
            if (i + 1) % LOG_EVERY == 0 or (i + 1) == len(loader):
                elapsed = time.time() - start
                eta = (len(loader) - (i + 1)) * elapsed / max(1, i + 1) / 60
                gpu = torch.cuda.memory_allocated() / 1024**3
                print(
                    f"[{args.tag}] step {i+1}/{len(loader)} loss={current_loss:.4f} "
                    f"gpu={gpu:.2f}GB elapsed={elapsed/60:.1f}min eta={eta:.1f}min",
                    flush=True,
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    summary = {
        "tag": args.tag,
        "style": args.style,
        "avg_loss": total_loss / max(1, len(loader) * EPOCHS),
        "elapsed_minutes": (time.time() - start) / 60,
        "samples": len(train_rows),
        "label_counts": dict(label_counts),
        "target_modules": [name.strip() for name in args.target_modules.split(",") if name.strip()],
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "learning_rate": args.lr,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "output_dir": str(output_dir),
    }
    summary_path = Path("output") / f"{args.tag}_train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved adapter to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
