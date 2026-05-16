import os
import math
import json
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/root/autodl-tmp/model/LlamaMoE"
TRAIN_FILE = "/root/autodl-tmp/code/train.txt"
VAL_FILE = "/root/autodl-tmp/code/val.txt"

OUT_DIR = "/root/autodl-tmp/data/offline_distill"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Use fp32 for teacher forward pass to avoid fp16 NaN in MoE attention.
# Data generation is one-time; correctness matters more than speed.
TEACHER_DTYPE = torch.float32
SAVE_DTYPE = torch.float16  # Save as fp16 to match training pipeline

MAX_LENGTH = 128
TOPK = 32

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "val"), exist_ok=True)


def load_lines(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                samples.append(text)
    return samples


@torch.no_grad()
def process_split(texts, split, tokenizer, teacher_model):
    save_dir = os.path.join(OUT_DIR, split)

    for idx, text in enumerate(texts):
        enc = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        outputs = teacher_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

        logits = outputs.logits[0].float()  # [T, V], force fp32

        # NaN check: if teacher produces NaN even in fp32, skip this sample
        if torch.isnan(logits).any():
            print(f"[{split}] WARNING: NaN in teacher logits at idx={idx}, skipping")
            continue

        # Clamp for safety before top-k
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        topk_logits, topk_ids = torch.topk(logits.float(), k=TOPK, dim=-1)

        sample = {
            "input_ids": input_ids[0].cpu(),
            "attention_mask": attention_mask[0].cpu(),
            "labels": input_ids[0].cpu().clone(),
            "teacher_topk_ids": topk_ids.cpu(),
            "teacher_topk_logits": topk_logits.cpu().to(SAVE_DTYPE),
        }

        torch.save(sample, os.path.join(save_dir, f"{idx:06d}.pt"))

        if idx % 10 == 0:
            print(f"[{split}] saved {idx}/{len(texts)}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    teacher_model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=TEACHER_DTYPE,
        trust_remote_code=True,
    ).to(DEVICE)
    teacher_model.eval()

    # Disable MoE gate noise to avoid NaN
    for m in teacher_model.modules():
        if hasattr(m, "add_noise") and getattr(m, "add_noise"):
            m.add_noise = False

    # Reinitialize RoPE cos/sin caches — non-persistent buffers may be zeroed during load
    for layer in teacher_model.model.layers:
        layer.self_attn.rotary_emb._set_cos_sin_cache(
            seq_len=layer.self_attn.rotary_emb.max_position_embeddings,
            device=layer.self_attn.rotary_emb.inv_freq.device,
            dtype=torch.float32,
        )

    train_texts = load_lines(TRAIN_FILE)
    val_texts = load_lines(VAL_FILE)

    process_split(train_texts, "train", tokenizer, teacher_model)
    process_split(val_texts, "val", tokenizer, teacher_model)

    meta = {
        "model_dir": MODEL_DIR,
        "max_length": MAX_LENGTH,
        "topk": TOPK,
        "train_size": len(train_texts),
        "val_size": len(val_texts),
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("done:", OUT_DIR)


if __name__ == "__main__":
    main()