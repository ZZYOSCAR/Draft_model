"""Minimal training script to verify the training loop works end-to-end."""
import os, math, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import List, Dict, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

STUDENT_DIR = "/root/autodl-tmp/model/LlamaMoE-draft-16-mixed"
SAVE_DIR = "/root/autodl-tmp/model/LlamaMoE-draft-16-mixed-distilled"
DATA_DIR = "/root/autodl-tmp/data/offline_distill"
DEVICE = "cuda:0"
RESUME_STEP = 0  # start fresh

BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
NUM_EPOCHS = 20
LR = 5e-6
TRAIN_LAST_N = 4  # train last 4 layers out of 16 (memory constraint)
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
LOG_EVERY = 10
EVAL_EVERY = 40
SAVE_EVERY = 40
TEMPERATURE = 2.0
ALPHA_CE = 0.3
ALPHA_KL = 1.0
KL_WARMUP_STEPS = 80

# ── Dataset ──────────────────────────────────────────────
class OfflineDraftDataset(Dataset):
    def __init__(self, data_dir):
        self.files = sorted([os.path.join(data_dir, x) for x in os.listdir(data_dir) if x.endswith(".pt")])
    def __len__(self): return len(self.files)
    def __getitem__(self, idx): return torch.load(self.files[idx], map_location="cpu")

@dataclass
class OfflineCollator:
    pad_to_multiple_of: Optional[int] = 8
    def __call__(self, features: List[Dict]):
        batch_size = len(features)
        max_len = max(x["input_ids"].shape[0] for x in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of
        k = features[0]["teacher_topk_ids"].shape[-1]
        input_ids = torch.full((batch_size, max_len), 0, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        teacher_topk_ids = torch.zeros((batch_size, max_len, k), dtype=torch.long)
        teacher_topk_logits = torch.zeros((batch_size, max_len, k), dtype=torch.float32)
        for i, x in enumerate(features):
            seq_len = x["input_ids"].shape[0]
            input_ids[i, :seq_len] = x["input_ids"]
            attention_mask[i, :seq_len] = x["attention_mask"]
            labels[i, :seq_len] = x["labels"]
            teacher_topk_ids[i, :seq_len] = x["teacher_topk_ids"]
            teacher_topk_logits[i, :seq_len] = x["teacher_topk_logits"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
                "teacher_topk_ids": teacher_topk_ids, "teacher_topk_logits": teacher_topk_logits}

# ── Losses ───────────────────────────────────────────────
def causal_ce_loss(logits, labels):
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

def topk_distill_loss(student_logits, teacher_topk_ids, teacher_topk_logits, labels, temperature=2.0):
    s = student_logits[:, :-1, :].contiguous().float()
    t_ids = teacher_topk_ids[:, :-1, :].contiguous()
    t_logits = teacher_topk_logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = (shift_labels != -100).float()
    gathered_student = torch.gather(s, dim=-1, index=t_ids)
    s_log_prob = torch.clamp(torch.log_softmax(gathered_student / temperature, dim=-1), min=-100.0)
    t_scaled = t_logits / temperature
    t_scaled = t_scaled - t_scaled.max(dim=-1, keepdim=True).values
    t_prob = torch.softmax(t_scaled, dim=-1)
    log_t_prob = t_scaled - torch.logsumexp(t_scaled, dim=-1, keepdim=True)
    kl_per_token = torch.sum(t_prob * (log_t_prob - s_log_prob), dim=-1)
    kl = (kl_per_token * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    return kl * (temperature ** 2)

# ── Main ─────────────────────────────────────────────────
def main():
    resume_step = RESUME_STEP
    os.makedirs(SAVE_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_DIR, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model (from checkpoint if resuming)
    if resume_step > 0:
        load_dir = os.path.join(SAVE_DIR, f"step_{resume_step}")
        if os.path.exists(load_dir):
            print(f"Resuming from checkpoint: {load_dir}")
        else:
            print(f"Checkpoint {load_dir} not found, starting fresh")
            load_dir = STUDENT_DIR
            resume_step = 0
    else:
        load_dir = STUDENT_DIR
    print(f"Loading model from: {load_dir}")
    model = AutoModelForCausalLM.from_pretrained(load_dir, torch_dtype=torch.float32, trust_remote_code=True)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    model.to(DEVICE)

    # Reinit RoPE
    for layer in model.model.layers:
        layer.self_attn.rotary_emb._set_cos_sin_cache(
            seq_len=layer.self_attn.rotary_emb.max_position_embeddings,
            device=layer.self_attn.rotary_emb.inv_freq.device, dtype=torch.float32)

    # Train last N layers + lm_head
    for p in model.parameters():
        p.requires_grad = False
    n_layers = len(model.model.layers)
    train_n = min(TRAIN_LAST_N, n_layers)
    for layer in model.model.layers[-train_n:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.lm_head.parameters():
        p.requires_grad = True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Total layers: {n_layers}, training last {train_n} + lm_head")
    print(f"Trainable params: {sum(p.numel() for p in trainable_params)}")

    # Data
    train_dataset = OfflineDraftDataset(os.path.join(DATA_DIR, "train"))
    val_dataset = OfflineDraftDataset(os.path.join(DATA_DIR, "val"))
    collator = OfflineCollator()
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collator, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collator, num_workers=0, pin_memory=True)

    # Optimizer
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.03),
                                                 num_training_steps=total_steps)

    print("Starting training...")
    global_step = resume_step
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss, running_ce, running_kl = 0.0, 0.0, 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            teacher_topk_ids = batch["teacher_topk_ids"].to(DEVICE)
            teacher_topk_logits = batch["teacher_topk_logits"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                           use_cache=False, return_dict=True)
            logits = outputs.logits.float()

            # NaN check
            if torch.isnan(logits).any():
                print(f"[FATAL] NaN logits at epoch={epoch} step={step}! Aborting.")
                return

            ce = causal_ce_loss(logits, labels)
            kl = topk_distill_loss(logits, teacher_topk_ids, teacher_topk_logits, labels, TEMPERATURE)
            effective_kl = min(global_step, KL_WARMUP_STEPS) / KL_WARMUP_STEPS
            alpha_kl_now = ALPHA_KL * effective_kl
            loss = (ALPHA_CE * ce + alpha_kl_now * kl) / GRAD_ACCUM_STEPS

            if not torch.isfinite(loss):
                print(f"[FATAL] Non-finite loss at epoch={epoch} step={step}! "
                      f"ce={ce.item():.4f} kl={kl.item():.4f}")
                return

            loss.backward()

            running_loss += loss.item() * GRAD_ACCUM_STEPS
            running_ce += ce.item()
            running_kl += kl.item()

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                # Check grad health
                total_norm = 0.0
                for p in trainable_params:
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                total_norm = total_norm ** 0.5

                if total_norm == float('inf') or (total_norm != total_norm):
                    print(f"[FATAL] Bad grad norm={total_norm} at step={global_step}")
                    return

                torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % LOG_EVERY == 0:
                    print(f"[epoch {epoch}] step={global_step:4d} "
                          f"loss={running_loss/LOG_EVERY:.4f} "
                          f"ce={running_ce/LOG_EVERY:.4f} "
                          f"kl={running_kl/LOG_EVERY:.4f} "
                          f"kl_alpha={alpha_kl_now:.3f} "
                          f"grad_norm={total_norm:.2f} "
                          f"lr={scheduler.get_last_lr()[0]:.2e}")
                    running_loss, running_ce, running_kl = 0.0, 0.0, 0.0

                if global_step % EVAL_EVERY == 0:
                    model.eval()
                    val_loss, val_steps = 0.0, 0
                    with torch.no_grad():
                        for val_batch in val_loader:
                            if val_steps >= 20: break
                            v_out = model(input_ids=val_batch["input_ids"].to(DEVICE),
                                         attention_mask=val_batch["attention_mask"].to(DEVICE),
                                         use_cache=False, return_dict=True)
                            val_loss += causal_ce_loss(v_out.logits.float(), val_batch["labels"].to(DEVICE)).item()
                            val_steps += 1
                    avg_val = val_loss / max(val_steps, 1)
                    print(f"[eval step {global_step}] val_ce={avg_val:.4f} val_ppl={math.exp(min(avg_val, 20)):.2f}")
                    model.train()

                if global_step % SAVE_EVERY == 0:
                    ckpt_dir = os.path.join(SAVE_DIR, f"step_{global_step}")
                    # Remove previous checkpoint to conserve disk space
                    prev_ckpt = os.path.join(SAVE_DIR, f"step_{global_step - SAVE_EVERY}")
                    if os.path.exists(prev_ckpt):
                        import shutil
                        shutil.rmtree(prev_ckpt)
                        print(f"[save] removed previous checkpoint: {prev_ckpt}")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    print(f"[save] checkpoint saved to {ckpt_dir}")

    # Save final
    final_dir = os.path.join(SAVE_DIR, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Done! Final model saved to {final_dir}")

if __name__ == "__main__":
    main()
