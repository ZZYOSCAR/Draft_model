"""Speculative decoding — no KV cache version (compatible with custom MoE models)."""
import torch
import time
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFT_DIR = "/root/autodl-tmp/model/LlamaMoE-draft-8-first-last-distilled/final"
VERIFIER_DIR = "/root/autodl-tmp/model/LlamaMoE"
DEVICE = "cuda:0"


def reinit_rope(model):
    for layer in model.model.layers:
        rope = layer.self_attn.rotary_emb
        rope._set_cos_sin_cache(
            seq_len=rope.max_position_embeddings,
            device=rope.inv_freq.device, dtype=torch.float32)


@torch.no_grad()
def autoregressive_baseline(model, input_ids, max_new_tokens, temperature=1.0, top_p=0.9):
    """Greedy/采样自回归生成（无 KV cache）。"""
    generated = []
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        out = model(input_ids, use_cache=False, return_dict=True)
        logits = out.logits[:, -1, :].float()
        if temperature != 1.0:
            logits = logits / temperature
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cum_probs > top_p
            if mask.any():
                cutoff = mask.float().argmax(dim=-1)
                logits[0, sorted_indices[0, cutoff+1:]] = -float('inf')
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated.append(next_token)
        input_ids = torch.cat([input_ids, next_token], dim=-1)
    elapsed = time.perf_counter() - t0
    return torch.cat(generated, dim=-1), max_new_tokens / elapsed


@torch.no_grad()
def speculative_generate(draft, verifier, input_ids, max_new_tokens,
                         gamma=4, temperature=1.0, top_p=0.9, topk=32):
    """Top-k matching speculative decoding (无 KV cache，兼容自定义 MoE 模型)。"""
    draft_calls = 0
    verifier_calls = 0
    total_draft = 0
    total_accepted = 0

    t0 = time.perf_counter()
    prefix_len = input_ids.shape[1]

    while input_ids.shape[1] - prefix_len < max_new_tokens:
        remaining = max_new_tokens - (input_ids.shape[1] - prefix_len)
        k = min(gamma, remaining)

        # ── Draft 逐 token 生成 k 个 ──
        draft_calls += 1
        draft_tokens = []
        draft_ids = input_ids
        for _ in range(k):
            out = draft(draft_ids, use_cache=False, return_dict=True)
            logits = out.logits[:, -1, :].float()
            if temperature != 1.0:
                logits = logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs > top_p
                if mask.any():
                    cutoff = mask.float().argmax(dim=-1)
                    logits[0, sorted_indices[0, cutoff+1:]] = -float('inf')
            probs = torch.softmax(logits, dim=-1)
            token = torch.multinomial(probs, num_samples=1)
            draft_tokens.append(token)
            draft_ids = torch.cat([draft_ids, token], dim=-1)

        # ── Verifier 并行评分全部 draft token ──
        verifier_calls += 1
        all_ids = torch.cat([input_ids] + draft_tokens, dim=-1)
        v_out = verifier(all_ids, use_cache=False, return_dict=True)
        v_logits = v_out.logits[0, prefix_len-1:prefix_len-1+k, :].float()  # [k, V]
        if temperature != 1.0:
            v_logits = v_logits / temperature
        v_topk = torch.topk(v_logits, k=topk, dim=-1).indices  # [k, topk]

        # ── Token-by-token top-k matching ──
        accepted = 0
        for i in range(k):
            d_tok = draft_tokens[i][0, 0].item()
            total_draft += 1
            if d_tok in v_topk[i]:
                input_ids = torch.cat([input_ids, draft_tokens[i]], dim=-1)
                accepted += 1
                total_accepted += 1
            else:
                v_probs = torch.softmax(v_logits[i], dim=-1)
                replacement = torch.multinomial(v_probs, num_samples=1)
                input_ids = torch.cat([input_ids, replacement.unsqueeze(0)], dim=-1)
                break

        if accepted == k and k == gamma:
            bonus_logits = v_out.logits[0, prefix_len-1+k, :].float()
            if temperature != 1.0:
                bonus_logits = bonus_logits / temperature
            bonus = torch.multinomial(torch.softmax(bonus_logits, dim=-1), num_samples=1)
            input_ids = torch.cat([input_ids, bonus.unsqueeze(0)], dim=-1)

    elapsed = time.perf_counter() - t0
    new_tokens = input_ids.shape[1] - prefix_len
    return (input_ids[:, prefix_len:], new_tokens / elapsed,
            total_accepted / max(total_draft, 1),
            total_draft, draft_calls, verifier_calls, elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/root/autodl-tmp/code/val.txt")
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--topk", type=int, default=32, help="Top-k for acceptance criterion")
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()

    with open(args.prompts) as f:
        prompts = [l.strip() for l in f if l.strip()][:args.num_samples]

    tokenizer = AutoTokenizer.from_pretrained(DRAFT_DIR, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading draft model...")
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_DIR, torch_dtype=torch.float16, trust_remote_code=True)
    draft.eval()
    draft.config.use_cache = False
    draft.to(DEVICE)
    reinit_rope(draft)
    for m in draft.modules():
        if hasattr(m, "add_noise") and getattr(m, "add_noise"):
            m.add_noise = False

    print("Loading verifier model...")
    verifier = AutoModelForCausalLM.from_pretrained(VERIFIER_DIR, torch_dtype=torch.float16, trust_remote_code=True)
    verifier.eval()
    verifier.config.use_cache = False
    verifier.to(DEVICE)
    reinit_rope(verifier)
    for m in verifier.modules():
        if hasattr(m, "add_noise") and getattr(m, "add_noise"):
            m.add_noise = False

    print(f"\nSpeculative Decoding: gamma={args.gamma}, topk={args.topk}, max_tokens={args.max_tokens}")
    print(f"Prompts: {len(prompts)}")
    print("=" * 80)

    ar_tps_list, sd_tps_list = [], []
    total_accept, total_draft_tokens = 0, 0

    for idx, prompt in enumerate(prompts):
        enc = tokenizer(prompt, truncation=True, max_length=64, padding=False, return_tensors="pt")
        input_ids = enc["input_ids"].to(DEVICE)

        # Autoregressive baseline
        _, ar_tps = autoregressive_baseline(verifier, input_ids.clone(), args.max_tokens,
                                            args.temperature, args.top_p)

        # Speculative decoding
        sd_out, sd_tps, acc_rate, n_draft, n_d, n_v, _ = speculative_generate(
            draft, verifier, input_ids.clone(), args.max_tokens,
            gamma=args.gamma, temperature=args.temperature, top_p=args.top_p, topk=args.topk)

        ar_tps_list.append(ar_tps)
        sd_tps_list.append(sd_tps)
        total_accept += int(acc_rate * n_draft)
        total_draft_tokens += n_draft

        sd_text = tokenizer.decode(sd_out[0], skip_special_tokens=True)
        print(f"\nPrompt {idx+1}: {prompt[:70]}...")
        print(f"  AR:  {ar_tps:.2f} tok/s")
        print(f"  SD:  {sd_tps:.2f} tok/s  |  acc={acc_rate:.1%}  |  γ={n_draft} drafted  |  "
              f"draft_calls={n_d}  ver_calls={n_v}")
        print(f"  Speedup: {sd_tps/ar_tps:.2f}x")
        print(f"  Output: {sd_text[:100]}...")

    avg_ar = sum(ar_tps_list) / len(ar_tps_list) if ar_tps_list else 0
    avg_sd = sum(sd_tps_list) / len(sd_tps_list) if sd_tps_list else 0
    overall_acc = total_accept / max(total_draft_tokens, 1)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print(f"  AR throughput:      {avg_ar:.2f} tok/s")
    print(f"  SD throughput:      {avg_sd:.2f} tok/s")
    print(f"  Speedup:            {avg_sd/avg_ar:.2f}x" if avg_ar > 0 else "  Speedup: N/A")
    print(f"  Acceptance rate:    {overall_acc:.1%}")
    print(f"  GPU peak mem:       {torch.cuda.max_memory_allocated(DEVICE)/1e9:.1f} GB")
    # Theoretical max speedup with infinite accept and instant draft:
    # AR: 1 token/verifier_call. SD: (gamma+1) tokens/verifier_call at 100% accept.
    # Speedup ≈ (gamma+1) * accept_rate / (1 + gamma * draft_cost_ratio)
    print(f"  Theoretical max:    ~{(args.gamma + 1) * overall_acc:.2f}x (if draft were instant)")


if __name__ == "__main__":
    main()
