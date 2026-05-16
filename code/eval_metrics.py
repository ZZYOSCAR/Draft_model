import math
import time
from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F


def seq_ce_token_sum(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, int]:
    """返回 cross-entropy 损失之和（对有效 token），以及有效 token 数量。"""
    vocab_size = logits.size(-1)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    # reduction=sum 返回总 loss（忽略 -100）
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )
    valid = (shift_labels != -100).sum().item()
    return float(loss.item()), int(valid)


def top1_correct_count(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[int, int]:
    """返回 top1 正确数与有效 token 数量。"""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    preds = shift_logits.argmax(dim=-1)
    mask = shift_labels != -100
    correct = int(((preds == shift_labels) & mask).sum().item())
    total = int(mask.sum().item())
    return correct, total


def topk_kl_sum(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
) -> Tuple[float, int]:
    """基于 teacher top-k 的 KL（返回 KL 总和 和 有效位置数）。

    注意：输出单位与 train_8 中 topk_distill_loss 的返回保持一致（乘以 temperature^2）。
    强制 fp32 计算以防止 fp16 softmax 溢出。
    """
    s = student_logits[:, :-1, :].contiguous().float()
    t_ids = teacher_topk_ids[:, :-1, :].contiguous()
    t_logits = teacher_topk_logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()

    valid_mask = (shift_labels != -100).float()

    gathered_student = torch.gather(s, dim=-1, index=t_ids)

    s_log_prob = torch.log_softmax(gathered_student / temperature, dim=-1)
    s_log_prob = torch.clamp(s_log_prob, min=-100.0)

    # Teacher probs with max-subtraction for numerical stability
    t_scaled = t_logits / temperature
    t_scaled = t_scaled - t_scaled.max(dim=-1, keepdim=True).values
    t_prob = torch.softmax(t_scaled, dim=-1)
    log_t_prob = t_scaled - torch.logsumexp(t_scaled, dim=-1, keepdim=True)

    kl = torch.sum(t_prob * (log_t_prob - s_log_prob), dim=-1)
    kl = (kl * valid_mask).sum().item()
    valid = int(valid_mask.sum().item())
    return float(kl * (temperature ** 2)), valid


def topk_overlap_counts(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    labels: torch.Tensor,
    k: int = 32,
) -> Tuple[int, int, int]:
    """返回 (student_topk_vs_teacher_intersection_count, student_top1_in_teacher_count, valid_positions)

    - intersection_count: 对每个位置统计 student top-k 中有多少个 token 在 teacher top-k 中，累加得到总数。
    - student_top1_in_teacher_count: 统计 student top-1 是否落在 teacher top-k 中的计数。
    - valid_positions: 有效位置数（labels != -100，shift 后）。
    """
    # 对齐到 shift 后的位置：student_logits 的前 seq-1 个位置对应 shift_labels
    s = student_logits[:, :-1, :].contiguous()  # B, S-1, V
    t_ids = teacher_topk_ids[:, :-1, :].contiguous()  # B, S-1, K_t
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100

    # student top-k (对 vocab 做 topk) 在 shift 对齐的子序列上计算
    student_topk = torch.topk(s, k=k, dim=-1).indices  # B, S-1, k

    # student_topk.unsqueeze(-1): B,S-1,k,1 ; t_ids.unsqueeze(-2): B,S-1,1,k_t
    eq = student_topk.unsqueeze(-1) == t_ids.unsqueeze(-2)
    in_teacher = eq.any(dim=-1)  # B,S-1,k  (每个 student topk 元素是否在 teacher topk 中)
    count_in_each_pos = in_teacher.sum(dim=-1)  # B,S-1

    # top1
    student_top1 = student_topk[..., 0]
    top1_in_teacher = (student_top1.unsqueeze(-1) == t_ids).any(dim=-1)

    # 只统计有效位置（shift 对齐后的长度）
    valid_positions = int(valid_mask.sum().item())
    if valid_positions == 0:
        return 0, 0, 0

    sum_count = int(count_in_each_pos[valid_mask].sum().item())
    top1_in_count = int(top1_in_teacher[valid_mask].sum().item())

    return sum_count, top1_in_count, valid_positions


def evaluate_model(
    model,
    dataloader,
    device: str = "cpu",
    max_batches: int = 50,
    topk: int = 32,
) -> Dict[str, Optional[float]]:
    """评估模型在 dataloader 上的多项指标。

    返回字典包含：avg_ce, ppl, top1_acc, top1_in_teacher_frac, avg_topk_intersection_frac, topk_kl（若 teacher logits 可用）。
    """
    model.eval()

    total_ce = 0.0
    total_tokens = 0
    total_top1_correct = 0
    total_valid = 0

    total_inter_count = 0
    total_top1_in_teacher = 0
    total_kl = 0.0
    total_kl_valid = 0

    batches = 0

    use_cuda = isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available()
    total_time = 0.0
    if use_cuda:
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    for batch in dataloader:
        if batches >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        teacher_topk_ids = batch.get("teacher_topk_ids", None)
        teacher_topk_logits = batch.get("teacher_topk_logits", None)
        if teacher_topk_ids is not None:
            teacher_topk_ids = teacher_topk_ids.to(device)
        if teacher_topk_logits is not None:
            teacher_topk_logits = teacher_topk_logits.to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits.float()
        t1 = time.perf_counter()
        total_time += (t1 - t0)

        ce_sum, n_tokens = seq_ce_token_sum(logits, labels)
        total_ce += ce_sum
        total_tokens += n_tokens

        correct, valid = top1_correct_count(logits, labels)
        total_top1_correct += correct
        total_valid += valid

        if teacher_topk_ids is not None and teacher_topk_logits is not None:
            inter_count, top1_in_count, vpos = topk_overlap_counts(
                logits, teacher_topk_ids, labels, k=topk
            )
            total_inter_count += inter_count
            total_top1_in_teacher += top1_in_count

            kl_sum, kl_valid = topk_kl_sum(
                logits, teacher_topk_ids, teacher_topk_logits, labels
            )
            total_kl += kl_sum
            total_kl_valid += kl_valid

        batches += 1

    if total_tokens == 0 or total_valid == 0:
        return {}

    avg_ce = total_ce / total_tokens
    ppl = math.exp(min(avg_ce, 20))
    top1_acc = total_top1_correct / total_valid

    res = {
        "avg_ce": float(avg_ce),
        "ppl": float(ppl),
        "top1_acc": float(top1_acc),
    }

    if total_valid > 0:
        res["top1_in_teacher_frac"] = float(total_top1_in_teacher / total_valid)
        # 每个位置 student top-k 与 teacher top-k 的平均交集大小（归一化为 fraction）
        res["avg_topk_intersection_frac"] = float(total_inter_count / (total_valid * topk))

    if total_kl_valid > 0:
        res["topk_kl"] = float(total_kl / total_kl_valid)

    if total_time > 0:
        res["tokens_per_sec"] = float(total_tokens / total_time)

    if use_cuda:
        try:
            peak_alloc = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            res["gpu_peak_mem_alloc_mb"] = float(peak_alloc) / (1024 ** 2)
            res["gpu_peak_mem_reserved_mb"] = float(peak_reserved) / (1024 ** 2)
        except Exception:
            pass

    return res
