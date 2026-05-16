#!/usr/bin/env python3
"""Standalone evaluation script to compare student (and optional teacher) on offline distill data.

Usage examples:
  python3 code/run_eval.py --student-dir /root/autodl-tmp/model/LlamaMoE-draft-init-8
  python3 code/run_eval.py --student-dir ... --teacher-dir /root/autodl-tmp/model/LlamaMoE --max-batches 100
"""
import argparse
import importlib.util
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
import csv
import time


def load_module_from_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--teacher-dir", default=None)
    parser.add_argument("--data-dir", default="/root/autodl-tmp/data/offline_distill/val")
    parser.add_argument("--max-batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--dtype",
        choices=["float16", "float32", "fp16", "fp32"],
        default=None,
        help="Override model dtype: 'float32' or 'float16'. If omitted, float16 is used on CUDA.",
    )
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--device", default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()

    base = Path(__file__).parent
    train8 = load_module_from_path("train_8", str(base / "train_8.py"))
    eval_metrics = load_module_from_path("eval_metrics", str(base / "eval_metrics.py"))

    # dataset + collator
    Dataset = train8.OfflineDraftDataset
    Collator = train8.OfflineCollator
    dataset = Dataset(args.data_dir)
    collator = Collator()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    device = args.device
    # allow overriding dtype via CLI
    if args.dtype:
        if args.dtype in ("float16", "fp16"):
            dtype = torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = torch.float16 if ("cuda" in device and torch.cuda.is_available()) else torch.float32
    print(f"Using device={device}, dtype={dtype}")

    print("Loading student model from:", args.student_dir)
    try:
        student = AutoModelForCausalLM.from_pretrained(
            args.student_dir,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
            device_map=None,
        )
    except Exception as e:
        print("Warning: from_pretrained failed with low_cpu_mem_usage=False, retrying without these flags:", e)
        student = AutoModelForCausalLM.from_pretrained(args.student_dir, torch_dtype=dtype, trust_remote_code=True)
    student.eval()
    student.to(device)
    # Reinit RoPE caches
    for layer in student.model.layers:
        layer.self_attn.rotary_emb._set_cos_sin_cache(
            seq_len=layer.self_attn.rotary_emb.max_position_embeddings,
            device=layer.self_attn.rotary_emb.inv_freq.device, dtype=torch.float32)

    print("Evaluating student...")
    student_metrics = eval_metrics.evaluate_model(student, loader, device=device, max_batches=args.max_batches, topk=args.topk)
    print("Student metrics:")
    print(student_metrics)

    # append student metrics to CSV in student dir
    try:
        csv_path = os.path.join(args.student_dir, "eval_metrics.csv")
        write_header = not os.path.exists(csv_path)
        keys = sorted(student_metrics.keys())
        with open(csv_path, "a", newline="") as csvf:
            writer = csv.writer(csvf)
            if write_header:
                header = ["model", "device", "dtype", "max_batches", "batch_size", "timestamp"] + keys
                writer.writerow(header)
            row = [os.path.basename(args.student_dir), device, str(dtype), args.max_batches, args.batch_size, int(time.time())] + [student_metrics.get(k, "") for k in keys]
            writer.writerow(row)
        print(f"Appended student metrics to: {csv_path}")
    except Exception as e:
        print("Warning: failed to write student eval CSV:", e)

    if args.teacher_dir:
        print("Loading teacher model from:", args.teacher_dir)
        try:
            teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_dir,
                torch_dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=False,
                device_map=None,
            )
        except Exception as e:
            print("Warning: from_pretrained failed with low_cpu_mem_usage=False, retrying without these flags:", e)
            teacher = AutoModelForCausalLM.from_pretrained(args.teacher_dir, torch_dtype=dtype, trust_remote_code=True)
        teacher.eval()
        teacher.to(device)
        for layer in teacher.model.layers:
            layer.self_attn.rotary_emb._set_cos_sin_cache(
                seq_len=layer.self_attn.rotary_emb.max_position_embeddings,
                device=layer.self_attn.rotary_emb.inv_freq.device, dtype=torch.float32)
        print("Evaluating teacher...")
        teacher_metrics = eval_metrics.evaluate_model(teacher, loader, device=device, max_batches=args.max_batches, topk=args.topk)
        print("Teacher metrics:")
        print(teacher_metrics)
        # append teacher metrics to same CSV (union keys)
        try:
            csv_path = os.path.join(args.student_dir, "eval_metrics.csv")
            write_header = not os.path.exists(csv_path)
            all_keys = sorted(set(list(student_metrics.keys()) + list(teacher_metrics.keys())))
            with open(csv_path, "a", newline="") as csvf:
                writer = csv.writer(csvf)
                if write_header:
                    header = ["model", "device", "dtype", "max_batches", "batch_size", "timestamp"] + all_keys
                    writer.writerow(header)
                row_t = [os.path.basename(args.teacher_dir), device, str(dtype), args.max_batches, args.batch_size, int(time.time())] + [teacher_metrics.get(k, "") for k in all_keys]
                writer.writerow(row_t)
            print(f"Appended teacher metrics to: {csv_path}")
        except Exception as e:
            print("Warning: failed to write teacher eval CSV:", e)


if __name__ == "__main__":
    main()
