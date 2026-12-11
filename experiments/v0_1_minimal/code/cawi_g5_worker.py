#!/usr/bin/env python3
"""
CAWI v0.1-Minimal Two-Process OS Worker for Gate G5 (CC3.1):
- Runs as a separate OS process (ZERO Python GIL contention) pinned to CPUs 4-7, nice 15,
  OMP_NUM_THREADS=4, MKL_NUM_THREADS=4 (while Foreground Serving Plane runs on CPUs 0-3, nice 10,
  OMP_NUM_THREADS=4, MKL_NUM_THREADS=4; total <= 8 threads strictly inside CPUs 0-7).
- Executes real LoRA backward + Post-AdamW + bit-level BF16 SR export steps continuously while
  stop_flag does not exist, publishing BF16 RCU slots atomically via os.replace() into rcu_dir.
- Logs exact time.time_ns() timestamps for every gradient step and every RCU publication so
  G5 verifies >= 4 LoRA steps and >= 1 RCU commit strictly inside [t_G5_start, t_G5_end].
"""
import argparse
import json
import os
import pathlib
import time
from typing import Dict

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cawi_core import PostAdamWMaskedOptimizer, attach_cawi_lora, sr_fp32_to_bf16
from cawi_data_verifiers import format_gsm8k_prompt, make_sft_batch

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rcu-dir", required=True)
    ap.add_argument("--ready-file", required=True)
    ap.add_argument("--stop-file", required=True)
    ap.add_argument("--log-out", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--commit-every", type=int, default=4)
    args = ap.parse_args()

    rcu_dir = pathlib.Path(args.rcu_dir)
    rcu_dir.mkdir(parents=True, exist_ok=True)
    stop_path = pathlib.Path(args.stop_file)
    ready_path = pathlib.Path(args.ready_file)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32)
    _, wrappers = attach_cawi_lora(model, k_blocks=2, r=8, alpha=16.0, seed=args.seed)
    opt = PostAdamWMaskedOptimizer(wrappers, lr=1.5e-4, weight_decay=0.01, eps_step=5e-3)
    gen = torch.Generator().manual_seed(args.seed + 10000)

    # Prepare realistic training micro-batches (B=2, L~200 tokens)
    sample_pairs = [
        (
            format_gsm8k_prompt(tok, "A factory produces 18 boxes per hour for 7 hours and ships 45 boxes. How many boxes remain?"),
            "Total produced = 18 * 7 = 126. Remaining = 126 - 45 = 81.\n#### 81",
        ),
        (
            format_gsm8k_prompt(tok, "A cyclist rides 24 km in the morning and 31 km in the afternoon for 3 days. Total distance?"),
            "Daily distance = 24 + 31 = 55 km. Over 3 days: 55 * 3 = 165 km.\n#### 165",
        ),
    ]
    batch = make_sft_batch(tok, sample_pairs, max_seq_len=256)

    # Publish initial slot 0 (rev 0)
    def publish_slot(rev: int) -> Dict[str, int]:
        t0 = time.time_ns()
        slot_id = rev % 3
        payload = {}
        for name, w in wrappers.items():
            a_bf16 = sr_fp32_to_bf16(w.lora_A, gen=gen)
            b_bf16 = sr_fp32_to_bf16(w.lora_B, gen=gen)
            w.load_served_slot(a_bf16, b_bf16)
            payload[f"{name}.A"] = a_bf16
            payload[f"{name}.B"] = b_bf16
        tmp_slot = rcu_dir / f"slot_{slot_id}.pt.tmp.{os.getpid()}"
        dst_slot = rcu_dir / f"slot_{slot_id}.pt"
        torch.save(payload, tmp_slot)
        os.replace(tmp_slot, dst_slot)
        ptr_tmp = rcu_dir / f"active_rev.json.tmp.{os.getpid()}"
        ptr_dst = rcu_dir / "active_rev.json"
        ptr_tmp.write_text(json.dumps({"rev": rev, "slot_id": slot_id, "slot_file": str(dst_slot)}))
        os.replace(ptr_tmp, ptr_dst)
        t1 = time.time_ns()
        return {"rev": rev, "slot_id": slot_id, "t_start_ns": t0, "t_end_ns": t1}

    publish_slot(0)
    ready_path.write_text(str(os.getpid()))

    step_logs = []
    commit_logs = []
    step_idx = 0
    rev = 0
    model.train()
    while not stop_path.exists():
        ts0 = time.time_ns()
        opt.zero_grad()
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        out.loss.backward()
        opt.step(channel_masks=None, rtn_direct_no_master=False)
        ts1 = time.time_ns()
        step_idx += 1
        step_logs.append({"step": step_idx, "t_start_ns": ts0, "t_end_ns": ts1, "loss": round(float(out.loss.item()), 4)})

        if step_idx % args.commit_every == 0:
            rev += 1
            commit_logs.append(publish_slot(rev))

    summary = {
        "worker_pid": os.getpid(),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "steps_completed": len(step_logs),
        "commits_completed": len(commit_logs),
        "step_logs": step_logs,
        "commit_logs": commit_logs,
    }
    pathlib.Path(args.log_out).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
