#!/usr/bin/env python3
"""
CAWI v0.1-Minimal Foreground Serving Plane Process for Gate G5 (CC3.1):
- Runs pinned via `taskset -c 0-3 nice -n 10` with OMP_NUM_THREADS=4, MKL_NUM_THREADS=4
  IDENTICALLY for B0, B3a, and B2.
- In mode='B3a', spawns cawi_g5_worker.py on `taskset -c 4-7 nice -n 15` (OMP_NUM_THREADS=4)
  so total threads <= 8 strictly inside CPUs 0-7 with ZERO Python GIL contention.
- Executes 32 foreground sessions (B=1, 64 generated tokens, 0.5 s inter-arrival spacing),
  measuring exact per-token TPOT (ms) with time.perf_counter(), logging /proc/loadavg and
  foreign >50% CPU processes, and verifying >= 4 LoRA steps & >= 1 RCU commit overlapping
  [t_G5_start, t_G5_end].
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cawi_core import PostAdamWMaskedOptimizer, attach_cawi_lora, sr_fp32_to_bf16
from cawi_data_verifiers import format_gsm8k_prompt, make_sft_batch, sample_system_load

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def build_g5_prompts(tok) -> list:
    base_qs = [
        "A store sells 14 notebooks per pack. If Ana buys 6 packs and gives away 19 notebooks, how many remain?",
        "A train travels 72 km per hour for 3 hours and then 64 km per hour for 2 hours. What is the total distance?",
        "A baker makes 48 muffins in the morning and 36 in the afternoon. If 57 are sold, how many are left?",
        "A classroom has 7 rows with 6 desks per row. If 5 desks are broken, how many usable desks are there?",
        "A farmer harvests 120 apples and packs them into bags of 8. If 4 bags are sold, how many bags remain?",
        "A runner completes 9 laps of 400 meters on Monday and 6 laps on Tuesday. How many meters in total?",
        "A library orders 15 boxes of 12 books each and donates 28 books. How many new books stay?",
        "A chef needs 3 eggs per cake. With 50 eggs, how many full cakes can be baked and how many eggs left?",
    ]
    return [format_gsm8k_prompt(tok, base_qs[i % len(base_qs)]) for i in range(32)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["B0", "B3a", "B2"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n-sessions", type=int, default=32)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--spacing-s", type=float, default=0.5)
    args = ap.parse_args()

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rcu_dir = work_dir / f"rcu_{args.mode}"
    rcu_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32)
    model.eval()
    wrappers = None
    b2_opt = None
    b2_batch = None
    b2_gen = None

    if args.mode in ("B3a", "B2"):
        _, wrappers = attach_cawi_lora(model, k_blocks=2, r=8, alpha=16.0, seed=args.seed)
        model.eval()
    if args.mode == "B2":
        b2_opt = PostAdamWMaskedOptimizer(wrappers, lr=1.5e-4, weight_decay=0.01, eps_step=5e-3)
        b2_gen = torch.Generator().manual_seed(args.seed + 10000)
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
        b2_batch = make_sft_batch(tok, sample_pairs, max_seq_len=256)

    prompts = build_g5_prompts(tok)[: args.n_sessions]
    prompt_ids_list = [tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"] for p in prompts]

    # Warmup 1 short forward
    with torch.no_grad():
        _ = model(input_ids=prompt_ids_list[0][:, :32], use_cache=True)

    worker_proc = None
    worker_log_path = work_dir / "g5_worker_log.json"
    stop_file = work_dir / "g5_stop.flag"
    ready_file = work_dir / "g5_ready.flag"
    for p in (worker_log_path, stop_file, ready_file):
        if p.exists():
            p.unlink()

    own_pids = {os.getpid()}
    if args.mode == "B3a":
        worker_script = str(pathlib.Path(__file__).resolve().parent / "cawi_g5_worker.py")
        cmd = [
            "taskset", "-c", "4-7",
            "nice", "-n", "15",
            sys.executable, worker_script,
            "--rcu-dir", str(rcu_dir),
            "--ready-file", str(ready_file),
            "--stop-file", str(stop_file),
            "--log-out", str(worker_log_path),
            "--model-id", args.model_id,
            "--seed", str(args.seed),
            "--commit-every", "4",
        ]
        worker_proc = subprocess.Popen(cmd)
        own_pids.add(worker_proc.pid)
        # Wait up to 90s for worker ready
        t_wait = time.perf_counter()
        while not ready_file.exists():
            if worker_proc.poll() is not None:
                raise RuntimeError(f"G5 background worker exited prematurely with rc={worker_proc.returncode}")
            if time.perf_counter() - t_wait > 90.0:
                worker_proc.terminate()
                raise RuntimeError("Timed out waiting for G5 background worker readiness")
            time.sleep(0.2)
        try:
            own_pids.add(int(ready_file.read_text().strip()))
        except Exception:
            pass

    load_start = sample_system_load(own_pids)
    t_window_start_ns = time.time_ns()

    all_tpot_ms = []
    session_logs = []
    loaded_rev = -1
    b2_sync_pauses_ms = []

    try:
        for s_idx, inp_ids in enumerate(prompt_ids_list):
            # In B3a: session-pinned RCU binding at session start (zero mid-session swap!)
            pinned_rev = 0
            rcu_load_ms = 0.0
            if args.mode == "B3a":
                ptr_file = rcu_dir / "active_rev.json"
                if ptr_file.exists():
                    t_rcu0 = time.perf_counter()
                    ptr = json.loads(ptr_file.read_text())
                    pinned_rev = int(ptr["rev"])
                    if pinned_rev != loaded_rev:
                        slot_payload = torch.load(ptr["slot_file"], map_location="cpu", weights_only=True)
                        for name, w in wrappers.items():
                            w.load_served_slot(slot_payload[f"{name}.A"], slot_payload[f"{name}.B"])
                        loaded_rev = pinned_rev
                    rcu_load_ms = (time.perf_counter() - t_rcu0) * 1000.0

            # In B2: synchronous pause-the-world update every 8 sessions (blocks foreground!)
            sync_pause_ms = 0.0
            if args.mode == "B2" and s_idx > 0 and s_idx % 8 == 0:
                tp_s0 = time.perf_counter()
                model.train()
                for _ in range(4):
                    b2_opt.zero_grad()
                    out_tr = model(
                        input_ids=b2_batch["input_ids"],
                        attention_mask=b2_batch["attention_mask"],
                        labels=b2_batch["labels"],
                        use_cache=False,
                    )
                    out_tr.loss.backward()
                    b2_opt.step(channel_masks=None, rtn_direct_no_master=False)
                for w in wrappers.values():
                    w.sync_served_from_master(mode="sr", gen=b2_gen)
                model.eval()
                sync_pause_ms = (time.perf_counter() - tp_s0) * 1000.0
                b2_sync_pauses_ms.append(sync_pause_ms)

            # Foreground decode of gen_tokens (B=1, exact per-token TPOT)
            sess_tpot = []
            with torch.no_grad():
                tp0 = time.perf_counter()
                out = model(input_ids=inp_ids, use_cache=True)
                prefill_ms = (time.perf_counter() - tp0) * 1000.0
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                for tok_i in range(args.gen_tokens):
                    td0 = time.perf_counter()
                    out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                    dt_ms = (time.perf_counter() - td0) * 1000.0
                    # In B2, a synchronous pause blocks the first token of the waiting session
                    if tok_i == 0 and sync_pause_ms > 0.0:
                        dt_ms += sync_pause_ms
                    sess_tpot.append(dt_ms)
                    all_tpot_ms.append(dt_ms)
                    past = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)

            session_logs.append({
                "session": s_idx,
                "pinned_rev": pinned_rev,
                "rcu_load_ms": round(rcu_load_ms, 3),
                "prefill_ms": round(prefill_ms, 2),
                "tpot_p50_ms": round(float(np.percentile(sess_tpot, 50)), 2),
                "tpot_p99_ms": round(float(np.percentile(sess_tpot, 99)), 2),
                "sync_pause_ms": round(sync_pause_ms, 2),
            })
            if s_idx + 1 < len(prompt_ids_list) and args.spacing_s > 0:
                time.sleep(args.spacing_s)
    finally:
        t_window_end_ns = time.time_ns()
        load_end = sample_system_load(own_pids)
        if worker_proc is not None:
            stop_file.write_text("stop")
            try:
                worker_proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                worker_proc.terminate()
                worker_proc.wait(timeout=10)

    worker_summary = None
    overlap_steps = 0
    overlap_commits = 0
    if args.mode == "B3a" and worker_log_path.exists():
        worker_summary = json.loads(worker_log_path.read_text())
        for st in worker_summary.get("step_logs", []):
            if st["t_start_ns"] >= t_window_start_ns and st["t_end_ns"] <= t_window_end_ns:
                overlap_steps += 1
        for cm in worker_summary.get("commit_logs", []):
            if cm["t_start_ns"] >= t_window_start_ns and cm["t_end_ns"] <= t_window_end_ns:
                overlap_commits += 1

    arr = np.asarray(all_tpot_ms, dtype=np.float64)
    res = {
        "mode": args.mode,
        "n_sessions": args.n_sessions,
        "gen_tokens_per_session": args.gen_tokens,
        "total_tokens_timed": int(arr.size),
        "spacing_s": args.spacing_s,
        "t_window_start_ns": t_window_start_ns,
        "t_window_end_ns": t_window_end_ns,
        "window_duration_s": round((t_window_end_ns - t_window_start_ns) / 1e9, 3),
        "tpot_mean_ms": round(float(arr.mean()), 3),
        "tpot_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "tpot_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "tpot_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "decode_tok_s": round(1000.0 / float(arr.mean()), 3),
        "overlap_steps_strictly_inside_window": overlap_steps,
        "overlap_commits_strictly_inside_window": overlap_commits,
        "b2_sync_pauses_ms": [round(x, 2) for x in b2_sync_pauses_ms],
        "revisions_observed_in_fg": sorted(list({s["pinned_rev"] for s in session_logs})),
        "load_start": load_start,
        "load_end": load_end,
        "external_load_contaminated": bool(load_start["external_load_contaminated"] or load_end["external_load_contaminated"]),
        "worker_summary": worker_summary,
        "session_logs": session_logs,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[G5 {args.mode}] p50={res['tpot_p50_ms']}ms p99={res['tpot_p99_ms']}ms overlap_steps={overlap_steps} overlap_commits={overlap_commits} ext_contam={res['external_load_contaminated']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
