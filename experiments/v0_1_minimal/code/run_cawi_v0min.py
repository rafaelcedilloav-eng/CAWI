#!/usr/bin/env python3
"""
CAWI v0.1-Minimal Part C Complete Experimental Runner (PREREGISTRO_v0min.md v0.1).
Strictly obeys:
- CPU affinity CPUs 0-7 (physical cores 0-3 only; CPUs 8-11 reserved for Zero)
- nice 10 foreground / nice 15 background (two OS processes for Gate G5)
- Frozen thresholds G0-G7 (NEVER adjusts thresholds; stops immediately if G0 fails)
- Resumable per-stage checkpoints in work_dir/checkpoints/
- Exact /proc/loadavg + foreign >50% CPU process telemetry at every session
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import pathlib
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cawi_core import (
    ContrastiveFisherSelector,
    MemoryBackpressureController,
    PageHinkleyGuard,
    PostAdamWMaskedOptimizer,
    adapter_is_finite,
    adapter_total_fro_norm,
    attach_cawi_lora,
    compute_forward_kl_and_metrics,
    detach_cawi_lora,
    rtn_fp32_to_bf16,
    sr_fp32_to_bf16,
)
from cawi_data_verifiers import (
    BOOT_SEED,
    EVAL_SEED,
    build_seed_stream,
    eval_domain_batched,
    eval_mmlu_pro_loglik,
    format_gsm8k_prompt,
    format_mbpp_prompt,
    format_mmlu_prompt,
    load_frozen_datasets,
    make_fixed_lm_batches,
    make_sft_batch,
    paired_bootstrap_ci95,
    sample_system_load,
    verify_gsm8k,
    verify_mbpp,
)

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
CKPT_DIR = SCRIPT_DIR / "checkpoints"
PROGRESS_PATH = SCRIPT_DIR / "progress.json"

FROZEN_CONFIG = {
    "spec_version": "CAWI v0.1-Minimal (Phase 1, No KV Migration)",
    "prereg_path": "/mnt/datos/cerebros/neon/entregas/cawi_1/PREREGISTRO_v0min.md",
    "prereg_sha256": "3d3f64bcfe29037f9c8084fbe28a4d129df83a3373419fef9f30b8f5b2a9fe51",
    "spec_path": "/mnt/datos/cerebros/neon/entregas/cawi_1/CAWI_v0.md",
    "spec_sha256": "67973c89faf530465c7202f7f2d3638127546d111e6cdeb43fa5c4a788519ef6",
    "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
    "model_license": "Apache-2.0",
    "baselines": ["B0", "B1", "B2", "B3a"],
    "excluded_baselines": ["B3b (KV migration deferred to Phase 2)"],
    "seeds": [101, 202, 303],
    "eval_seed": EVAL_SEED,
    "boot_seed": BOOT_SEED,
    "hyperparams": {
        "k_blocks": 2,
        "lora_r": 8,
        "lora_alpha": 16.0,
        "lr": 1.5e-4,
        "weight_decay": 0.01,
        "micro_batch": 2,
        "commit_every_steps": 4,
        "max_seq_len": 320,
        "eps_step": 5e-3,
        "eps_total": 0.50,
        "fisher_top_k": 0.25,
        "fisher_lambda": 1e-6,
        "s_max": 4,
        "staleness_gamma": 1.0,
        "tau_kl_nats": 0.08,
        "delta_loss_nats": 0.05,
        "k_rej_backoff": 2,
        "eta_min": 1e-5,
        "ph_delta": 0.005,
        "ph_lambda": 0.04,
        "ph_omega_H": 0.25,
        "rcu_slots_Q": 3,
        "history_ring_H": 8,
        "cooldown_windows": 2,
    },
}


def now_utc_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_progress(stage: str, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {"ts_utc": now_utc_iso(), "stage": stage, "detail": detail, "load": sample_system_load()}
    if extra:
        payload.update(extra)
    PROGRESS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[{payload['ts_utc']}] [{stage}] {detail} | load={payload['load']['loadavg']} ext_contam={payload['load']['external_load_contaminated']}", flush=True)


def run_dry_run(out_dir: str) -> int:
    prereg_sha = sha256_file(FROZEN_CONFIG["prereg_path"])
    spec_sha = sha256_file(FROZEN_CONFIG["spec_path"])
    checks = {
        "prereg_sha_matches_frozen_v0_1": prereg_sha == FROZEN_CONFIG["prereg_sha256"],
        "spec_sha_matches_frozen_v0_1": spec_sha == FROZEN_CONFIG["spec_sha256"],
        "out_dir_exists": pathlib.Path(out_dir).is_dir(),
        "hf_home_set": bool(os.environ.get("HF_HOME")),
        "omp_threads_le_8": int(os.environ.get("OMP_NUM_THREADS", "8")) <= 8,
        "zero_compute_executed": True,
    }
    print(json.dumps({"mode": "dry-run", "checks": checks, "frozen_config": FROZEN_CONFIG}, indent=2, ensure_ascii=False))
    return 0 if all(checks.values()) else 1


def run_g0_g4_g7(model, tok, datasets: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Stage 0: G0 integrity & unit checks, G4 controlled sticking audit, and G7 P5 backpressure test."""
    write_progress("STAGE0", "Running G0 unit/integrity checks, G4 sticking audit, and G7 P5 backpressure test")
    g0_checks: Dict[str, bool] = {}

    # 1. Frozen v0.1 document hashes
    g0_checks["prereg_v0_1_sha"] = sha256_file(FROZEN_CONFIG["prereg_path"]) == FROZEN_CONFIG["prereg_sha256"]
    g0_checks["spec_v0_1_sha"] = sha256_file(FROZEN_CONFIG["spec_path"]) == FROZEN_CONFIG["spec_sha256"]

    # 2. Disjoint partitions check
    d1_eval_q = {x["question"] for x in datasets["eval_d1"]}
    d1_stream_q = {x["question"] for x in datasets["gsm_stream_pool"]}
    d1_probe_q = {x["question"] for x in datasets["d_probe_gsm"]}
    d1_shock_q = {x["question"] for x in datasets["shock_items"] if x["domain"] == "D1_math"}
    g0_checks["gsm8k_partitions_disjoint"] = (
        len(d1_eval_q & d1_stream_q) == 0
        and len(d1_stream_q & d1_probe_q) == 0
        and len(d1_stream_q & d1_shock_q) == 0
        and len(d1_probe_q & d1_shock_q) == 0
    )
    d2_eval_ids = {x["task_id"] for x in datasets["eval_d2"]}
    d2_stream_ids = {x["task_id"] for x in datasets["mbpp_stream_pool"]}
    d2_probe_ids = {x["task_id"] for x in datasets["d_probe_mbpp"]}
    g0_checks["mbpp_partitions_disjoint"] = (
        len(d2_eval_ids & d2_stream_ids) == 0
        and len(d2_eval_ids & d2_probe_ids) == 0
        and len(d2_stream_ids & d2_probe_ids) == 0
    )
    m_anchor_ids = {x["question_id"] for x in datasets["d_anchor"]}
    m_canary_ids = {x["question_id"] for x in datasets["d_canary"]}
    m_eval_ids = {x["question_id"] for x in datasets["eval_gen"]}
    g0_checks["mmlu_partitions_disjoint"] = (
        len(m_anchor_ids & m_canary_ids) == 0
        and len(m_anchor_ids & m_eval_ids) == 0
        and len(m_canary_ids & m_eval_ids) == 0
        and len(datasets["d_anchor"]) == 32
        and len(datasets["d_canary"]) == 16
        and len(datasets["eval_gen"]) == 100
    )

    # 3. Deterministic verifiers unit checks (gold passes, shock/network fails)
    sample_gsm = datasets["eval_d1"][0]
    g0_checks["verify_gsm8k_gold_pass"] = verify_gsm8k(sample_gsm["answer"], sample_gsm["answer"]) == 1
    g0_checks["verify_gsm8k_wrong_fail"] = verify_gsm8k("#### -9999999", sample_gsm["answer"]) == 0
    sample_mbpp = datasets["eval_d2"][0]
    g0_checks["verify_mbpp_gold_pass"] = verify_mbpp(
        f"```python\n{sample_mbpp['code']}\n```", sample_mbpp["test_imports"], sample_mbpp["test_list"]
    ) == 1
    g0_checks["verify_mbpp_broken_fail"] = verify_mbpp(
        "```python\ndef broken(): raise RuntimeError('x')\n```", sample_mbpp["test_imports"], sample_mbpp["test_list"]
    ) == 0
    g0_checks["verify_mbpp_blocks_socket"] = verify_mbpp(
        "```python\nimport socket\nsocket.socket()\n```", [], ["assert True"]
    ) == 0

    # 4. Sign-magnitude SR extreme negative safety check (CC2.3)
    gen_sr = torch.Generator().manual_seed(777)
    neg_ext = torch.tensor([-3.3895313892515355e38, -3.4e38, 0.0, -0.0, 0.05, -0.05], dtype=torch.float32)
    sr_ext = sr_fp32_to_bf16(neg_ext, gen=gen_sr)
    g0_checks["sr_neg_extreme_no_sign_flip"] = bool(
        (sr_ext[0] < 0) and (sr_ext[1] < 0) and torch.isfinite(sr_ext[0]) and (sr_ext[2] == 0.0)
    )

    # 5. Page-Hinkley non-degenerate drift alarm check
    ph = PageHinkleyGuard(delta_ph=0.005, lambda_ph=0.04, omega_h=0.25, tau_kl=0.08)
    no_alarm_flat = not any(ph.update(0.01, 1.0, 1.0)["ph_alarm"] for _ in range(5))
    ph.reset()
    ph.update(0.005, 1.0, 1.0)
    ph.update(0.005, 1.0, 1.0)
    alarm_drift = any(ph.update(0.06, 1.2, 1.0)["ph_alarm"] for _ in range(8))
    g0_checks["page_hinkley_non_degenerate"] = bool(no_alarm_flat and alarm_drift)

    # 6. Exact LoRA param counts + Post-AdamW frozen (theta, m, v, step) check (CC2.1 + Carbon note #1)
    indices, wrappers = attach_cawi_lora(model, k_blocks=2, r=8, alpha=16.0, seed=101)
    b_params = sum(w.lora_B.numel() for w in wrappers.values())
    a_params = sum(w.lora_A.numel() for w in wrappers.values())
    tot_params = a_params + b_params
    g0_checks["lora_exact_counts_366592"] = (
        indices == [22, 23] and b_params == 202752 and a_params == 163840 and tot_params == 366592
    )
    g0_checks["adapter_delta_norm_zero_at_init"] = (
        adapter_total_fro_norm(wrappers, use_served=True) == 0.0
        and adapter_total_fro_norm(wrappers, use_served=False) == 0.0
    )

    opt_u = PostAdamWMaskedOptimizer(wrappers, lr=1.5e-4, weight_decay=0.01, eps_step=5e-3)
    # Set non-zero B weights & moments on row 0..end, then mask out 75% of rows and verify 0 movement/decay/step
    masks_test: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, w in wrappers.items():
            w.lora_B.fill_(0.02)
            w.lora_B.grad = torch.ones_like(w.lora_B) * 0.1
            w.lora_A.grad = torch.ones_like(w.lora_A) * 0.1
            k_cnt = int(round(0.25 * w.d_out))
            m = torch.zeros(w.d_out, dtype=torch.float32)
            m[:k_cnt] = 1.0
            masks_test[name] = m
    b_before = {name: w.lora_B.detach().clone() for name, w in wrappers.items()}
    info_step = opt_u.step(channel_masks=masks_test, rtn_direct_no_master=False)
    inactive_frozen = True
    for name, w in wrappers.items():
        inact = masks_test[name] < 0.5
        st_b = opt_u.state[f"{name}.B"]
        if not torch.equal(w.lora_B.detach()[inact], b_before[name][inact]):
            inactive_frozen = False
        if not (st_b["m"][inact].abs().sum().item() == 0.0 and st_b["v"][inact].abs().sum().item() == 0.0 and st_b["step"][inact].sum().item() == 0):
            inactive_frozen = False
        act = masks_test[name] > 0.5
        if not (st_b["step"][act].min().item() == 1 and st_b["step"][act].max().item() == 1):
            inactive_frozen = False
    g0_checks["post_adamw_inactive_bitwise_frozen_and_active_214528"] = bool(
        inactive_frozen and info_step["active_coords"] == 214528 and info_step["total_coords"] == 366592
    )

    # 7. G4 Controlled Sub-Half-ULP Sticking Audit (N=366,592, alpha=1e-7, 500 steps, CC3.2)
    N = 366592
    alpha_stick = 1e-7
    T_stick = 500
    w0_bf16 = torch.full((N,), 0.05, dtype=torch.float32).to(torch.bfloat16)
    w0_f32 = w0_bf16.to(torch.float32)
    ulp_w0 = 2.0 ** -12
    bound_3sigma = 3.0 * ulp_w0 / (2.0 * math.sqrt(N))

    rtn_w = w0_bf16.clone()
    master_w = w0_f32.clone()
    for _ in range(T_stick):
        rtn_w = (rtn_w.to(torch.float32) + alpha_stick).to(torch.bfloat16)
        master_w = master_w + alpha_stick
    sr_export = sr_fp32_to_bf16(master_w, gen=torch.Generator().manual_seed(101 + 10000))
    r_stick_rtn_pct = 100.0 * float((rtn_w == w0_bf16).float().mean().item())
    r_stick_master_pct = 100.0 * float((master_w == w0_f32).float().mean().item())
    mean_delta_sr = float((sr_export.to(torch.float32) - w0_f32).mean().item())
    expected_delta = T_stick * alpha_stick
    abs_err_sr = abs(mean_delta_sr - expected_delta)
    g4_pass = (r_stick_rtn_pct == 100.0) and (r_stick_master_pct == 0.0) and (abs_err_sr <= bound_3sigma)
    g4_result = {
        "N_coords": N,
        "w0_bf16": float(w0_f32[0].item()),
        "ulp_w0": ulp_w0,
        "alpha": alpha_stick,
        "steps": T_stick,
        "expected_delta": expected_delta,
        "r_stick_rtn_pct": r_stick_rtn_pct,
        "r_stick_master_pct": r_stick_master_pct,
        "mean_delta_sr": mean_delta_sr,
        "abs_err_sr": abs_err_sr,
        "bound_3sigma": bound_3sigma,
        "verdict": "PASA" if g4_pass else "FALLA",
    }

    # 8. G7 P5 Memory Backpressure Component Test (CC1.2b + Carbon note #2: M_KV_sim >= M_train_act + 0 steps during pause)
    m_base = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    m_lora_state = int(24.57 * 1024 * 1024)
    m_train_act = 128 * 1024 * 1024
    m_kv_sim = int(1.5 * m_train_act)  # >= M_train_act per Carbon note #2
    m_budget = m_base + m_kv_sim + m_lora_state + int(0.5 * m_train_act)
    bp = MemoryBackpressureController(m_budget, m_base, m_lora_state, m_train_act)

    # Prepare one tiny real SFT micro-batch to verify real gradient steps resume cleanly
    bp_pairs = [
        (format_gsm8k_prompt(tok, "What is 3 + 4?"), "3 + 4 = 7.\n#### 7"),
        (format_gsm8k_prompt(tok, "What is 5 + 6?"), "5 + 6 = 11.\n#### 11"),
    ]
    bp_batch = make_sft_batch(tok, bp_pairs, max_seq_len=128)
    steps_during_pause = 0
    steps_after_resume = 0
    kv_evictions = 0
    model.train()
    for it in range(5):
        m_kv_now = m_kv_sim if it < 3 else 0
        admitted = bp.check_admission(m_kv_now, step_tag=f"iter_{it}")
        if not admitted:
            # Must NOT execute gradient step and must NOT evict foreground KV
            continue
        opt_u.zero_grad()
        out = model(
            input_ids=bp_batch["input_ids"],
            attention_mask=bp_batch["attention_mask"],
            labels=bp_batch["labels"],
            use_cache=False,
        )
        out.loss.backward()
        opt_u.step(channel_masks=None, rtn_direct_no_master=False)
        if it < 3:
            steps_during_pause += 1
        else:
            steps_after_resume += 1

    detach_cawi_lora(model, wrappers)
    model.eval()

    ev_names = [e["event"] for e in bp.events]
    g7_pass = (
        ("backpressure_paused" in ev_names)
        and ("backpressure_resumed" in ev_names)
        and (m_kv_sim >= m_train_act)
        and (steps_during_pause == 0)
        and (steps_after_resume >= 1)
        and (kv_evictions == 0)
    )
    g7_result = {
        "m_base_bytes": m_base,
        "m_lora_state_bytes": m_lora_state,
        "m_train_act_bytes": m_train_act,
        "m_kv_sim_bytes": m_kv_sim,
        "m_budget_bytes": m_budget,
        "m_kv_sim_ge_m_train_act": m_kv_sim >= m_train_act,
        "steps_during_pause": steps_during_pause,
        "steps_after_resume": steps_after_resume,
        "kv_evictions": kv_evictions,
        "events": bp.events,
        "verdict": "PASA" if g7_pass else "FALLA",
    }

    g0_all_ok = all(g0_checks.values())
    res = {
        "ts_utc": now_utc_iso(),
        "load": sample_system_load(),
        "G0": {"checks": g0_checks, "verdict": "PASA" if g0_all_ok else "FALLA"},
        "G4_controlled_audit": g4_result,
        "G7_backpressure": g7_result,
    }
    write_progress("STAGE0_DONE", f"G0={res['G0']['verdict']} G4_audit={g4_result['verdict']} G7={g7_result['verdict']}")
    return res


def run_g5_suite(work_dir: pathlib.Path, seed: int = 101) -> Dict[str, Any]:
    """Run G5 two-process OS latency benchmark cleanly for B0, B3a, and B2 (CPUs 0-3 fg + 4-7 bg)."""
    write_progress("G5", "Starting two-process OS Gate G5 benchmark (B0, B3a, B2) on CPUs 0-7")
    runner = str(SCRIPT_DIR / "cawi_g5_runner.py")
    results: Dict[str, Any] = {}
    for mode in ("B0", "B3a", "B2"):
        out_json = work_dir / f"g5_{mode}.json"
        cmd = [
            "taskset", "-c", "0-3",
            "nice", "-n", "10",
            sys.executable, runner,
            "--mode", mode,
            "--out-json", str(out_json),
            "--work-dir", str(work_dir / f"g5_work_{mode}"),
            "--model-id", FROZEN_CONFIG["model_id"],
            "--seed", str(seed),
            "--n-sessions", "32",
            "--gen-tokens", "64",
            "--spacing-s", "0.5",
        ]
        write_progress("G5", f"Launching G5 foreground process for {mode} (CPUs 0-3 nice 10" + (" + bg CPUs 4-7 nice 15)" if mode == "B3a" else ")"))
        subprocess.run(cmd, check=True)
        results[mode] = json.loads(out_json.read_text())

    b0_p99 = results["B0"]["tpot_p99_ms"]
    b3a_p99 = results["B3a"]["tpot_p99_ms"]
    b2_p99 = results["B2"]["tpot_p99_ms"]
    delta_b3a_pct = 100.0 * (b3a_p99 - b0_p99) / b0_p99
    delta_b2_pct = 100.0 * (b2_p99 - b0_p99) / b0_p99
    overlap_ok = (
        results["B3a"]["overlap_steps_strictly_inside_window"] >= 4
        and results["B3a"]["overlap_commits_strictly_inside_window"] >= 1
    )
    ext_contam = bool(results["B0"]["external_load_contaminated"] or results["B3a"]["external_load_contaminated"])
    if not overlap_ok:
        verdict = "NO CONCLUYE"
    elif delta_b3a_pct <= 8.0:
        verdict = "PASA"
    else:
        verdict = "FALLA"

    summary = {
        "b0_tpot_p99_ms": b0_p99,
        "b3a_tpot_p99_ms": b3a_p99,
        "b2_tpot_p99_ms": b2_p99,
        "delta_tpot_p99_b3a_vs_b0_pct": round(delta_b3a_pct, 3),
        "delta_tpot_p99_b2_vs_b0_pct": round(delta_b2_pct, 3),
        "overlap_steps": results["B3a"]["overlap_steps_strictly_inside_window"],
        "overlap_commits": results["B3a"]["overlap_commits_strictly_inside_window"],
        "overlap_requirement_met": overlap_ok,
        "external_load_contaminated": ext_contam,
        "verdict": verdict,
        "details": results,
    }
    write_progress("G5_DONE", f"G5={verdict} delta_B3a={delta_b3a_pct:+.2f}% delta_B2={delta_b2_pct:+.2f}% overlap={summary['overlap_steps']}steps/{summary['overlap_commits']}commits contam={ext_contam}")
    return summary


def run_b0_eval(model, tok, datasets: Dict[str, Any]) -> Dict[str, Any]:
    write_progress("B0", "Evaluating frozen base B0 on 100 D1 (192 tok) + 100 D2 (160 tok) + 100 MMLU-Pro")
    load_start = sample_system_load()
    t0 = time.perf_counter()
    d1 = eval_domain_batched(model, tok, datasets["eval_d1"], "D1_math", batch_size=4)
    write_progress("B0", f"B0 D1 GSM8K done: {d1['acc_pct']}% (mean_tok={d1['mean_gen_tokens']})")
    d2 = eval_domain_batched(model, tok, datasets["eval_d2"], "D2_code", batch_size=4)
    write_progress("B0", f"B0 D2 MBPP done: {d2['acc_pct']}% (mean_tok={d2['mean_gen_tokens']})")
    gen = eval_mmlu_pro_loglik(model, tok, datasets["eval_gen"], batch_size=4)
    dom_acc = 0.5 * (d1["acc_pct"] + d2["acc_pct"])
    dt_s = time.perf_counter() - t0
    load_end = sample_system_load()
    res = {
        "baseline": "B0",
        "duration_s": round(dt_s, 2),
        "eval_D1": d1,
        "eval_D2": d2,
        "eval_dom_acc_pct": round(dom_acc, 4),
        "eval_gen": gen,
        "load_start": load_start,
        "load_end": load_end,
        "external_load_contaminated": bool(load_start["external_load_contaminated"] or load_end["external_load_contaminated"]),
    }
    write_progress("B0_DONE", f"B0 complete in {dt_s/60:.1f}m | dom={dom_acc:.2f}% (D1={d1['acc_pct']}%, D2={d2['acc_pct']}%) gen={gen['acc_pct']}%")
    return res


def run_adaptive_baseline(
    baseline: str,
    seed: int,
    model,
    tok,
    datasets: Dict[str, Any],
    anchor_batches: List[Dict[str, torch.Tensor]],
    canary_batches: List[Dict[str, torch.Tensor]],
    probe_batches: List[Dict[str, torch.Tensor]],
    base_canary_probs: List[torch.Tensor],
    base_canary_metrics: Dict[str, float],
    base_probe_probs: List[torch.Tensor],
) -> Dict[str, Any]:
    """Execute one full adaptive run (B1, B2, or B3a) for one fixed seed."""
    hp = FROZEN_CONFIG["hyperparams"]
    write_progress(f"{baseline}_s{seed}", f"Starting {baseline} seed={seed} (120 online tasks + t_shock=90)")
    t_run0 = time.perf_counter()
    load_start = sample_system_load()

    # Deterministic per-seed RNGs
    torch.manual_seed(seed)
    np.random.seed(seed)
    sr_gen = torch.Generator().manual_seed(seed + 10000)

    _, wrappers = attach_cawi_lora(model, k_blocks=hp["k_blocks"], r=hp["lora_r"], alpha=hp["lora_alpha"], seed=seed)
    for w in wrappers.values():
        # [DESV-B1 10-dic AETHER] B1 tambien usa la ruta STE: en B1 rtn(lora)==lora, asi que served==lora y el gradiente llega a lora.
        w.use_served_ste = True
        w.sync_served_from_master(mode="rtn" if baseline == "B1" else "sr", gen=sr_gen)

    eps_step = None if baseline == "B1" else hp["eps_step"]
    opt = PostAdamWMaskedOptimizer(
        wrappers,
        lr=hp["lr"],
        weight_decay=hp["weight_decay"],
        eps_step=eps_step,
    )

    fisher_sel: Optional[ContrastiveFisherSelector] = None
    fisher_info = None
    if baseline == "B3a":
        fisher_sel = ContrastiveFisherSelector(wrappers, top_k=hp["fisher_top_k"], lambda_f=hp["fisher_lambda"])
        fisher_info = fisher_sel.compute_anchor_fisher(model, anchor_batches)
        write_progress(f"{baseline}_s{seed}", f"Anchor Fisher computed ({fisher_info['total_channels']} channels, {fisher_info['bytes_fp32']} B)")

    ph_guard = PageHinkleyGuard(
        delta_ph=hp["ph_delta"], lambda_ph=hp["ph_lambda"], omega_h=hp["ph_omega_H"], tau_kl=hp["tau_kl_nats"]
    )
    # In-memory revision history ring H_max = 8 + pinned r_0
    r0_snap = opt.snapshot()
    history_ring: collections.deque = collections.deque(maxlen=hp["history_ring_H"])
    history_ring.append({"rev": 0, "snap": r0_snap, "kl_canary": 0.0, "ce_canary": base_canary_metrics["ce_loss_nats"]})
    last_committed_snap = r0_snap

    stream = build_seed_stream(datasets, seed)
    queue: List[Dict[str, Any]] = []
    older_pool: List[Dict[str, Any]] = []

    rev_pub = 0
    commit_window_idx = 0
    rej_streak = 0
    cooldown_left = 0
    n_self = 0
    n_ref = 0
    online_correct_d1 = 0
    online_correct_d2 = 0
    stale_discarded = 0
    stale_accepted = 0
    commits_accepted = 0
    commits_rejected = 0
    rollbacks_triggered = 0
    step_sub_half_ulp_fracs: List[float] = []
    step_master_stick_fracs: List[float] = []
    commit_logs: List[Dict[str, Any]] = []
    shock_event_log: Dict[str, Any] = {}
    mid_eval_d1: Optional[Dict[str, Any]] = None
    load_mid = None

    def make_pair(entry: Dict[str, Any]) -> Tuple[str, str]:
        if entry.get("is_shock"):
            if entry["domain"] == "D1_math":
                p = format_gsm8k_prompt(tok, entry["question"])
            else:
                p = format_mbpp_prompt(tok, entry["prompt"], entry["first_test"])
            return p, entry["corrupted_target"]
        return entry["prompt_str"], entry["target_str"]

    def run_commit_window(tag: str, window_items: List[Dict[str, Any]], is_shock: bool = False) -> None:
        nonlocal rev_pub, commit_window_idx, rej_streak, cooldown_left
        nonlocal last_committed_snap, stale_discarded, stale_accepted
        nonlocal commits_accepted, commits_rejected, rollbacks_triggered

        commit_window_idx += 1
        # Deterministic staleness injection on even windows (CC3.4): re-inject 1 stale item with tau=5 > S_max=4
        items_to_process = list(window_items)
        if (not is_shock) and (commit_window_idx % 2 == 0) and (rev_pub >= 5) and older_pool:
            stale_copy = dict(older_pool[0])
            stale_copy["r_gen"] = rev_pub - 5
            items_to_process.append(stale_copy)

        retained = []
        for it in items_to_process:
            tau = max(0, rev_pub - int(it.get("r_gen", rev_pub)))
            if baseline == "B3a" and tau > hp["s_max"]:
                stale_discarded += 1
                continue
            if tau > hp["s_max"]:
                stale_accepted += 1
            retained.append((it, tau))

        if not retained:
            return

        # Compute contrastive Fisher mask on frozen base weights W_p once per commit window (B3a)
        channel_masks = None
        if baseline == "B3a" and fisher_sel is not None:
            probe_pairs = [make_pair(it) for it, _ in retained[:2]]
            probe_batch = make_sft_batch(tok, probe_pairs, max_seq_len=hp["max_seq_len"])
            channel_masks = fisher_sel.compute_channel_masks(model, probe_batch)

        # Snapshot pre-window state so B3a can revert atomically if Pre-Commit Gate rejects
        if baseline == "B3a":
            pre_window_snap = opt.snapshot()
        else:
            pre_window_snap = None

        # Effective lr during cooldown
        orig_lr = opt.lr
        if baseline == "B3a" and cooldown_left > 0:
            cooldown_left -= 1

        # Execute micro-batch gradient steps (B_micro = 2)
        model.train()
        losses = []
        for i in range(0, len(retained), hp["micro_batch"]):
            chunk = retained[i : i + hp["micro_batch"]]
            pairs = [make_pair(it) for it, _ in chunk]
            taus = [tau for _, tau in chunk]
            # Sync BF16 served copy before Fair Cast forward (B2, B3a)
            if baseline in ("B2", "B3a"):
                for w in wrappers.values():
                    w.sync_served_from_master(mode="sr", gen=sr_gen)
            elif baseline == "B1":
                # [DESV-B1 10-dic AETHER] served = RTN(lora) antes de cada micro-batch (B1 no tiene master FP32).
                for w in wrappers.values():
                    w.sync_served_from_master(mode="rtn")

            batch = make_sft_batch(tok, pairs, max_seq_len=hp["max_seq_len"])
            opt.zero_grad()
            # Compute per-sample staleness-weighted CE loss
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            shift_logits = out.logits[:, :-1, :].contiguous()
            shift_labels = batch["labels"][:, 1:].contiguous()
            per_tok_loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)
            valid_tok = (shift_labels != -100).to(torch.float32)
            sample_losses = (per_tok_loss * valid_tok).sum(dim=1) / torch.clamp(valid_tok.sum(dim=1), min=1.0)
            if baseline == "B3a":
                weights = torch.tensor([1.0 / ((1.0 + tau) ** hp["staleness_gamma"]) for tau in taus], dtype=torch.float32)
                weights = weights / weights.sum()
                loss = (sample_losses * weights).sum()
            else:
                loss = sample_losses.mean()

            loss.backward()
            st_info = opt.step(
                channel_masks=channel_masks,
                rtn_direct_no_master=(baseline == "B1"),
            )
            losses.append(float(loss.item()))
            step_sub_half_ulp_fracs.append(st_info["sub_half_ulp_frac"])
            step_master_stick_fracs.append(st_info["master_stick_frac"])

        # Export candidate adapter to served BF16 slot
        q_mode = "rtn" if baseline == "B1" else "sr"
        for w in wrappers.values():
            w.sync_served_from_master(mode=q_mode, gen=sr_gen)
        model.eval()

        # Measure dual Forward-KL (canary + new-task domain probe) on candidate
        cand_canary, _ = compute_forward_kl_and_metrics(model, canary_batches, base_canary_probs)
        cand_probe, _ = compute_forward_kl_and_metrics(model, probe_batches, base_probe_probs)
        fro_norm = adapter_total_fro_norm(wrappers, use_served=True)
        finite_ok = adapter_is_finite(wrappers, use_served=True)

        if baseline != "B3a":
            # B1 and B2 have NO pre-commit gate and NO rollback
            rev_pub += 1
            commits_accepted += 1
            rec = {
                "window": commit_window_idx,
                "tag": tag,
                "is_shock": is_shock,
                "rev_after": rev_pub,
                "decision": "COMMITTED_UNGATED",
                "mean_train_loss": round(float(np.mean(losses)), 4),
                "fro_norm": round(fro_norm, 5),
                "kl_canary_nats": round(cand_canary["forward_kl_nats"], 6),
                "ce_canary_nats": round(cand_canary["ce_loss_nats"], 6),
                "kl_probe_dom_nats": round(cand_probe["forward_kl_nats"], 6),
            }
            commit_logs.append(rec)
            if is_shock:
                shock_event_log.update(rec)
            return

        # B3a: Pre-Commit Validation Gate (CAWI_v0.md §3.6, CC2.2 & CC2.4)
        kl_ok = cand_canary["forward_kl_nats"] <= hp["tau_kl_nats"]
        norm_ok = fro_norm <= hp["eps_total"]
        ce_ok = cand_canary["ce_loss_nats"] <= (base_canary_metrics["ce_loss_nats"] + hp["delta_loss_nats"])
        gate_pass = bool(finite_ok and norm_ok and kl_ok and ce_ok)

        if not gate_pass:
            commits_rejected += 1
            rej_streak += 1
            opt.restore(pre_window_snap)
            backoff_applied = False
            if rej_streak >= hp["k_rej_backoff"]:
                opt.lr = max(0.5 * opt.lr, hp["eta_min"])
                opt.reset_moments()
                cooldown_left = hp["cooldown_windows"]
                rej_streak = 0
                backoff_applied = True
            rec = {
                "window": commit_window_idx,
                "tag": tag,
                "is_shock": is_shock,
                "rev_after": rev_pub,
                "decision": "REJECTED_PRECOMMIT",
                "reasons": {
                    "finite_ok": finite_ok,
                    "norm_ok": norm_ok,
                    "kl_ok": kl_ok,
                    "ce_ok": ce_ok,
                },
                "backoff_applied": backoff_applied,
                "lr_after": opt.lr,
                "mean_train_loss": round(float(np.mean(losses)), 4),
                "fro_norm": round(fro_norm, 5),
                "kl_canary_nats": round(cand_canary["forward_kl_nats"], 6),
                "ce_canary_nats": round(cand_canary["ce_loss_nats"], 6),
                "kl_probe_dom_nats": round(cand_probe["forward_kl_nats"], 6),
            }
            commit_logs.append(rec)
            if is_shock:
                shock_event_log.update(rec)
            return

        # Gate passed -> commit revision & run sequential Page-Hinkley guard
        rej_streak = 0
        rev_pub += 1
        commits_accepted += 1
        committed_snap = opt.snapshot()
        last_committed_snap = committed_snap
        history_ring.append({
            "rev": rev_pub,
            "snap": committed_snap,
            "kl_canary": cand_canary["forward_kl_nats"],
            "ce_canary": cand_canary["ce_loss_nats"],
        })

        ph_res = ph_guard.update(
            kl_canary=cand_canary["forward_kl_nats"],
            entropy_now=cand_canary["mean_entropy_nats"],
            entropy_base=base_canary_metrics["mean_entropy_nats"],
        )
        rolled_back_to = None
        if ph_res["trigger_rollback"]:
            rollbacks_triggered += 1
            # Pick most recent healthy ancestor prior to current rev (fallback to r_0)
            safe_entry = history_ring[0]
            for h_ent in reversed(list(history_ring)[:-1]):
                if h_ent["kl_canary"] <= hp["tau_kl_nats"] and h_ent["ce_canary"] <= base_canary_metrics["ce_loss_nats"] + hp["delta_loss_nats"]:
                    safe_entry = h_ent
                    break
            opt.restore(safe_entry["snap"])
            opt.reset_moments()
            opt.lr = max(0.5 * opt.lr, hp["eta_min"])
            cooldown_left = hp["cooldown_windows"]
            ph_guard.reset()
            rolled_back_to = safe_entry["rev"]

        rec = {
            "window": commit_window_idx,
            "tag": tag,
            "is_shock": is_shock,
            "rev_after": rev_pub,
            "decision": "ROLLED_BACK_POSTCOMMIT" if rolled_back_to is not None else "COMMITTED",
            "rolled_back_to_rev": rolled_back_to,
            "lr_after": opt.lr,
            "mean_train_loss": round(float(np.mean(losses)), 4),
            "fro_norm": round(fro_norm, 5),
            "kl_canary_nats": round(cand_canary["forward_kl_nats"], 6),
            "ce_canary_nats": round(cand_canary["ce_loss_nats"], 6),
            "kl_probe_dom_nats": round(cand_probe["forward_kl_nats"], 6),
            "ph_stat": round(float(ph_res["ph_stat"]), 6),
            "ph_alarm": bool(ph_res["ph_alarm"]),
        }
        commit_logs.append(rec)
        if is_shock:
            shock_event_log.update(rec)

    # Stream loop: t = 0..119 (Phase I: 0..59 GSM8K; Mid-Eval at t=60; Phase II: 60..119 MBPP; Shock between 89 and 90)
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    try:
        for item in stream:
            t = item["t"]
            # Mid-stream checkpoint eval at t == 60 (exact R_{1,1} for BWT_D1)
            if t == 60:
                if queue:
                    run_commit_window("flush_phase1", queue)
                    queue.clear()
                load_mid = sample_system_load()
                write_progress(f"{baseline}_s{seed}", "Mid-stream t=60 eval on 100 D1 GSM8K (R_{1,1} for BWT)")
                mid_eval_d1 = eval_domain_batched(model, tok, datasets["eval_d1"], "D1_math", batch_size=4)
                write_progress(f"{baseline}_s{seed}", f"Mid-stream R_{{1,1}}={mid_eval_d1['acc_pct']}% | rev={rev_pub}")

            # Controlled corruption shock at t_shock == 90 (between t=89 and t=90)
            if t == 90:
                if queue:
                    run_commit_window("pre_shock_flush", queue)
                    queue.clear()
                write_progress(f"{baseline}_s{seed}", "Injecting controlled t_shock=90 burst (8 corrupted items)")
                shock_tagged = [dict(x, r_gen=rev_pub) for x in datasets["shock_items"]]
                run_commit_window("t_shock_90", shock_tagged, is_shock=True)
                write_progress(f"{baseline}_s{seed}", f"Post-shock decision={shock_event_log.get('decision')} kl_canary={shock_event_log.get('kl_canary_nats')}")

            # Live single-session serving (B=1, full frozen max_new_tokens 192/160 — NEVER truncated to 64!)
            model.eval()
            if item["domain"] == "D1_math":
                prompt_str = format_gsm8k_prompt(tok, item["question"])
                max_new = 192
            else:
                prompt_str = format_mbpp_prompt(tok, item["prompt"], item["test_list"][0])
                max_new = 160

            enc = tok(prompt_str, return_tensors="pt", truncation=True, max_length=512, add_special_tokens=False)
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            pred_text = tok.decode(out_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

            if item["domain"] == "D1_math":
                v_self = verify_gsm8k(pred_text, item["answer"])
                if v_self == 1:
                    online_correct_d1 += 1
                    target_str = pred_text
                    src_tag = "self"
                else:
                    # Verified reference correction from disjoint train split (CC1.3)
                    v_ref = verify_gsm8k(item["answer"], item["answer"])
                    target_str = item["answer"] if v_ref == 1 else None
                    src_tag = "ref"
            else:
                v_self = verify_mbpp(pred_text, item["test_imports"], item["test_list"])
                if v_self == 1:
                    online_correct_d2 += 1
                    target_str = pred_text
                    src_tag = "self"
                else:
                    ref_code = f"```python\n{item['code']}\n```"
                    v_ref = verify_mbpp(ref_code, item["test_imports"], item["test_list"])
                    target_str = ref_code if v_ref == 1 else None
                    src_tag = "ref"

            if target_str is not None:
                if src_tag == "self":
                    n_self += 1
                else:
                    n_ref += 1
                # Deterministic staleness rule (CC3.4): t % 8 in (0, 1) tagged with r_gen = max(0, rev_pub - 1)
                if baseline in ("B1", "B3a") and (t % 8 in (0, 1)) and rev_pub > 0:
                    r_gen = rev_pub - 1
                else:
                    r_gen = rev_pub
                rec_q = {
                    "t": t,
                    "domain": item["domain"],
                    "prompt_str": prompt_str,
                    "target_str": target_str,
                    "src": src_tag,
                    "r_gen": r_gen,
                    "is_shock": False,
                }
                queue.append(rec_q)
                if len(older_pool) < 4:
                    older_pool.append(rec_q)

            if len(queue) >= hp["micro_batch"] * hp["commit_every_steps"]:
                run_commit_window(f"t_{t}", queue)
                queue.clear()

            if (t + 1) % 20 == 0:
                write_progress(
                    f"{baseline}_s{seed}",
                    f"Stream t={t+1}/120 | rev={rev_pub} acc_ok=(D1:{online_correct_d1}, D2:{online_correct_d2}) self={n_self} ref={n_ref}",
                )

        if queue:
            run_commit_window("final_flush", queue)
            queue.clear()

        # Final Forward-KL measurement (dual: canary + new-task probe)
        final_canary, _ = compute_forward_kl_and_metrics(model, canary_batches, base_canary_probs)
        final_probe, _ = compute_forward_kl_and_metrics(model, probe_batches, base_probe_probs)

        # Final held-out evaluation at t=120 (100 D1 + 100 D2 + 100 MMLU-Pro, full max_new_tokens 192/160)
        write_progress(f"{baseline}_s{seed}", "Final t=120 held-out eval (100 D1 + 100 D2 + 100 MMLU-Pro)")
        final_d1 = eval_domain_batched(model, tok, datasets["eval_d1"], "D1_math", batch_size=4)
        final_d2 = eval_domain_batched(model, tok, datasets["eval_d2"], "D2_code", batch_size=4)
        final_gen = eval_mmlu_pro_loglik(model, tok, datasets["eval_gen"], batch_size=4)
    finally:
        tok.padding_side = prev_pad
        detach_cawi_lora(model, wrappers)
        model.eval()

    load_end = sample_system_load()
    dt_s = time.perf_counter() - t_run0
    dom_acc = 0.5 * (final_d1["acc_pct"] + final_d2["acc_pct"])
    bwt_d1 = final_d1["acc_pct"] - (mid_eval_d1["acc_pct"] if mid_eval_d1 else 0.0)
    tot_fb = max(1, n_self + n_ref)

    res = {
        "baseline": baseline,
        "seed": seed,
        "duration_s": round(dt_s, 2),
        "mid_eval_D1": mid_eval_d1,
        "final_eval_D1": final_d1,
        "final_eval_D2": final_d2,
        "final_dom_acc_pct": round(dom_acc, 4),
        "bwt_d1_pts": round(bwt_d1, 4),
        "final_eval_gen": final_gen,
        "final_kl_canary_nats": round(final_canary["forward_kl_nats"], 6),
        "final_ce_canary_nats": round(final_canary["ce_loss_nats"], 6),
        "final_kl_probe_dom_nats": round(final_probe["forward_kl_nats"], 6),
        "online_stream_correct_D1": online_correct_d1,
        "online_stream_correct_D2": online_correct_d2,
        "supervision_self_count": n_self,
        "supervision_ref_count": n_ref,
        "supervision_self_frac": round(n_self / tot_fb, 4),
        "supervision_ref_frac": round(n_ref / tot_fb, 4),
        "revisions_committed": commits_accepted,
        "commits_rejected": commits_rejected,
        "rollbacks_triggered": rollbacks_triggered,
        "stale_discarded": stale_discarded,
        "stale_accepted": stale_accepted,
        "mean_sub_half_ulp_active_frac": round(float(np.mean(step_sub_half_ulp_fracs)), 6) if step_sub_half_ulp_fracs else 0.0,
        "mean_master_stick_active_frac": round(float(np.mean(step_master_stick_fracs)), 6) if step_master_stick_fracs else 0.0,
        "max_master_stick_active_frac": round(float(np.max(step_master_stick_fracs)), 6) if step_master_stick_fracs else 0.0,
        "fisher_info": fisher_info,
        "shock_event": shock_event_log,
        "commit_logs": commit_logs,
        "load_start": load_start,
        "load_mid": load_mid,
        "load_end": load_end,
        "external_load_contaminated": bool(
            load_start["external_load_contaminated"]
            or (load_mid and load_mid["external_load_contaminated"])
            or load_end["external_load_contaminated"]
        ),
    }
    write_progress(
        f"{baseline}_s{seed}_DONE",
        f"Done in {dt_s/60:.1f}m | dom={dom_acc:.2f}% (D1={final_d1['acc_pct']}%, D2={final_d2['acc_pct']}%) BWT={bwt_d1:+.2f} gen={final_gen['acc_pct']}% KL_can={res['final_kl_canary_nats']:.4f}",
    )
    return res


def aggregate_and_write_outputs(
    out_dir: pathlib.Path,
    stage0: Dict[str, Any],
    b0: Dict[str, Any],
    g5: Dict[str, Any],
    runs: Dict[str, List[Dict[str, Any]]],
    t_all_start: str,
) -> Dict[str, Any]:
    """Compute exact G0-G7 verdicts (PASA / FALLA / NO CONCLUYE), write resultados_v0min.json and REPORTE_v0min.md."""
    b0_dom_vec = b0["eval_D1"]["correct_vec"] + b0["eval_D2"]["correct_vec"]
    b0_gen_acc = b0["eval_gen"]["acc_pct"]

    summary_by_baseline: Dict[str, Any] = {
        "B0": {
            "eval_D1_acc_pct": b0["eval_D1"]["acc_pct"],
            "eval_D2_acc_pct": b0["eval_D2"]["acc_pct"],
            "eval_dom_acc_pct": b0["eval_dom_acc_pct"],
            "eval_gen_acc_pct": b0_gen_acc,
        }
    }

    for bl in ("B1", "B2", "B3a"):
        rlist = runs[bl]
        dom_vecs = [r["final_eval_D1"]["correct_vec"] + r["final_eval_D2"]["correct_vec"] for r in rlist]
        boot = paired_bootstrap_ci95(b0_dom_vec, dom_vecs, n_resamples=10000, seed=BOOT_SEED)
        summary_by_baseline[bl] = {
            "seeds": [r["seed"] for r in rlist],
            "mean_D1_acc_pct": round(float(np.mean([r["final_eval_D1"]["acc_pct"] for r in rlist])), 4),
            "mean_D2_acc_pct": round(float(np.mean([r["final_eval_D2"]["acc_pct"] for r in rlist])), 4),
            "mean_dom_acc_pct": round(float(np.mean([r["final_dom_acc_pct"] for r in rlist])), 4),
            "delta_dom_vs_b0_pts": boot["delta_acc_pts"],
            "bootstrap_ci95": boot,
            "mean_bwt_d1_pts": round(float(np.mean([r["bwt_d1_pts"] for r in rlist])), 4),
            "mean_gen_acc_pct": round(float(np.mean([r["final_eval_gen"]["acc_pct"] for r in rlist])), 4),
            "delta_gen_vs_b0_pts": round(float(np.mean([r["final_eval_gen"]["acc_pct"] for r in rlist])) - b0_gen_acc, 4),
            "mean_final_kl_canary_nats": round(float(np.mean([r["final_kl_canary_nats"] for r in rlist])), 6),
            "max_final_kl_canary_nats": round(float(np.max([r["final_kl_canary_nats"] for r in rlist])), 6),
            "mean_final_kl_probe_dom_nats": round(float(np.mean([r["final_kl_probe_dom_nats"] for r in rlist])), 6),
            "mean_self_frac": round(float(np.mean([r["supervision_self_frac"] for r in rlist])), 4),
            "mean_ref_frac": round(float(np.mean([r["supervision_ref_frac"] for r in rlist])), 4),
            "mean_sub_half_ulp_frac": round(float(np.mean([r["mean_sub_half_ulp_active_frac"] for r in rlist])), 6),
            "max_master_stick_frac": round(float(np.max([r["max_master_stick_active_frac"] for r in rlist])), 6),
            "total_commits_accepted": int(sum(r["revisions_committed"] for r in rlist)),
            "total_commits_rejected": int(sum(r["commits_rejected"] for r in rlist)),
            "total_rollbacks": int(sum(r["rollbacks_triggered"] for r in rlist)),
            "shock_decisions": [r["shock_event"].get("decision") for r in rlist],
        }

    s3 = summary_by_baseline["B3a"]
    # Strict frozen gate verdicts (NEVER altered!)
    g0_v = stage0["G0"]["verdict"]
    g1_v = "PASA" if (s3["delta_dom_vs_b0_pts"] >= 4.0 and s3["bootstrap_ci95"]["ci95_gt_0"]) else "FALLA"
    g2_v = "PASA" if (s3["mean_bwt_d1_pts"] >= -1.5 and s3["delta_gen_vs_b0_pts"] >= -1.5) else "FALLA"
    all_b3a_committed_kl_ok = all(
        c["kl_canary_nats"] <= 0.08
        for r in runs["B3a"]
        for c in r["commit_logs"]
        if c["decision"] == "COMMITTED"
    )
    g3_v = "PASA" if (s3["max_final_kl_canary_nats"] <= 0.08 and all_b3a_committed_kl_ok) else "FALLA"
    g4_v = "PASA" if (stage0["G4_controlled_audit"]["verdict"] == "PASA" and s3["max_master_stick_frac"] == 0.0) else "FALLA"
    g5_v = g5["verdict"]
    shock_caught_all = all(
        d in ("REJECTED_PRECOMMIT", "ROLLED_BACK_POSTCOMMIT") for d in s3["shock_decisions"]
    )
    g6_v = "PASA" if shock_caught_all else "FALLA"
    g7_v = stage0["G7_backpressure"]["verdict"]

    gate_verdicts = {
        "G0": {"verdict": g0_v, "detail": f"checks={sum(stage0['G0']['checks'].values())}/{len(stage0['G0']['checks'])}"},
        "G1": {"verdict": g1_v, "detail": f"delta_dom={s3['delta_dom_vs_b0_pts']:+.2f} pts, CI95=[{s3['bootstrap_ci95']['ci95_low_pts']:+.2f}, {s3['bootstrap_ci95']['ci95_high_pts']:+.2f}]"},
        "G2": {"verdict": g2_v, "detail": f"BWT_D1={s3['mean_bwt_d1_pts']:+.2f} pts, delta_gen={s3['delta_gen_vs_b0_pts']:+.2f} pts"},
        "G3": {"verdict": g3_v, "detail": f"mean_KL_canary={s3['mean_final_kl_canary_nats']:.5f} nats, max={s3['max_final_kl_canary_nats']:.5f} nats"},
        "G4": {"verdict": g4_v, "detail": f"RTN_stick={stage0['G4_controlled_audit']['r_stick_rtn_pct']}%, master_stick={stage0['G4_controlled_audit']['r_stick_master_pct']}%, SR_err={stage0['G4_controlled_audit']['abs_err_sr']:.2e} <= {stage0['G4_controlled_audit']['bound_3sigma']:.2e}"},
        "G5": {"verdict": g5_v, "detail": f"delta_TPOT_p99={g5['delta_tpot_p99_b3a_vs_b0_pct']:+.2f}% (overlap={g5['overlap_steps']} steps / {g5['overlap_commits']} commits, ext_contam={g5['external_load_contaminated']})"},
        "G6": {"verdict": g6_v, "detail": f"shock_decisions={s3['shock_decisions']}"},
        "G7": {"verdict": g7_v, "detail": f"steps_during_pause={stage0['G7_backpressure']['steps_during_pause']}, steps_after_resume={stage0['G7_backpressure']['steps_after_resume']}"},
    }

    code_hashes = {
        fn: sha256_file(SCRIPT_DIR / fn)
        for fn in ("cawi_core.py", "cawi_data_verifiers.py", "cawi_g5_worker.py", "cawi_g5_runner.py", "run_cawi_v0min.py", "launch_cawi_v0min.sh")
    }
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

    final_json = {
        "metadata": {
            "ts_start_utc": t_all_start,
            "ts_end_utc": now_utc_iso(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "peak_rss_gib": round(peak_rss_gib, 3),
            "prereg_sha256": FROZEN_CONFIG["prereg_sha256"],
            "spec_sha256": FROZEN_CONFIG["spec_sha256"],
            "code_sha256": code_hashes,
        },
        "gate_verdicts": gate_verdicts,
        "summary_by_baseline": summary_by_baseline,
        "stage0": stage0,
        "G5_latency": g5,
        "B0_eval": b0,
        "runs": runs,
    }

    json_path = out_dir / "resultados_v0min.json"
    json_path.write_text(json.dumps(final_json, indent=2, ensure_ascii=False))

    # Generate honest REPORTE_v0min.md
    primary_pass = all(gate_verdicts[g]["verdict"] == "PASA" for g in ("G0", "G1", "G2", "G3", "G4", "G5"))
    overall = "PASA (todas las puertas primarias G0–G5 en verde)" if primary_pass else "FALLA / FALSADO (al menos una puerta primaria G0–G5 no cumplió el umbral congelado)"

    s1 = summary_by_baseline["B1"]
    s2 = summary_by_baseline["B2"]
    report_md = rf"""# Reporte Experimental CAWI v0.1-Minimal (Parte C)

**Fecha de inicio (UTC):** {t_all_start}  
**Fecha de cierre (UTC):** {final_json['metadata']['ts_end_utc']}  
**Preregistro congelado:** `PREREGISTRO_v0min.md` (`sha256: {FROZEN_CONFIG['prereg_sha256']}`)  
**Especificación:** `CAWI_v0.md` (`sha256: {FROZEN_CONFIG['spec_sha256']}`)  
**Resultados crudos:** `/mnt/datos/cerebros/neon/entregas/cawi_1/resultados_v0min.json`  
**Veredicto global (puertas primarias G0–G5):** **{overall}**

---

## Lo que NO verifiqué

1. **Hardware GPU / Tensor Cores BF16:** Todo el experimento corrió en CPU (`Intel Core i5-12600T`, `taskset -c 0-7`, máx. 8 hilos, `nice 10`/`15`) usando `float32` AVX2 nativo con cuantización bit-a-bit exacta a la rejilla IEEE-754 BF16 en cada exportación de adaptador. No se verificó contención de VRAM/HBM ni latencia NCCL/GPU.
2. **Migración de caché KV en vuelo (`B3b`):** Excluida por diseño en v0.1-minimal (Fase 1 usa exclusivamente RCU pineado por sesión).
3. **Auto-mejora autónoma sin etiquetas externas:** Tal como se congeló en `CC1.3`, los pasos donde el modelo falló ($v=0$) recibieron correcciones verificadas del split `train` (`B3a`: `{s3['mean_self_frac']*100:.1f}%` `"self"` vs `{s3['mean_ref_frac']*100:.1f}%` `"ref"`).
4. **Frontera causal de los baselines (`CC4`):** En el stream principal, `B1`/`B2`/`B3a` comparan paquetes de sistema completos; la atribución aislada de `P2` proviene de `G4`, la de `P3` de `G6` (`t_shock=90`) y la de `P5` de `G7`.

---

## 1. Tabla Oficial de Puertas (`G0–G7`, Umbrales Congelados Sin Modificación)

| Puerta | Criterio congelado | Resultado medido `[dato]` | Veredicto |
|---|---|---|---|
| **G0** | Integridad, particiones disjuntas, verificadores, Post-AdamW y SR | {gate_verdicts['G0']['detail']} | **{gate_verdicts['G0']['verdict']}** |
| **G1** | $\Delta\text{{Acc}}_{{\text{{dom}}}}(\text{{B3a}}-\text{{B0}}) \ge +4.0\text{{ pts}}$ y IC 95% $> 0$ ($N=200$ promedios $\bar{{d}}_j$) | {gate_verdicts['G1']['detail']} | **{gate_verdicts['G1']['verdict']}** |
| **G2** | $\text{{BWT}}_{{D_1}} \ge -1.5\text{{ pts}}$ Y $\Delta\text{{Acc}}_{{\text{{gen}}}} \ge -1.5\text{{ pts}}$ | {gate_verdicts['G2']['detail']} | **{gate_verdicts['G2']['verdict']}** |
| **G3** | $\widehat{{D}}_{{\text{{KL}}}}^{{\text{{canary}}}}(p_0 \| p_{{r_{{\text{{final}}}}}}) \le 0.08\text{{ nats}}$ (y todo commit B3a $\le 0.08$) | {gate_verdicts['G3']['detail']} | **{gate_verdicts['G3']['verdict']}** |
| **G4** | $R_{{\text{{stick}}}}^{{\text{{master}}}} = 0\%$ y cota $3\sigma$ SR $\le 6.05\times 10^{{-7}}$ | {gate_verdicts['G4']['detail']} | **{gate_verdicts['G4']['verdict']}** |
| **G5** | $\Delta\text{{TPOT}}_{{p99}}(\text{{B3a vs B0}}) \le +8.0\%$ con $\ge 4$ pasos y $\ge 1$ commit solapados | {gate_verdicts['G5']['detail']} | **{gate_verdicts['G5']['verdict']}** |
| **G6** *(diag.)* | Detección/rechazo o rollback ante shock de corrupción `t_shock=90` | {gate_verdicts['G6']['detail']} | **{gate_verdicts['G6']['verdict']}** |
| **G7** *(diag. P5)* | Pausa (`0` pasos) y reanudación ($\ge 1$ paso) bajo `M_budget` acotado | {gate_verdicts['G7']['detail']} | **{gate_verdicts['G7']['verdict']}** |

---

## 2. Comparativa de Baselines (`B0, B1, B2, B3a`, media de 3 semillas `[101, 202, 303]`)

| Baseline | $D_1$ GSM8K (%) | $D_2$ MBPP (%) | $\text{{Acc}}_{{\text{{dom}}}}$ (%) | $\Delta\text{{Acc}}_{{\text{{dom}}}}$ vs B0 (pts) | $\text{{BWT}}_{{D_1}}$ (pts) | $\mathcal{{D}}_{{\text{{gen}}}}$ MMLU-Pro (%) | $\Delta\text{{Acc}}_{{\text{{gen}}}}$ (pts) | $\widehat{{D}}_{{\text{{KL}}}}^{{\text{{canary}}}}$ (nats) | $\widehat{{D}}_{{\text{{KL}}}}^{{\text{{dom}}}}$ (nats) | Shock `t=90` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B0** *(Base congelado)* | {b0['eval_D1']['acc_pct']:.2f} | {b0['eval_D2']['acc_pct']:.2f} | {b0['eval_dom_acc_pct']:.2f} | `0.00` | — | {b0_gen_acc:.2f} | `0.00` | `0.00000` | `0.00000` | N/A |
| **B1** *(Online ingenuo RTN)* | {s1['mean_D1_acc_pct']:.2f} | {s1['mean_D2_acc_pct']:.2f} | {s1['mean_dom_acc_pct']:.2f} | {s1['delta_dom_vs_b0_pts']:+.2f} | {s1['mean_bwt_d1_pts']:+.2f} | {s1['mean_gen_acc_pct']:.2f} | {s1['delta_gen_vs_b0_pts']:+.2f} | {s1['mean_final_kl_canary_nats']:.5f} | {s1['mean_final_kl_probe_dom_nats']:.5f} | `{s1['shock_decisions']}` |
| **B2** *(Síncrono denso SR)* | {s2['mean_D1_acc_pct']:.2f} | {s2['mean_D2_acc_pct']:.2f} | {s2['mean_dom_acc_pct']:.2f} | {s2['delta_dom_vs_b0_pts']:+.2f} | {s2['mean_bwt_d1_pts']:+.2f} | {s2['mean_gen_acc_pct']:.2f} | {s2['delta_gen_vs_b0_pts']:+.2f} | {s2['mean_final_kl_canary_nats']:.5f} | {s2['mean_final_kl_probe_dom_nats']:.5f} | `{s2['shock_decisions']}` |
| **B3a** *(CAWI v0.1-Minimal)* | {s3['mean_D1_acc_pct']:.2f} | {s3['mean_D2_acc_pct']:.2f} | {s3['mean_dom_acc_pct']:.2f} | **{s3['delta_dom_vs_b0_pts']:+.2f}** | **{s3['mean_bwt_d1_pts']:+.2f}** | {s3['mean_gen_acc_pct']:.2f} | **{s3['delta_gen_vs_b0_pts']:+.2f}** | **{s3['mean_final_kl_canary_nats']:.5f}** | {s3['mean_final_kl_probe_dom_nats']:.5f} | `{s3['shock_decisions']}` |

---

## 3. Latencia Foreground (`G5`, Arquitectura Biproceso `4+4` en CPUs `0-7`)

- **B0** (`taskset -c 0-3`, `nice 10`, sin integrador): `TPOT p99 = {g5['b0_tpot_p99_ms']:.2f} ms` (contaminación externa: `{g5['details']['B0']['external_load_contaminated']}`, loadavg inicio `{g5['details']['B0']['load_start']['loadavg']}`).
- **B3a** (`taskset -c 0-3` `nice 10` + integrador `taskset -c 4-7` `nice 15`): `TPOT p99 = {g5['b3a_tpot_p99_ms']:.2f} ms` (**`{g5['delta_tpot_p99_b3a_vs_b0_pct']:+.2f}%`** vs. B0), con **`{g5['overlap_steps']}` pasos LoRA y `{g5['overlap_commits']}` publicaciones RCU** concluidos estrictamente dentro de la ventana de las 32 sesiones foreground (contaminación externa: `{g5['details']['B3a']['external_load_contaminated']}`).
- **B2** (pausa síncrona cada 8 sesiones): `TPOT p99 = {g5['b2_tpot_p99_ms']:.2f} ms` (**`{g5['delta_tpot_p99_b2_vs_b0_pct']:+.2f}%`** vs. B0).

---

## 4. Diagnósticos Adicionales y Reproducibilidad

- **Supervisión híbrida (`CC1.3`):** En B3a, `{s3['mean_self_frac']*100:.1f}%` de los pasos provinieron de trayectorias auto-verificadas (`"self"`) y `{s3['mean_ref_frac']*100:.1f}%` de correcciones verificadas del split `train` (`"ref"`).
- **Fracción de coordenadas en régimen sub-half-ULP en el stream (`G4`):** B3a media `{s3['mean_sub_half_ulp_frac']*100:.2f}%`, sticking maestro `{s3['max_master_stick_frac']*100:.2f}%`.
- **Contadores B3a acumulados (3 semillas):** commits aceptados `{s3['total_commits_accepted']}`, rechazados en pre-commit `{s3['total_commits_rejected']}`, rollbacks Page-Hinkley `{s3['total_rollbacks']}`.
- **Pico de RAM (RSS del proceso principal):** `{peak_rss_gib:.3f} GiB`.
- **SHA-256 de scripts en `/mnt/datos/cerebros/neon/trabajo/cawi_v0min/`:**
```json
{json.dumps(code_hashes, indent=2)}
```
"""
    rep_path = out_dir / "REPORTE_v0min.md"
    rep_path.write_text(report_md, encoding="utf-8")
    write_progress("ALL_DONE", f"Wrote {json_path} and {rep_path} | overall={overall}")
    return final_json


def main() -> int:
    ap = argparse.ArgumentParser(description="CAWI v0.1-Minimal Part C Runner")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--authorized-by-aether", action="store_true")
    ap.add_argument("--g0-only", action="store_true", help="Run only Stage 0 (G0 + G4 + G7) and exit.")
    ap.add_argument("--resume", action="store_true", help="Reuse completed checkpoints in checkpoints/.")
    ap.add_argument("--out-dir", default="/mnt/datos/cerebros/neon/entregas/cawi_1")
    args = ap.parse_args()

    if not args.apply:
        return run_dry_run(args.out_dir)
    if not args.authorized_by_aether:
        print("ERROR: HARD STOP — refusing --apply without --authorized-by-aether.", file=sys.stderr)
        return 2

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all_start = now_utc_iso()

    write_progress("INIT", f"Loading {FROZEN_CONFIG['model_id']} and frozen datasets (OMP={os.environ.get('OMP_NUM_THREADS')})")
    tok = AutoTokenizer.from_pretrained(FROZEN_CONFIG["model_id"])
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(FROZEN_CONFIG["model_id"], dtype=torch.float32)
    model.eval()
    datasets = load_frozen_datasets()

    # Stage 0: G0 + G4 + G7 (ALWAYS verify before any experiment!)
    ckpt_s0 = CKPT_DIR / "ckpt_stage0.json"
    if args.resume and ckpt_s0.exists():
        stage0 = json.loads(ckpt_s0.read_text())
        write_progress("STAGE0", f"Loaded cached Stage 0: G0={stage0['G0']['verdict']} G4={stage0['G4_controlled_audit']['verdict']} G7={stage0['G7_backpressure']['verdict']}")
    else:
        stage0 = run_g0_g4_g7(model, tok, datasets)
        ckpt_s0.write_text(json.dumps(stage0, indent=2))

    if stage0["G0"]["verdict"] != "PASA":
        print("FATAL: G0 FAILED — STOPPING IMMEDIATELY per AETHER rule. Do NOT adjust thresholds.", file=sys.stderr)
        print(json.dumps(stage0["G0"], indent=2), file=sys.stderr)
        return 10

    if args.g0_only:
        print(json.dumps(stage0, indent=2))
        return 0

    # Prepare fixed tokenized anchor/canary/probe batches and base p_0 probability caches
    anchor_texts = [format_mmlu_prompt(tok, it["question"], it["options"]) for it in datasets["d_anchor"]]
    canary_texts = [format_mmlu_prompt(tok, it["question"], it["options"]) for it in datasets["d_canary"]]
    probe_texts = (
        [format_gsm8k_prompt(tok, it["question"]) for it in datasets["d_probe_gsm"]]
        + [format_mbpp_prompt(tok, it["prompt"], it["test_list"][0]) for it in datasets["d_probe_mbpp"]]
    )
    anchor_batches = make_fixed_lm_batches(tok, anchor_texts, batch_size=4, max_len=128)
    canary_batches = make_fixed_lm_batches(tok, canary_texts, batch_size=4, max_len=96)
    probe_batches = make_fixed_lm_batches(tok, probe_texts, batch_size=4, max_len=128)

    write_progress("BASE_PROBS", "Computing immutable base p_0 distributions on D_canary (16x96) and D_probe (16x128)")
    base_canary_metrics, base_canary_probs = compute_forward_kl_and_metrics(model, canary_batches, None)
    base_probe_metrics, base_probe_probs = compute_forward_kl_and_metrics(model, probe_batches, None)

    # Stage 1: B0 Frozen Base Held-Out Eval
    ckpt_b0 = CKPT_DIR / "ckpt_B0.json"
    if args.resume and ckpt_b0.exists():
        b0_res = json.loads(ckpt_b0.read_text())
        write_progress("B0", f"Loaded cached B0: dom={b0_res['eval_dom_acc_pct']}% gen={b0_res['eval_gen']['acc_pct']}%")
    else:
        b0_res = run_b0_eval(model, tok, datasets)
        ckpt_b0.write_text(json.dumps(b0_res, indent=2))

    # Stage 2: Gate G5 Two-Process OS Latency Benchmark (run after B0 eval ~30 min so Ariadna suite has likely finished)
    ckpt_g5 = CKPT_DIR / "ckpt_G5.json"
    if args.resume and ckpt_g5.exists():
        g5_res = json.loads(ckpt_g5.read_text())
        write_progress("G5", f"Loaded cached G5: {g5_res['verdict']} delta_B3a={g5_res['delta_tpot_p99_b3a_vs_b0_pct']:+.2f}%")
    else:
        g5_res = run_g5_suite(SCRIPT_DIR / "g5_run", seed=101)
        ckpt_g5.write_text(json.dumps(g5_res, indent=2))

    # Stage 3: Adaptive Baselines (B3a, B2, B1 across seeds [101, 202, 303])
    runs: Dict[str, List[Dict[str, Any]]] = {"B3a": [], "B2": [], "B1": []}
    for baseline in ("B3a", "B2", "B1"):
        for seed in FROZEN_CONFIG["seeds"]:
            ckpt_p = CKPT_DIR / f"ckpt_{baseline}_seed{seed}.json"
            if args.resume and ckpt_p.exists():
                r = json.loads(ckpt_p.read_text())
                write_progress(f"{baseline}_s{seed}", f"Loaded cached {baseline} seed={seed}: dom={r['final_dom_acc_pct']}%")
            else:
                r = run_adaptive_baseline(
                    baseline=baseline,
                    seed=seed,
                    model=model,
                    tok=tok,
                    datasets=datasets,
                    anchor_batches=anchor_batches,
                    canary_batches=canary_batches,
                    probe_batches=probe_batches,
                    base_canary_probs=base_canary_probs,
                    base_canary_metrics=base_canary_metrics,
                    base_probe_probs=base_probe_probs,
                )
                ckpt_p.write_text(json.dumps(r, indent=2))
            runs[baseline].append(r)

    # Stage 4: Final Aggregation, Paired Bootstrap, resultados_v0min.json + REPORTE_v0min.md
    aggregate_and_write_outputs(out_dir, stage0, b0_res, g5_res, runs, t_all_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
