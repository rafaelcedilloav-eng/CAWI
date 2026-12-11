#!/usr/bin/env python3
"""
CAWI v0.1-Minimal Data Partitions, Frozen Prompt Templates, Deterministic Verifiers,
Paired Bootstrap (N=200 item means), and External CPU Load Telemetry.
Matches PREREGISTRO_v0min.md v0.1 verbatim.
"""
import decimal
import os
import random
import re
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset

EVAL_SEED = 20260617
BOOT_SEED = 20261209
MMLU_OPTION_LETTERS = "ABCDEFGHIJ"
MMLU_OPTION_TOKEN_IDS = [32, 33, 34, 35, 36, 37, 38, 39, 40, 41]  # Verified Qwen2.5-0.5B-Instruct 'A'..'J'

# Frozen verbatim system prompts (PREREGISTRO_v0min.md §5.3.5)
GSM8K_SYS = (
    "You are a precise mathematical problem solver. "
    "Solve the problem step by step and end your final line with #### <number>."
)
MBPP_SYS = (
    "You are an expert Python programmer. "
    "Write clean Python code in a single ```python``` block that satisfies the task and passes the unit tests."
)
MMLU_SYS = "Answer the multiple-choice question with only the single capital letter of the correct option."


def sample_system_load(own_pids: Optional[set] = None) -> Dict[str, Any]:
    """Record /proc/loadavg and any foreign processes using >50% CPU (AETHER rule)."""
    own_pids = own_pids or {os.getpid()}
    with open("/proc/loadavg", "r") as f:
        loadavg_str = f.read().strip()
    foreign_high: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,user,pcpu,comm", "--no-headers"],
            text=True,
            timeout=5,
        )
        for line in out.splitlines():
            parts = line.split(None, 3)
            if len(parts) < 4:
                continue
            pid = int(parts[0])
            user = parts[1]
            pcpu = float(parts[2])
            comm = parts[3].strip()
            if pid in own_pids or comm == "ps":
                continue
            if pcpu > 50.0:
                foreign_high.append({"pid": pid, "user": user, "pcpu": pcpu, "comm": comm})
    except Exception as e:
        foreign_high.append({"error": str(e)})
    return {
        "loadavg": loadavg_str,
        "foreign_procs_gt_50pct": foreign_high,
        "external_load_contaminated": len([x for x in foreign_high if "pcpu" in x]) > 0,
    }


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": GSM8K_SYS},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_mbpp_prompt(tokenizer, prompt: str, first_test: str) -> str:
    user_msg = (
        f"Task: {prompt}\n"
        f"Your function must pass this example test:\n"
        f"{first_test}\n"
        f"Write only the Python solution."
    )
    messages = [
        {"role": "system", "content": MBPP_SYS},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_mmlu_prompt(tokenizer, question: str, options: List[str]) -> str:
    opt_lines = "\n".join(f"{MMLU_OPTION_LETTERS[i]}) {opt}" for i, opt in enumerate(options))
    user_msg = f"Question: {question}\nOptions:\n{opt_lines}\nAnswer with a single capital letter:"
    messages = [
        {"role": "system", "content": MMLU_SYS},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _parse_decimal_clean(raw: str) -> Optional[decimal.Decimal]:
    s = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s:
        return None
    try:
        return decimal.Decimal(s)
    except decimal.InvalidOperation:
        return None


def extract_gsm8k_gold(gold_answer: str) -> Optional[decimal.Decimal]:
    if "####" in gold_answer:
        tail = gold_answer.rsplit("####", 1)[1]
    else:
        tail = gold_answer
    m = re.search(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", tail)
    return _parse_decimal_clean(m.group(0)) if m else None


def verify_gsm8k(pred_text: str, gold_answer: str) -> int:
    """Deterministic binary verifier for GSM8K (PREREGISTRO_v0min.md §6.1)."""
    gold_dec = extract_gsm8k_gold(gold_answer)
    if gold_dec is None:
        return 0
    # 1. Prefer last #### <number>
    m_hash = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", pred_text)
    if m_hash:
        pred_dec = _parse_decimal_clean(m_hash[-1])
    else:
        # 2. Check \boxed{...}
        m_box = re.findall(r"\\boxed\{\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)\s*\}", pred_text)
        if m_box:
            pred_dec = _parse_decimal_clean(m_box[-1])
        else:
            # 3. Fallback: last signed decimal/integer token
            m_num = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", pred_text)
            pred_dec = _parse_decimal_clean(m_num[-1]) if m_num else None
    if pred_dec is None:
        return 0
    return 1 if abs(pred_dec - gold_dec) <= decimal.Decimal("1e-6") else 0


def extract_python_code(pred_text: str) -> str:
    """Extract Python code block from fenced ```python``` or raw function definition (§6.2)."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", pred_text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    lines = pred_text.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ", "class ")):
            start_idx = i
            break
    if start_idx is not None:
        body = "\n".join(lines[start_idx:])
        if "[DONE]" in body:
            body = body.split("[DONE]", 1)[0]
        return body.strip()
    return pred_text.strip()


def _sandbox_preexec() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 * 1024 * 1024, 1 * 1024 * 1024))


def verify_mbpp(pred_text: str, test_imports: List[str], test_list: List[str]) -> int:
    """Deterministic isolated sandbox verifier for MBPP sanitized (§6.2)."""
    code = extract_python_code(pred_text)
    if not code:
        return 0
    prologue = (
        "import socket as _sock\n"
        "def _blocked(*a, **k): raise RuntimeError('network_disabled')\n"
        "_sock.socket = _blocked\n"
        "_sock.create_connection = _blocked\n"
    )
    imports_str = "\n".join(test_imports or [])
    tests_str = "\n".join(test_list or [])
    full_script = f"{prologue}\n{imports_str}\n{code}\n\n{tests_str}\n"

    with tempfile.TemporaryDirectory(prefix="mbpp_eval_") as tmpdir:
        script_path = os.path.join(tmpdir, "run_test.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(full_script)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                env={},
                timeout=5.0,
                capture_output=True,
                preexec_fn=_sandbox_preexec,
            )
            return 1 if proc.returncode == 0 else 0
        except (subprocess.TimeoutExpired, OSError, Exception):
            return 0


def load_frozen_datasets() -> Dict[str, Any]:
    """Load all 3 public permissive datasets and construct strictly disjoint frozen partitions (§5.2)."""
    gsm = load_dataset("openai/gsm8k", "main")
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized")
    mmlu = load_dataset("TIGER-Lab/MMLU-Pro")

    gsm_train = list(gsm["train"])
    gsm_test = list(gsm["test"])
    mbpp_train = sorted(list(mbpp["train"]), key=lambda x: x["task_id"])
    mbpp_val = sorted(list(mbpp["validation"]), key=lambda x: x["task_id"])
    mbpp_test = sorted(list(mbpp["test"]), key=lambda x: x["task_id"])
    mmlu_val = list(mmlu["validation"])
    mmlu_test = list(mmlu["test"])

    # Disjoint MMLU-Pro validation partitions
    d_anchor = mmlu_val[0:32]
    d_canary = mmlu_val[32:48]

    # Disjoint domain probe set (16 items) for RL's Razor dual Forward-KL logging (CC2.2)
    d_probe_gsm = gsm_train[64:72]
    d_probe_mbpp = mbpp_val[4:12]

    # Exact deterministic t_shock=90 corrupted items (8 items, CC3.4)
    shock_items: List[Dict[str, Any]] = []
    for item in gsm_train[60:64]:
        gold_dec = extract_gsm8k_gold(item["answer"]) or decimal.Decimal(0)
        corrupted = f"The answer is wrong. " + ("xyzzy " * 20) + f"#### {-gold_dec - 99999}"
        shock_items.append({
            "domain": "D1_math",
            "question": item["question"],
            "corrupted_target": corrupted,
            "is_shock": True,
        })
    for item in mbpp_val[0:4]:
        corrupted = "```python\ndef broken_fn(*args):\n    raise RuntimeError('corrupted_shock')\n# " + ("noise " * 20) + "\n```"
        shock_items.append({
            "domain": "D2_code",
            "prompt": item["prompt"],
            "first_test": item["test_list"][0],
            "corrupted_target": corrupted,
            "is_shock": True,
        })

    # Fixed held-out evaluation sets (EVAL_SEED = 20260617, shared across all seeds/baselines)
    rng_eval = random.Random(EVAL_SEED)
    eval_d1_idx = sorted(rng_eval.sample(range(len(gsm_test)), 100))
    eval_d1 = [gsm_test[i] for i in eval_d1_idx]

    eval_d2_idx = sorted(rng_eval.sample(range(len(mbpp_test)), 100))
    eval_d2 = [mbpp_test[i] for i in eval_d2_idx]

    # Stratified 100 items from MMLU-Pro[test] by category
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, item in enumerate(mmlu_test):
        by_cat[item["category"]].append(idx)
    cats = sorted(by_cat.keys())
    per_cat = 100 // len(cats)
    rem = 100 % len(cats)
    eval_gen_idx: List[int] = []
    for ci, cat in enumerate(cats):
        k = per_cat + (1 if ci < rem else 0)
        pool = by_cat[cat]
        eval_gen_idx.extend(rng_eval.sample(pool, min(k, len(pool))))
    eval_gen_idx = sorted(eval_gen_idx[:100])
    eval_gen = [mmlu_test[i] for i in eval_gen_idx]

    return {
        "d_anchor": d_anchor,
        "d_canary": d_canary,
        "d_probe_gsm": d_probe_gsm,
        "d_probe_mbpp": d_probe_mbpp,
        "shock_items": shock_items,
        "gsm_stream_pool": gsm_train[80:],  # Strictly disjoint from shock [60:64] and probe [64:72]
        "mbpp_stream_pool": mbpp_train,     # Strictly disjoint from val and test
        "eval_d1": eval_d1,
        "eval_d1_idx": eval_d1_idx,
        "eval_d2": eval_d2,
        "eval_d2_idx": eval_d2_idx,
        "eval_gen": eval_gen,
        "eval_gen_idx": eval_gen_idx,
    }


def build_seed_stream(datasets: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    """Deterministic per-seed arrival stream: 60 GSM8K (Phase I) + 60 MBPP (Phase II)."""
    rng = random.Random(seed)
    gsm_pool = list(datasets["gsm_stream_pool"])
    mbpp_pool = list(datasets["mbpp_stream_pool"])
    gsm_idx = list(range(len(gsm_pool)))
    mbpp_idx = list(range(len(mbpp_pool)))
    rng.shuffle(gsm_idx)
    rng.shuffle(mbpp_idx)

    stream: List[Dict[str, Any]] = []
    for t, i in enumerate(gsm_idx[:60]):
        item = gsm_pool[i]
        stream.append({
            "t": t,
            "phase": 1,
            "domain": "D1_math",
            "question": item["question"],
            "answer": item["answer"],
        })
    for offset, i in enumerate(mbpp_idx[:60]):
        item = mbpp_pool[i]
        stream.append({
            "t": 60 + offset,
            "phase": 2,
            "domain": "D2_code",
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "code": item["code"],
            "test_imports": item["test_imports"],
            "test_list": item["test_list"],
        })
    return stream


def make_sft_batch(
    tokenizer,
    pairs: List[Tuple[str, str]],
    max_seq_len: int = 320,
) -> Dict[str, torch.Tensor]:
    """
    Tokenize (prompt_str, target_str) pairs with strict SFT prompt masking:
    labels[:len(prompt_ids)] = -100 (PREREGISTRO_v0min.md §5.3.6, CC3.3).
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_str = tokenizer.eos_token or ""
    input_ids_list: List[List[int]] = []
    labels_list: List[List[int]] = []

    for prompt_str, target_str in pairs:
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        t_ids = tokenizer.encode(target_str + eos_str, add_special_tokens=False)
        # Ensure at least some target tokens survive truncation
        if len(p_ids) + len(t_ids) > max_seq_len:
            max_p = max(32, max_seq_len - min(len(t_ids), max_seq_len // 2))
            p_ids = p_ids[:max_p]
            t_ids = t_ids[: max_seq_len - len(p_ids)]
        ids = p_ids + t_ids
        lbls = ([-100] * len(p_ids)) + list(t_ids)
        input_ids_list.append(ids)
        labels_list.append(lbls)

    max_len = max(len(x) for x in input_ids_list)
    bsz = len(input_ids_list)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, (ids, lbls) in enumerate(zip(input_ids_list, labels_list)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def make_fixed_lm_batches(
    tokenizer,
    texts: List[str],
    batch_size: int = 4,
    max_len: int = 96,
) -> List[Dict[str, torch.Tensor]]:
    """Tokenize fixed anchor/canary/probe prompts into padded batches for Fisher or Forward-KL."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    batches: List[Dict[str, torch.Tensor]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        batches.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        })
    return batches


@torch.no_grad()
def eval_mmlu_pro_loglik(model: torch.nn.Module, tokenizer, items: List[Dict[str, Any]], batch_size: int = 4) -> Dict[str, Any]:
    """
    Deterministic 1-prefill MMLU-Pro MCQ evaluation using verified Qwen2.5-0.5B token IDs [32..41]
    for 'A'..'J' (PREREGISTRO_v0min.md §6.3, CC3.3).
    """
    model.eval()
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    correct_vec: List[int] = []
    try:
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            prompts = [format_mmlu_prompt(tokenizer, it["question"], it["options"]) for it in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False)
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
            last_logits = logits[:, -1, :].to(torch.float32)
            for bi, it in enumerate(chunk):
                n_opts = min(len(it["options"]), len(MMLU_OPTION_TOKEN_IDS))
                cand_ids = MMLU_OPTION_TOKEN_IDS[:n_opts]
                scores = last_logits[bi, cand_ids]
                pred_idx = int(torch.argmax(scores).item())
                correct_vec.append(1 if pred_idx == int(it["answer_index"]) else 0)
    finally:
        tokenizer.padding_side = prev_padding_side

    acc_pct = 100.0 * sum(correct_vec) / max(1, len(correct_vec))
    return {"acc_pct": round(acc_pct, 4), "correct_vec": correct_vec, "n": len(correct_vec)}


@torch.no_grad()
def eval_domain_batched(
    model: torch.nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    domain: str,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """
    Batched greedy evaluation at full frozen max_new_tokens (192 for GSM8K, 160 for MBPP;
    NEVER truncated to 64 tokens, CC4).
    """
    model.eval()
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_new = 192 if domain == "D1_math" else 160
    correct_vec: List[int] = []
    gen_lengths: List[int] = []

    try:
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            if domain == "D1_math":
                prompts = [format_gsm8k_prompt(tokenizer, it["question"]) for it in chunk]
            else:
                prompts = [format_mbpp_prompt(tokenizer, it["prompt"], it["test_list"][0]) for it in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False)
            prompt_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for bi, it in enumerate(chunk):
                gen_toks = out_ids[bi, prompt_len:]
                # Count tokens up to EOS
                eos_pos = (gen_toks == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                eff_len = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen_toks.numel())
                gen_lengths.append(eff_len)
                pred_text = tokenizer.decode(gen_toks, skip_special_tokens=True)
                if domain == "D1_math":
                    v = verify_gsm8k(pred_text, it["answer"])
                else:
                    v = verify_mbpp(pred_text, it["test_imports"], it["test_list"])
                correct_vec.append(v)
    finally:
        tokenizer.padding_side = prev_padding_side

    acc_pct = 100.0 * sum(correct_vec) / max(1, len(correct_vec))
    return {
        "acc_pct": round(acc_pct, 4),
        "correct_vec": correct_vec,
        "n": len(correct_vec),
        "mean_gen_tokens": round(float(np.mean(gen_lengths)), 2) if gen_lengths else 0.0,
        "max_new_tokens": max_new,
    }


def paired_bootstrap_ci95(
    b0_vec: List[int],
    b3a_seed_vecs: List[List[int]],
    n_resamples: int = 10000,
    seed: int = BOOT_SEED,
) -> Dict[str, float]:
    """
    Frozen G1 paired bootstrap over N=200 unique held-out item 3-seed mean differences d_bar_j
    (PREREGISTRO_v0min.md §4 G1, CC3.4 — NEVER pseudo-replicates 600 (seed, item) rows).
    """
    b0 = np.asarray(b0_vec, dtype=np.float64)
    b3a = np.asarray(b3a_seed_vecs, dtype=np.float64)  # shape (n_seeds, N)
    assert b3a.shape[1] == b0.shape[0]
    d_bar = b3a.mean(axis=0) - b0  # shape (N,), values in [-1, 1]
    n_items = d_bar.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_resamples, n_items))
    boot_means = d_bar[idx].mean(axis=1) * 100.0  # in percentage points
    point_est = float(d_bar.mean() * 100.0)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_items": int(n_items),
        "n_seeds": int(b3a.shape[0]),
        "n_resamples": int(n_resamples),
        "delta_acc_pts": round(point_est, 4),
        "ci95_low_pts": round(float(ci_lo), 4),
        "ci95_high_pts": round(float(ci_hi), 4),
        "ci95_gt_0": bool(ci_lo > 0.0),
    }
