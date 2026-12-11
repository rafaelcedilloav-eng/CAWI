# CAWI v0.1-minimal: result and audit notes

**Verdict: FALSIFIED.** Of the six primary gates (G0–G5), three failed: G1, G4 and G5. Both diagnostic gates were also run: G6 failed and G7 passed.

Every threshold was frozen in `docs/v0_1/PREREGISTRO_v0min.md` (sha256 `3d3f64bc…`) before Part C started. No threshold was changed after the results came in. These notes do not change the verdict. They explain what each failure means, so that v0.2 can be designed from it.

## Setup in one paragraph

- **Model and data.** The base model is `Qwen2.5-0.5B-Instruct`. It is adapted with one shared LoRA (rank 8, on 2 projections, 366,592 parameters).
  - The online stream is 120 tasks: 60 GSM8K tasks (D1), then 60 MBPP tasks (D2).
  - Held-out evaluation uses D1, D2 and MMLU-Pro (general knowledge).
  - Each condition ran 3 times, with seeds 101, 202 and 303.
- **Hardware.** Everything ran on CPU (Intel i5-12600T, 8 threads) in FP32, with each adapter export quantized bit-exactly to the BF16 grid. No GPU was used.
- **Baselines.**

| Code | Condition |
|---|---|
| B0 | Frozen base |
| B1 | Naive online, BF16 round-to-nearest |
| B2 | Synchronous dense, with stochastic rounding |
| B3a | CAWI v0.1-minimal |

## Gate by gate

| Gate | Frozen criterion | Measured | Verdict |
|---|---|---|---|
| G0 | Integrity, disjoint splits, verifiers, post-AdamW mask, SR | 15/15 checks | PASS |
| G1 | ΔAcc_dom (B3a − B0) ≥ +4.0 pts **and** CI95 > 0 | +2.17 pts, CI95 [+0.50, +4.33] | **FAIL** |
| G2 | BWT_D1 ≥ −1.5 and ΔAcc_gen ≥ −1.5 | +1.33 / +0.00 | PASS |
| G3 | Forward-KL on canary ≤ 0.08 nats | mean 0.00043, max 0.00049 | PASS |
| G4 | Master sticking = 0 % and SR 3σ bound | see below | **FAIL** |
| G5 | ΔTPOT p99 (B3a vs B0) ≤ +8 % with real overlap | +49.71 % (ext_contam=True) | **FAIL** |
| G6 (diag.) | Corruption shock at t=90 rejected or rolled back | COMMITTED in 3/3 seeds | **FAIL** |
| G7 (diag.) | Backpressure pauses and resumes | 0 steps paused, 2 after resume | PASS |

### G1: real but small gain
- B3a improves in-domain accuracy by +2.17 pts. The confidence interval excludes zero, so the effect is real. It falls short of the +4.0 pts that were preregistered.
- **Comparison with B1.** B1 (naive) gains far more in-domain (+10.33 pts). It also pays in forgetting:
  - general accuracy drops −2.33 pts;
  - canary KL is 0.056, about 130 times that of B3a.
- **What the data says.** CAWI's safety machinery kept the model nearly untouched (KL 0.0004), and it also kept it from learning much. The step size and gating are too conservative for this budget of 120 tasks.

### G4: the verdict is correct, but the report table hides why
- `run_cawi_v0min.py:1009` passes G4 only when **both** of these hold:
  - (a) the controlled audit passes;
  - (b) the **maximum master-sticking fraction in the B3a stream** is exactly 0.
- (a) passed: RTN sticking 100 %, master sticking 0 %, SR error 2.46e-08 ≤ 6.05e-07.
- (b) failed: the maximum master-sticking fraction is **6.1e-05** (0.0061 %; the report rounds it to "0.01 %").
  - The cause is FP32 itself. A few Adam updates are smaller than half an FP32 ulp of their weight, so they are absorbed.
  - This is not the BF16 sticking that CAWI is designed to fix. B1, which has no FP32 master, sticks at 26.5 %.
- **Two problems with how this is reported and specified:**
  - The G4 `detail` string in the gate table shows only the numbers from (a). It reads like a pass that was marked as a fail.
  - The preregistration text for (b) says "verify 0 % increment loss in the FP32 master". It is ambiguous whether (b) is part of the gate.
- **Effect on the verdict.** G4 stays FAIL for v0.1, as the code decided. Even if it were a pass, G1 and G5 would still falsify v0.1.
- **For v0.2:** define the stream tolerance relative to FP32 ulp, not as a literal 0 %. Make the report print both parts of the gate.

### G5: latency was measured on a loaded machine
- p99 TPOT rose from 158.89 ms (B0) to 237.87 ms (B3a), which is +49.71 %.
- Both runs were flagged `external_load_contaminated=True`. At the start of B0 the load average was 9.35 / 11.43 / 11.88 on an 8-thread allocation, because other long jobs were sharing the host.
- The anti-vacuity condition was met: 59 LoRA steps and 15 RCU commits happened inside the foreground window.
- **What can be concluded.** On a saturated 8-thread CPU, running the integrator next to serving is not free. The size of the cost cannot be separated from the external load.
- **For v0.2:** repeat G5 on an idle host. Refuse to start if the load average is above a preregistered limit.

### G6: the drift gate cannot see a small poisoning burst
- At t=90, 8 corrupted items were injected.
- The resulting update was tiny:
  - Frobenius norm 0.063, against ε_total 0.5;
  - canary KL 0.00023 nats, against a threshold of 0.08;
  - Page-Hinkley statistic 0.
- Every check passed, so the update was committed in all 3 seeds.
- The gate measures drift of the output distribution. A small, wrong update produces almost no drift, so the gate is blind to it. The update was not caught by mistake: the gate was never built to see it.
- **For v0.2:** add a content-level check before commit. For example:
  - loss or accuracy change on a small verified probe of the current domain;
  - re-running the verifiers on the items in the commit window.

## Deviations from the preregistration

The deviation log is in `deviations/`. No threshold was touched.

1. **`adapter_total_fro_norm` bug** (2026-12-10 03:15Z).
   - The old norm counted the Kaiming-initialized A matrices, so it was about 6.1 at initialization. This made 17/17 B3a commits fail in the first seed.
   - It was fixed to ‖ΔW‖_F. The affected run is archived as `deviations/ckpt_B3a_seed101.bug_norm_bak` and excluded from the results.
   - All adaptive runs used the fixed version.
2. **Host interruption** (06:38Z): automatic OS updates killed the session.
   - B3a seed 202 was rerun from t=0.
   - Earlier checkpoints were verified by hash before resuming.
   - No partial metrics were reused.
3. **B1 training-path bug** (19:26Z, fixed 19:39Z).
   - B1's training forward had no parameters in the graph.
   - The fix touches only branches that B1 runs. The previous file is kept as `deviations/run_cawi_v0min.py.pre_b1fix_175c7df9`.
   - B2 and B3a ran with `175c7df9`; B1 ran with `31b91c32`.
   - This fix was applied by the orchestrator while the original author was out of quota.
   - It was independently reviewed on 2026-12-11; see `deviations/revision_b1fix/revision_b1fix.md`.
     - B2 and B3a are unaffected: they were checkpointed before the fix and see the same values.
     - B1 matches its preregistered definition.
     - Caveats: the review was done by code reading and stubbed traces, not by re-running. In B1's first step the FP32-initialized A matrix is not yet BF16-rounded, which is probably negligible.

Note: `metadata.ts_start_utc` in the results file (19:40Z) is the start of the last resume (B1 only), not the start of the experiment. The run log begins at 2026-12-09 23:52Z (Stage 0 was later re-verified at 2026-12-10 03:16Z after the norm fix) and the last checkpoint closed at 2026-12-11 00:40Z.

## Hashes

The SHA-256 of every file is in `/SHA256SUMS` at the repo root. The code hashes match the ones recorded inside `results/resultados_v0min.json` (`metadata.code_sha256`).
