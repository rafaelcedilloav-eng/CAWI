<p align="center">
  <img alt="CAWI" src="./banner.png" width="100%">
</p>

<h1 align="center">CAWI — Continuous Asynchronous Weight Integration</h1>

<p align="center">
  <em>Can a language model keep learning while it serves, without pausing inference and without forgetting?</em><br>
  A preregistered falsification study. Every result, good or bad, is kept in this repository.
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25214901"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25214901.svg"></a>
  <a href="./LICENSE"><img alt="Code: Apache-2.0" src="https://img.shields.io/badge/code-Apache--2.0-blue.svg"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img alt="Text: CC BY 4.0" src="https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg"></a>
  <img alt="Preregistered" src="https://img.shields.io/badge/study-preregistered-6f42c1.svg">
  <img alt="Status: v0.2 falsified, v0.3 in design" src="https://img.shields.io/badge/status-v0.2%20falsified%20%C2%B7%20v0.3%20in%20design-orange.svg">
</p>

---

## Preprint

> **Rafael Cedillo.** *CAWI: Continuous Asynchronous Weight Integration for Online Autoregressive LLM Serving — A Preregistered Falsification Study.* Preprint v1, Zenodo, 14 December 2026. [doi:10.5281/zenodo.25214901](https://doi.org/10.5281/zenodo.25214901)

The PDF is also in this repository: [`paper/CAWI_preprint_v1.pdf`](paper/CAWI_preprint_v1.pdf) (SHA-256 `b30da4208d6f1722…`, identical to the Zenodo file).

## Status at a glance

| | v0.1 | v0.2 |
|---|---|---|
| Hardware | CPU, Intel Core i5-12600T | GPU, AMD Radeon RX 6650 XT; latency on AMD Ryzen 7 5700X |
| Verdict | **Falsified** (G1, G4, G5; diagnostic G6) | **Falsified** (G1, G5) |
| What held | forgetting, drift, numerics | forgetting, drift, numerics, corruption shock, backpressure |

The headline result is **negative**: in two successive preregistered runs, CAWI did not learn enough (G1), and the integrator running next to inference slowed the latency tail far beyond the limit (G5). The safety side, however, held cleanly in v0.2. Both results are reported exactly as sealed, with no threshold moved after the fact.

## The idea

A model that keeps learning while it serves. A separate asynchronous pipeline runs next to the live model:

1. it watches the model's outputs and picks the parameters that matter (sparse selection);
2. it computes small low-rank updates, without a full-gradient pass in the serving path;
3. it integrates them into the live weights with a very small step (`W += α·ΔW`), through an FP32 master copy and stochastic rounding;
4. it validates each update before committing it, and rolls back automatically if quality drops.

The preprint frames this as five coupled mechanisms: **P1** learning without pausing inference · **P2** FP32 master accumulation with unbiased BF16 stochastic rounding · **P3** gated pre-commit validation and post-publication rollback · **P4** version-consistent KV-cache semantics · **P5** backpressure under a shared memory budget.

## Results

Model `Qwen/Qwen2.5-0.5B-Instruct`; a two-domain stream (GSM8K, then sanitized MBPP) with an injected corruption shock at `t = 90`; MMLU-Pro for retention; 3 seeds (101, 202, 303). Thresholds and interpretation branches were frozen before each run.

| Gate | What it asks | v0.1 | v0.2 |
|---|---|---|---|
| G0 | integrity | PASS | PASS (26/26 checks) |
| **G1** | in-domain gain ≥ +4.0 pts, CI above 0 | **FAIL** +2.17 [+0.50, +4.33] | **FAIL** +3.00 [−0.33, +6.33] |
| G2 | bounded forgetting | PASS | PASS (BWT +1.00; general −1.00 [−3.00, 0.00]) |
| G3 | drift (canary KL) | PASS | PASS (mean 0.00873 nats, ~12× below naive BF16) |
| G4 | no weight sticking | **FAIL** (6.1e-05, FP32 half-ulp absorption against a literal 0 %) | PASS (0 of 38 614 848 coordinates) |
| **G5** | serving latency, ΔTPOT p99 ≤ +8 % | **FAIL** +49.7 % (loaded host) | **FAIL** +42.64 % (idle host, 64/64 clean sessions) |
| G6 | corruption shock (diagnostic in v0.1) | **FAIL** (committed in 3/3 seeds) | PASS (content gate discarded all 96 corrupted items, 3/3 seeds) |
| G7 | backpressure | PASS | PASS |

**v0.2 against its baselines** (mean of 3 seeds):

| Baseline | Δ domain vs B0 | BWT D1 | Δ general [CI95] | Canary KL |
|---|---:|---:|---|---:|
| B1 naive BF16 round-to-nearest | +4.00 | −10.67 | −2.33 [−6.33, +1.33] | 0.10842 |
| B2 synchronous dense, stochastic rounding | +5.33 | +1.33 | −2.33 [−5.33, 0.00] | 0.02400 |
| **B3a CAWI** | **+3.00** | +1.00 | −1.00 [−3.00, 0.00] | **0.00873** |
| B3a without Fisher masking | +3.33 | +2.00 | −1.33 [−3.67, 0.00] | 0.00996 |

A preregistered ablation found no effect of Fisher masking distinguishable from zero: Δ(B3a − no-Fisher) = −0.33 pts, CI95 [−2.0, +1.5].

Gate-by-gate readings: [`experiments/v0_1_minimal/NOTES.md`](experiments/v0_1_minimal/NOTES.md) (v0.1) and [`docs/v0_2/RESULTADO_v0_2.md`](docs/v0_2/RESULTADO_v0_2.md) (v0.2, Spanish).

## What comes next: v0.3

The sealed G5 branch requires a different serving architecture, not a looser threshold. Since the preprint, we have run **exploratory, non-preregistered** latency diagnostics on the same Ryzen 7 5700X, monitoring L3 occupancy and memory traffic per process group (Linux `resctrl`):

- partitioning the L3 cache between inference and the integrator (CAT) gave the cache back to inference but **did not** reduce the latency penalty;
- throttling the integrator's memory bandwidth (AMD MBA) **did** bring the p99 penalty within the +8 % limit, at a lower but still useful update rate.

Our current reading is that the interference is DRAM bandwidth contention, not cache capacity. These were single runs per condition; a randomized dose sweep with repetitions is running now. v0.3 will be designed around that result, **preregistered before any confirmatory run**, and reported in a v2 of the preprint whatever the outcome.

## Provenance

The concept was first written down on **17 June 2026** as §7, §9 and §11 of a larger architecture document for an orchestration system called QUASAR. That document is kept here **unmodified**:

| File | SHA-256 | Last modified |
|---|---|---|
| `original/QUASAR_arquitectura_v2.md` (Spanish) | `9cb9b5337205fcdf25b06430ac370160f5f3fb25f2d34bf51a40509122678166` | 2026-06-17 02:41 (UTC−6) |

The file's modification time is local evidence only. This repository records the text and its hash publicly as of its first commit. Corrections to the original design go in new documents; the original is never edited.

## Known problems with the original design

We stated these up front, before any experiment:

1. **The step size does not fit the number format.** The original integrates `α ≈ 1e-7` updates in BF16. Near a weight of 0.01, half a BF16 unit in the last place is about 3.05e-5, so the update rounds away to nothing. *Addressed in v0.1 with an FP32 master copy and stochastic rounding; G4 confirmed it in v0.2.*
2. **"Forgetting disappears mathematically" is a claim, not a result.** A small step and low-rank updates reduce interference but do not rule it out. *Measured against baselines in G2; forgetting stayed bounded in both runs.*
3. **The stack is ambitious.** The original combines BitNet, Jamba or RWKV, SLIDE, GaLore and Meta-Generation LoRA. *The experiments test the core mechanism alone, on a small model.*

## Related work

These works share part of the idea; CAWI is measured against them and distinguished from them. The preprint carries the full, verified reference list.

- **LOCAL**: *Enabling Learning On-device Contiguously for Agent LLMs* (arXiv:2608.15241, Aug 2026). A single-GPU runtime that adapts from interactions without pausing inference, with versioned KV-cache management.
- **aTTT**: *No Time Like the Present: Agentic Test-Time Training for LLM Agents* (arXiv:2607.03441, Jul 2026). Continuous test-time training during multi-turn agent episodes.
- **CacheReforge** (arXiv:2609.30884, Sep 2026): bounded recovery of stale KV caches when adapters change.
- **bf16 rounding discards RL updates** (arXiv:2610.41073, Oct 2026): BF16 rounding silently drops small updates, with an unbiased fix. Same problem as known issue 1.
- **MinT** (arXiv:2605.13779, May 2026): rollback at the adapter-revision level.
- **SGAC** (arXiv:2611.10991, Nov 2026): sensitivity-gated accumulators for on-device learning with low-bit weights.
- **Weight averaging and merging:** Model Soups (arXiv:2203.05482), WiSE-FT (arXiv:2109.01903), WARP (arXiv:2406.16768).
- **Asynchronous RL with in-flight weight updates:** PipelineRL (arXiv:2509.19128), AReaL (arXiv:2505.24298).
- **Continual learning and forgetting:** RL's Razor (arXiv:2509.04259), Sparse Memory Finetuning (arXiv:2510.15103).
- **Low-rank training and sparse selection:** GaLore, SLIDE.

An independent review found no single work that combines all five pieces. Each piece is published separately, so any claim of novelty is about the integrated system, not about any one component.

## Repository layout

| Path | What it is |
|---|---|
| `paper/` | The preprint (v1), as published on Zenodo |
| `original/` | The 17-June-2026 design, unmodified |
| `docs/v0_1/` | Corrected specification, frozen preregistration, reviewer conditions and the v0→v0.1 diff |
| `experiments/v0_1_minimal/` | v0.1: exact code, results, per-seed checkpoints, deviation log and gate-by-gate notes |
| `docs/v0_2/` | v0.2: design, frozen preregistration, sealed calibration rule, analysis addendum and result |
| `docs/v0_2/confirmatoria/` | v0.2 raw results, run logs, dry runs, the G5 latency run, and the discarded first G5 attempt |
| `ops/` | The launcher used for the v0.2 confirmatory run |

Preregistrations, reports and run logs are in Spanish and kept byte-for-byte as frozen, which is why they still contain the lab machines' paths.

## Verify it yourself

Every frozen artifact is hashed. From the repository root:

```bash
sha256sum -c SHA256SUMS
```

The preregistration hashes are also recorded inside the result files (`metadata.prereg_sha256`), and the code hashes in `metadata.code_sha256`, so a result can be traced to the exact protocol and code that produced it.

## How to cite

```bibtex
@misc{cedillo2026cawi,
  author    = {Cedillo, Rafael},
  title     = {{CAWI}: Continuous Asynchronous Weight Integration for Online Autoregressive {LLM} Serving --- A Preregistered Falsification Study},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  note      = {Preprint v1},
  doi       = {10.5281/zenodo.25214901},
  url       = {https://doi.org/10.5281/zenodo.25214901}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

- **Code:** [Apache License 2.0](LICENSE).
- **Text, documentation and the preprint:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Author:** Rafael Cedillo · Independent Researcher · ORCID [0009-0005-1071-7595](https://orcid.org/0009-0005-1071-7595)
