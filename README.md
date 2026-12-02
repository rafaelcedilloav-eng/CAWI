# CAWI — Continuous Asynchronous Weight Integration

**Status:** early design and research. Nothing here has been shown to work yet. Experiments come next, and every result, good or bad, will be published in this repo.

## The idea

A model that keeps learning while it serves, without pausing inference and without overwriting what it already knows.

The design runs a separate asynchronous pipeline next to the live model:

- it watches the model's outputs and picks the parameters that matter (sparse selection);
- it computes small low-rank updates (no full-gradient pass in the serving path);
- it integrates them into the live weights with a very small step (`W += α·ΔW`);
- it benchmarks continuously and rolls back automatically if quality drops.

There is also a lifecycle for skills: a skill starts as external code, becomes an adapter, and is finally integrated into the base weights through the same pipeline.

## Provenance

The concept was first written down on **17 June 2026** as §7, §9 and §11 of a larger architecture document for an orchestration system called QUASAR. That document is kept here **unmodified**:

| File | SHA-256 | Last modified |
|---|---|---|
| `original/QUASAR_arquitectura_v2.md` (Spanish) | `9cb9b5337205fcdf25b06430ac370160f5f3fb25f2d34bf51a40509122678166` | 2026-06-17 02:41 (UTC−6) |

The file's modification time is local evidence only. This repository records the text and its hash publicly as of its first commit. Corrections to the original design go in new documents; the original is never edited.

## Known problems with the original design

We are stating these up front:

1. **The step size does not fit the number format.** The original integrates `α ≈ 1e-7` updates in BF16. Near a weight of 0.01, half a BF16 unit in the last place is about 3.05e-5, so the update rounds away to nothing. Integration needs an FP32 master copy, stochastic rounding, or both.
2. **"Forgetting disappears mathematically" is a claim, not a result.** A small step size and low-rank updates reduce interference, but they do not rule it out. Forgetting has to be measured against baselines.
3. **The stack is ambitious.** The original combines BitNet, Jamba or RWKV, SLIDE, GaLore and Meta-Generation LoRA. The first experiments will test the core mechanism alone, on a small model.

## Related work

These works share part of the idea. CAWI must be measured against them and distinguished from them. The novelty review is still in progress.

- **LOCAL** — *Enabling Learning On-device Contiguously for Agent LLMs* (arXiv:2608.15241, Aug 2026). A single-GPU runtime that adapts from interactions without pausing inference, with versioned KV-cache management.
- **aTTT** — *No Time Like the Present: Agentic Test-Time Training for LLM Agents* (arXiv:2607.03441, Jul 2026). Continuous test-time training during multi-turn agent episodes.
- **CacheReforge** (arXiv:2609.30884, Sep 2026): bounded recovery of stale KV caches when adapters change.
- **bf16 rounding discards RL updates** (arXiv:2610.41073, Oct 2026): shows BF16 rounding silently drops small updates and proposes an unbiased fix. This is the same problem as known issue 1.
- **MinT** (arXiv:2605.13779, May 2026): rollback at the adapter-revision level.
- **SGAC** (arXiv:2611.10991, Nov 2026): sensitivity-gated accumulators for on-device learning with low-bit weights.

An independent review found no single work that combines all five pieces (learning while serving, sparse selection with asynchronous integration, correct numeric precision, rollback, and a KV-cache policy). Each piece, however, is published separately. Any claim of novelty is therefore about the integrated system, not about any one component.

- **Weight averaging and merging:** Model Soups (arXiv:2203.05482), WiSE-FT (arXiv:2109.01903), WARP (arXiv:2406.16768).
- **Asynchronous RL training with in-flight weight updates:** PipelineRL (arXiv:2509.19128), AReaL (arXiv:2505.24298).
- **Continual learning and forgetting:** RL's Razor (arXiv:2509.04259), Sparse Memory Finetuning (arXiv:2510.15103).
- **Low-rank training and sparse selection:** GaLore, SLIDE.

## Roadmap

1. `docs/CAWI_v0.md`: a mathematically sound version of the mechanism, with the known problems fixed.
2. A minimal experiment on a small open model: continuous integration against periodic fine-tuning and against no updates. It measures in-domain gain, forgetting on held-out tasks, and serving latency.
3. A write-up with whatever the results are.

## License

Text and documentation: CC BY 4.0. Code, when it exists: Apache-2.0.

Author: Rafael Cedillo.
