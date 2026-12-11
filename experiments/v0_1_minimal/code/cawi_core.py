#!/usr/bin/env python3
"""
CAWI v0.1-Minimal Core PyTorch CPU Engine:
- Exact sign-magnitude bit-level unbiased BF16 stochastic rounding (CAWI_v0.md §3.4, CC2.3)
- LoRA adapters on last K=2 blocks (layers [22, 23], 7 projections, r=8, 366,592 params)
  with Fair Cast BF16-served forward pass (straight-through to FP32 master)
- Post-AdamW masked optimizer with per-coordinate step counter (CC2.1 + Carbon note #1),
  freezing theta, m, v, step, and weight_decay on inactive channels (M == 0),
  followed by Frobenius trust-region clipping on delta_raw
- Contrastive Anchor-Fisher top-k selector computed on frozen base weights W_p (non-degenerate at B=0)
- Recursive running-mean Page-Hinkley + Forward-KL rollback guard (CAWI_v0.md §3.7)
- Explicit P5 Memory Backpressure controller (G7, Carbon note #2)
"""
import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS = ("gate_proj", "up_proj", "down_proj")


def sr_fp32_to_bf16(tensor_fp32: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Exact sign-magnitude bit-level unbiased stochastic rounding from FP32 to BF16 (CAWI_v0.md §3.4, CC2.3).
    Prevents bit-30 -> bit-31 sign overflow for extreme negative floats near -FLT_MAX.
    """
    assert tensor_fp32.dtype == torch.float32
    flat = tensor_fp32.detach().contiguous()
    bits = flat.view(torch.int32)
    # Extract sign bit and 31-bit magnitude using int64 to avoid signed int32 overflow edge cases
    bits_u = bits.to(torch.int64) & 0xFFFFFFFF
    sign = bits_u & 0x80000000
    mag = bits_u & 0x7FFFFFFF
    rand16 = torch.randint(0, 65536, size=flat.shape, dtype=torch.int64, generator=gen)
    # Clamp zero, max-finite BF16 (0x7F7F0000), Inf, and NaN
    clamp_mask = (mag == 0) | (mag >= 0x7F7F0000)
    mag_round = torch.where(clamp_mask, mag & 0xFFFF0000, (mag + rand16) & 0xFFFF0000)
    out_u = sign | mag_round
    # Reinterpret uint32 bit pattern as int32 -> float32 -> bfloat16 (exact bit-preserving)
    out_i32 = torch.where(out_u >= 0x80000000, out_u - 0x100000000, out_u).to(torch.int32)
    return out_i32.view(torch.float32).to(torch.bfloat16)


def rtn_fp32_to_bf16(tensor_fp32: torch.Tensor) -> torch.Tensor:
    """Standard IEEE-754 BF16 round-to-nearest cast."""
    return tensor_fp32.detach().to(torch.bfloat16)


def bf16_ulp(tensor_fp32: torch.Tensor) -> torch.Tensor:
    """Exact local IEEE-754 BF16 ULP for finite non-zero FP32 magnitudes."""
    mag = tensor_fp32.detach().abs()
    # For normal BF16 values (|x| >= 2^-126), exponent e = floor(log2(|x|)), ulp = 2^(e - 7)
    exp = torch.floor(torch.log2(torch.clamp(mag, min=2.0 ** -126)))
    return torch.pow(2.0, exp - 7.0)


class LoRALinearRCU(nn.Module):
    """
    Frozen base Linear + rank-r FP32 master LoRA (A, B) with explicit BF16-quantized served slot
    (stored in lossless FP32 container for native AVX2 CPU matmuls).
    Implements Fair Cast (arXiv:2610.41073): forward pass evaluates on the served BF16 copy with
    straight-through gradients to FP32 master parameters.
    """

    def __init__(self, base_linear: nn.Linear, name: str, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.proj_name = name
        d_out, d_in = base_linear.weight.shape
        self.d_out = d_out
        self.d_in = d_in
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, d_in, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Served BF16-quantized copy (lossless FP32 container: low 16 mantissa bits == 0)
        self.register_buffer("served_A", self.lora_A.detach().to(torch.bfloat16).to(torch.float32))
        self.register_buffer("served_B", self.lora_B.detach().to(torch.bfloat16).to(torch.float32))
        self.use_served_ste = True  # Fair Cast STE during training; pure served during eval

    @torch.no_grad()
    def sync_served_from_master(self, mode: str = "sr", gen: Optional[torch.Generator] = None) -> None:
        if mode == "sr":
            self.served_A.copy_(sr_fp32_to_bf16(self.lora_A, gen=gen).to(torch.float32))
            self.served_B.copy_(sr_fp32_to_bf16(self.lora_B, gen=gen).to(torch.float32))
        elif mode == "rtn":
            self.served_A.copy_(rtn_fp32_to_bf16(self.lora_A).to(torch.float32))
            self.served_B.copy_(rtn_fp32_to_bf16(self.lora_B).to(torch.float32))
        else:
            raise ValueError(f"Unknown quantization mode: {mode}")

    @torch.no_grad()
    def load_served_slot(self, a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> None:
        self.served_A.copy_(a_bf16.to(torch.float32))
        self.served_B.copy_(b_bf16.to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.training and self.use_served_ste:
            # Forward uses exact BF16-quantized served weights; backward passes straight through to FP32 master
            a_eff = self.served_A + (self.lora_A - self.lora_A.detach())
            b_eff = self.served_B + (self.lora_B - self.lora_B.detach())
        else:
            a_eff = self.served_A
            b_eff = self.served_B
        delta = F.linear(F.linear(x, a_eff), b_eff) * self.scale
        return out + delta


def attach_cawi_lora(
    model: nn.Module, k_blocks: int = 2, r: int = 8, alpha: float = 16.0, seed: int = 101
) -> Tuple[List[int], Dict[str, LoRALinearRCU]]:
    """Attach LoRALinearRCU to all 7 projections of the last k_blocks layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    layers = model.model.layers
    target_indices = list(range(len(layers) - k_blocks, len(layers)))
    wrappers: Dict[str, LoRALinearRCU] = {}
    for idx in target_indices:
        blk = layers[idx]
        for pname in ATTN_PROJS:
            full_name = f"layers.{idx}.self_attn.{pname}"
            w = LoRALinearRCU(getattr(blk.self_attn, pname), name=full_name, r=r, alpha=alpha)
            setattr(blk.self_attn, pname, w)
            wrappers[full_name] = w
        for pname in MLP_PROJS:
            full_name = f"layers.{idx}.mlp.{pname}"
            w = LoRALinearRCU(getattr(blk.mlp, pname), name=full_name, r=r, alpha=alpha)
            setattr(blk.mlp, pname, w)
            wrappers[full_name] = w
    return target_indices, wrappers


def detach_cawi_lora(model: nn.Module, wrappers: Dict[str, LoRALinearRCU]) -> None:
    """Restore original frozen base Linear modules (for clean B0 or baseline resets)."""
    layers = model.model.layers
    for full_name, w in wrappers.items():
        parts = full_name.split(".")
        idx = int(parts[1])
        sub = parts[2]
        pname = parts[3]
        setattr(getattr(layers[idx], sub), pname, w.base)


class PostAdamWMaskedOptimizer:
    """
    Explicit FP32 AdamW with per-coordinate step counter (Carbon v0.1 non-blocking note #1)
    and strictly post-AdamW masking (CC2.1):
    - Masked coordinates (M == 0) undergo ZERO parameter update, ZERO weight decay,
      ZERO moment (m, v) update, and ZERO step increment.
    - Effective masked displacement delta_raw is projected onto Frobenius ball ||delta_eff||_F <= eps_step.
    """

    def __init__(
        self,
        wrappers: Dict[str, LoRALinearRCU],
        lr: float = 1.5e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        eps_step: Optional[float] = 5e-3,
    ):
        self.wrappers = wrappers
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.eps_step = eps_step
        self.state: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, w in wrappers.items():
            for kind, p in (("A", w.lora_A), ("B", w.lora_B)):
                key = f"{name}.{kind}"
                self.state[key] = {
                    "m": torch.zeros_like(p, dtype=torch.float32),
                    "v": torch.zeros_like(p, dtype=torch.float32),
                    "step": torch.zeros_like(p, dtype=torch.int64),
                }

    def zero_grad(self) -> None:
        for w in self.wrappers.values():
            w.lora_A.grad = None
            w.lora_B.grad = None

    def reset_moments(self) -> None:
        for st in self.state.values():
            st["m"].zero_()
            st["v"].zero_()
            st["step"].zero_()

    def snapshot(self) -> Dict[str, Dict[str, torch.Tensor]]:
        snap: Dict[str, Dict[str, torch.Tensor]] = {"params": {}, "served": {}, "opt": {}}
        for name, w in self.wrappers.items():
            snap["params"][f"{name}.A"] = w.lora_A.detach().clone()
            snap["params"][f"{name}.B"] = w.lora_B.detach().clone()
            snap["served"][f"{name}.A"] = w.served_A.detach().clone()
            snap["served"][f"{name}.B"] = w.served_B.detach().clone()
        for key, st in self.state.items():
            snap["opt"][key] = {k: v.clone() for k, v in st.items()}
        return snap

    @torch.no_grad()
    def restore(self, snap: Dict[str, Dict[str, torch.Tensor]]) -> None:
        for name, w in self.wrappers.items():
            w.lora_A.copy_(snap["params"][f"{name}.A"])
            w.lora_B.copy_(snap["params"][f"{name}.B"])
            w.served_A.copy_(snap["served"][f"{name}.A"])
            w.served_B.copy_(snap["served"][f"{name}.B"])
        for key, st in self.state.items():
            for k in ("m", "v", "step"):
                st[k].copy_(snap["opt"][key][k])

    @torch.no_grad()
    def step(
        self,
        channel_masks: Optional[Dict[str, torch.Tensor]] = None,
        rtn_direct_no_master: bool = False,
    ) -> Dict[str, float]:
        """
        Execute one masked Post-AdamW step.
        channel_masks[proj_name] is a 1D float32 {0.0, 1.0} mask of shape [d_out] for B_p rows
        (A_p remains dense M_A == 1). If channel_masks is None, all coordinates are active (dense).
        If rtn_direct_no_master=True (Baseline B1), quantizes weights directly to BF16-RTN in-place
        after applying the update (no persistent FP32 master).
        """
        raw_deltas: Dict[str, Tuple[nn.Parameter, torch.Tensor, torch.Tensor]] = {}
        sq_norm = 0.0
        active_coords = 0
        total_coords = 0

        for name, w in self.wrappers.items():
            for kind, p in (("A", w.lora_A), ("B", w.lora_B)):
                key = f"{name}.{kind}"
                total_coords += p.numel()
                g = p.grad
                if g is None:
                    continue
                if kind == "B" and channel_masks is not None and name in channel_masks:
                    mask = channel_masks[name].view(-1, 1).expand_as(p)
                else:
                    mask = torch.ones_like(p)
                active_bool = mask > 0.5
                active_coords += int(active_bool.sum().item())

                st = self.state[key]
                step_new = torch.where(active_bool, st["step"] + 1, st["step"])
                m_new = torch.where(active_bool, self.beta1 * st["m"] + (1.0 - self.beta1) * g, st["m"])
                v_new = torch.where(active_bool, self.beta2 * st["v"] + (1.0 - self.beta2) * (g * g), st["v"])

                # Per-coordinate bias correction (exact even when rows activate on different steps)
                step_safe = torch.clamp(step_new, min=1).to(torch.float32)
                bc1 = 1.0 - torch.pow(self.beta1, step_safe)
                bc2 = 1.0 - torch.pow(self.beta2, step_safe)
                m_hat = m_new / bc1
                v_hat = v_new / bc2

                # Post-AdamW displacement: zeroed strictly where active_bool is False (no wd, no momentum leak)
                adam_disp = -self.lr * (m_hat / (torch.sqrt(v_hat) + self.eps) + self.weight_decay * p.detach())
                delta_raw = torch.where(active_bool, adam_disp, torch.zeros_like(p))

                # Commit updated states ONLY on active coordinates (inactive stay bitwise identical)
                st["step"].copy_(step_new)
                st["m"].copy_(m_new)
                st["v"].copy_(v_new)

                sq_norm += float((delta_raw * delta_raw).sum().item())
                raw_deltas[key] = (p, delta_raw, active_bool)

        raw_fro = math.sqrt(sq_norm)
        if self.eps_step is not None and raw_fro > self.eps_step:
            clip_scale = self.eps_step / (raw_fro + 1e-12)
        else:
            clip_scale = 1.0

        sub_half_ulp_active = 0
        nonzero_active = 0
        master_stuck_active = 0

        for key, (p, delta_raw, active_bool) in raw_deltas.items():
            delta_eff = delta_raw * clip_scale
            prev = p.detach().clone()
            # Track how many active coordinates have |delta_eff| < 0.5 * ulp_BF16(prev)
            active_nz = active_bool & (delta_eff != 0.0)
            nz_cnt = int(active_nz.sum().item())
            nonzero_active += nz_cnt
            if nz_cnt > 0:
                half_ulp = 0.5 * bf16_ulp(prev)
                sub_half_ulp_active += int((active_nz & (delta_eff.abs() < half_ulp)).sum().item())
            p.add_(delta_eff)
            if rtn_direct_no_master:
                # Baseline B1: no FP32 master, write back via BF16 round-to-nearest directly
                p.copy_(rtn_fp32_to_bf16(p).to(torch.float32))
            if nz_cnt > 0:
                master_stuck_active += int((active_nz & (p.detach() == prev)).sum().item())

        return {
            "raw_fro": raw_fro,
            "eff_fro": raw_fro * clip_scale,
            "clip_scale": clip_scale,
            "active_coords": active_coords,
            "total_coords": total_coords,
            "nonzero_active": nonzero_active,
            "sub_half_ulp_frac": (sub_half_ulp_active / nonzero_active) if nonzero_active > 0 else 0.0,
            "master_stick_frac": (master_stuck_active / nonzero_active) if nonzero_active > 0 else 0.0,
        }


def adapter_total_fro_norm(wrappers: Dict[str, LoRALinearRCU], use_served: bool = True) -> float:
    """
    Exact Frobenius norm of the effective weight delta Delta_W = (alpha/r) * B @ A across all adapted projections,
    computed via the exact 8x8 Gram trace identity ||B A||_F^2 = tr((B^T B)(A A^T)) without materializing d_out x d_in.
    Equals 0.0 identically at initialization (B = 0).
    """
    sq = 0.0
    for w in wrappers.values():
        a = w.served_A if use_served else w.lora_A.detach()
        b = w.served_B if use_served else w.lora_B.detach()
        btb = b.t().matmul(b)  # (r, r)
        aat = a.matmul(a.t())  # (r, r)
        proj_sq = float((btb * aat).sum().item())
        sq += (w.scale * w.scale) * max(0.0, proj_sq)
    return math.sqrt(sq)


def adapter_is_finite(wrappers: Dict[str, LoRALinearRCU], use_served: bool = True) -> bool:
    for w in wrappers.values():
        a = w.served_A if use_served else w.lora_A.detach()
        b = w.served_B if use_served else w.lora_B.detach()
        if not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
            return False
    return True


class ContrastiveFisherSelector:
    """
    Computes static anchor empirical Fisher F_anchor^(0) on frozen base weights W_p (non-degenerate at B=0),
    then computes online contrastive channel sensitivity S_{p,c}^(t) = ||(g_W * W)_c||_2^2 / (F_anchor + lambda_F)
    and selects top-k fraction of output channels per projection (CAWI_v0.md §3.5).
    """

    def __init__(self, wrappers: Dict[str, LoRALinearRCU], top_k: float = 0.25, lambda_f: float = 1e-6):
        self.wrappers = wrappers
        self.top_k = top_k
        self.lambda_f = lambda_f
        self.anchor_fisher: Dict[str, torch.Tensor] = {}

    def compute_anchor_fisher(self, model: nn.Module, anchor_batches: List[Dict[str, torch.Tensor]]) -> Dict[str, int]:
        model.eval()
        acc: Dict[str, torch.Tensor] = {
            name: torch.zeros(w.d_out, dtype=torch.float32) for name, w in self.wrappers.items()
        }
        n_batches = max(1, len(anchor_batches))
        # Temporarily enable requires_grad on frozen base weights W_p ONLY for probe (never stepped!)
        for w in self.wrappers.values():
            w.base.weight.requires_grad_(True)
            w.base.weight.grad = None
        try:
            for batch in anchor_batches:
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_cache=False,
                )
                out.loss.backward()
                with torch.no_grad():
                    for name, w in self.wrappers.items():
                        g = w.base.weight.grad
                        if g is not None:
                            gw = g * w.base.weight.detach()
                            acc[name].add_((gw * gw).sum(dim=1))
                            w.base.weight.grad = None
        finally:
            for w in self.wrappers.values():
                w.base.weight.grad = None
                w.base.weight.requires_grad_(False)

        total_channels = 0
        for name, t in acc.items():
            self.anchor_fisher[name] = t / float(n_batches)
            total_channels += int(t.numel())
        return {"total_channels": total_channels, "bytes_fp32": total_channels * 4}

    def compute_channel_masks(self, model: nn.Module, probe_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        assert self.anchor_fisher, "compute_anchor_fisher must be called before compute_channel_masks"
        model.eval()
        for w in self.wrappers.values():
            w.base.weight.requires_grad_(True)
            w.base.weight.grad = None
            w.lora_A.grad = None
            w.lora_B.grad = None
        masks: Dict[str, torch.Tensor] = {}
        try:
            out = model(
                input_ids=probe_batch["input_ids"],
                attention_mask=probe_batch["attention_mask"],
                labels=probe_batch["labels"],
                use_cache=False,
            )
            out.loss.backward()
            with torch.no_grad():
                for name, w in self.wrappers.items():
                    g = w.base.weight.grad
                    if g is None:
                        masks[name] = torch.ones(w.d_out, dtype=torch.float32)
                        continue
                    gw = g * w.base.weight.detach()
                    dom_s = (gw * gw).sum(dim=1)
                    score = dom_s / (self.anchor_fisher[name] + self.lambda_f)
                    k_cnt = max(1, int(round(self.top_k * w.d_out)))
                    top_idx = torch.topk(score, k=k_cnt, largest=True, sorted=False).indices
                    m = torch.zeros(w.d_out, dtype=torch.float32)
                    m[top_idx] = 1.0
                    masks[name] = m
        finally:
            for w in self.wrappers.values():
                w.base.weight.grad = None
                w.base.weight.requires_grad_(False)
                w.lora_A.grad = None
                w.lora_B.grad = None
        return masks


class PageHinkleyGuard:
    """
    Exact recursive running-mean Page-Hinkley sequential drift detector (CAWI_v0.md §3.7):
      e_bar_t = (1/t) * sum_{i=1}^t e_i
      U_t = U_{t-1} + (e_t - e_bar_t - delta_PH)
      m_t = min(m_{t-1}, U_t)
      trigger iff (U_t - m_t) > lambda_PH  OR  kl_canary > tau_kl
    """

    def __init__(self, delta_ph: float = 0.005, lambda_ph: float = 0.04, omega_h: float = 0.25, tau_kl: float = 0.08):
        self.delta_ph = delta_ph
        self.lambda_ph = lambda_ph
        self.omega_h = omega_h
        self.tau_kl = tau_kl
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.e_sum = 0.0
        self.U = 0.0
        self.m_min = 0.0

    def update(self, kl_canary: float, entropy_now: float, entropy_base: float) -> Dict[str, float | bool]:
        e_t = kl_canary + self.omega_h * max(0.0, entropy_now - entropy_base)
        self.t += 1
        self.e_sum += e_t
        e_bar = self.e_sum / float(self.t)
        self.U = self.U + (e_t - e_bar - self.delta_ph)
        if self.U < self.m_min:
            self.m_min = self.U
        stat = self.U - self.m_min
        ph_alarm = stat > self.lambda_ph
        kl_alarm = kl_canary > self.tau_kl
        return {
            "e_t": e_t,
            "e_bar": e_bar,
            "U_t": self.U,
            "m_t": self.m_min,
            "ph_stat": stat,
            "ph_alarm": ph_alarm,
            "kl_alarm": kl_alarm,
            "trigger_rollback": bool(ph_alarm or kl_alarm),
        }


class MemoryBackpressureController:
    """
    Explicit P5 shared serving-training memory admission controller (CAWI_v0.md §3.8, G7):
    Pauses background gradient accumulation whenever:
      M_budget - (M_base + M_kv + M_lora_state) < M_train_act
    without evicting foreground KV cache; automatically resumes when headroom >= M_train_act.
    """

    def __init__(self, m_budget_bytes: int, m_base_bytes: int, m_lora_state_bytes: int, m_train_act_bytes: int):
        self.m_budget = int(m_budget_bytes)
        self.m_base = int(m_base_bytes)
        self.m_lora_state = int(m_lora_state_bytes)
        self.m_train_act = int(m_train_act_bytes)
        self.paused = False
        self.events: List[Dict[str, object]] = []

    def check_admission(self, m_kv_bytes: int, step_tag: str = "") -> bool:
        headroom = self.m_budget - (self.m_base + int(m_kv_bytes) + self.m_lora_state)
        admit = headroom >= self.m_train_act
        if not admit and not self.paused:
            self.paused = True
            self.events.append({
                "event": "backpressure_paused",
                "tag": step_tag,
                "m_kv_bytes": int(m_kv_bytes),
                "headroom_bytes": int(headroom),
                "required_bytes": self.m_train_act,
            })
        elif admit and self.paused:
            self.paused = False
            self.events.append({
                "event": "backpressure_resumed",
                "tag": step_tag,
                "m_kv_bytes": int(m_kv_bytes),
                "headroom_bytes": int(headroom),
                "required_bytes": self.m_train_act,
            })
        return admit


@torch.no_grad()
def compute_forward_kl_and_metrics(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    base_probs_cache: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, float], List[torch.Tensor]]:
    """
    Compute exact token-level Forward-KL D_KL(p_0 || p_cand) (RL's Razor direction, CAWI_v0.md §3.6),
    mean cross-entropy loss, and mean predictive entropy over a fixed tokenized probe/canary set.
    If base_probs_cache is None, computes and returns base probabilities p_0 (with KL = 0.0).
    """
    model.eval()
    total_kl = 0.0
    total_ce = 0.0
    total_ent = 0.0
    total_toks = 0
    probs_out: List[torch.Tensor] = []

    for idx, batch in enumerate(batches):
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        # Predict token t+1 from position t
        logits = out.logits[:, :-1, :].to(torch.float32)
        targets = batch["input_ids"][:, 1:]
        mask = batch["attention_mask"][:, 1:].to(torch.bool)

        log_p = F.log_softmax(logits, dim=-1)
        p = torch.exp(log_p)
        # Predictive entropy H(p) = -sum p log p
        ent = -(p * log_p).sum(dim=-1)
        # Next-token CE loss
        nll = F.nll_loss(
            log_p.reshape(-1, log_p.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)

        n_valid = int(mask.sum().item())
        total_toks += n_valid
        total_ce += float(nll[mask].sum().item())
        total_ent += float(ent[mask].sum().item())

        if base_probs_cache is None:
            # Store p_0 and log_p_0 compactly in float16/float32 only on masked valid tokens
            # Keep float32 for exact KL precision (16 prompts x 95 toks x 151936 vocab would be ~880MB;
            # instead store top-K? NO: compute exact KL! 16*95*151936*2 bytes in fp16 is 460MB — or better,
            # store p_0 per batch as float16 (~115MB per batch of 4, total ~460MB) OR recompute base logits?
            # Wait: let's store float16 log_p_0 (~440MB total for 16x95) — tiny vs 30 GiB RAM!)
            probs_out.append(log_p.to(torch.float16).cpu())
        else:
            log_p0 = base_probs_cache[idx].to(torch.float32)
            p0 = torch.exp(log_p0)
            # Forward KL: sum_v p_0(v) * (log p_0(v) - log p_cand(v))
            kl_tok = (p0 * (log_p0 - log_p)).sum(dim=-1)
            kl_tok = torch.clamp(kl_tok, min=0.0)
            total_kl += float(kl_tok[mask].sum().item())

    metrics = {
        "forward_kl_nats": (total_kl / total_toks) if (base_probs_cache is not None and total_toks > 0) else 0.0,
        "ce_loss_nats": (total_ce / total_toks) if total_toks > 0 else 0.0,
        "mean_entropy_nats": (total_ent / total_toks) if total_toks > 0 else 0.0,
        "num_tokens": total_toks,
    }
    return metrics, probs_out
