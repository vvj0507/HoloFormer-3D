"""
HoloFormer-3D: Physical 3D Optical Computing & Holographic Training Primitives.

Faithfully implements the physical constraints and boundaries analyzed in:
"从 GPU 矩阵乘加到光/全息张量计算：大模型训练的端到端边界分析" (paper-zh.docx)

Core Physics & Algorithmic Modules:
1. OpticalBlockFPNoise: Eq. (1) shot-noise + b-bit ENOB block-floating-point +
   forward/backward thermal drift mismatch (W_bwd != W_fwd^T, §5.1-§5.3).
2. Parseval2DFFT: Orthonormal 2D optical Fourier wavefront transform that spreads
   sparse channel activation outliers uniformly across spatial frequencies,
   crushing Peak-to-Average Power Ratio (Crest Factor) for 4-6 bit ENOB optics.
3. DualTimescaleOpticalLinear: Short-cascade N_tile x N_tile photonic tensor tiles
   (N_tile in [64, 256], §6.4 sweet spot) with Dual-Timescale "Sleep-Wake"
   Holographic Consolidation (static 3D volume bulk + fast 2D electronic boundary
   low-rank adapter + periodic coarse asymmetric PCM/hologram exposure).
4. Causal4fOpticalWaveMixer: Strictly causal 4f optical Fourier spectral convolution
   (zero-padded 2T FFT) with multi-mode damped optical resonator kernels and
   input/output EOM phase-amplitude gating (replaces dynamic QK^T / Softmax).
5. ReversibleOpticalChunk: True memory-saving reversible dual-polarization (TE/TM)
   optical residual block eliminating O(L) O-E-O HBM activation round-trips (§4.4, §6.5),
   with optional noisy optical inversion telemetry.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class OpticalPhysicsConfig:
    """Physical hardware parameters directly tied to paper-zh.docx (§5, §6, Appendix A)."""

    # Precision & shot noise (§5.1, Eq. 1)
    enable_optical_noise: bool = False
    enob_bits: float = 6.0              # Physical sweet spot: 4-6 bit ENOB
    block_fp_size: int = 64             # Block-floating-point group size (0 = naive per-tensor fixed point)
    include_poisson_shot: bool = True   # Signal-dependent shot noise (Eq. 1: m_out = 1.5 * 2^(2b))

    # Forward / backward non-reciprocity & thermal drift (§5.3)
    fwd_bwd_drift: float = 0.0          # Relative std of (W_bwd - W_fwd^T) / ||W_fwd||

    # 2D Spatial 4f Fourier Parseval outlier spreading (our architectural innovation)
    use_2d_fft_parseval: bool = True

    # Photonic tile geometry (§6.4 cascade window N in [100, 300])
    tile_size: int = 128
    unitary_reg_weight: float = 0.0     # Optional soft ||W^T W - I||^2 for single-unitary MZI (0.1 dB/stage)

    # Dual-Timescale Sleep-Wake Holographic Consolidation (§4.5, §6.4, §6.7)
    sleep_wake_mode: bool = False       # If True, bulk W_vol is static during Wake; only boundary (A,B) train
    frozen_bulk_only: bool = False      # If True, never consolidate (static optical reservoir + adapters)
    boundary_rank: int = 32             # Rank r of fast electronic 2D boundary adapter
    pcm_write_bits: float = 6.0         # Effective multi-level bit precision of PCM/hologram write
    pcm_write_asymmetry: float = 0.15   # Positive/negative write nonlinearity asymmetry (§4.5, §6.7)
    pcm_write_noise: float = 0.015      # Relative stochastic write error per exposure (<1.5%)

    # Reversible TE/TM optical coupling (§4.4, §6.5)
    reversible_chunk_size: int = 4      # Layers per reversible optical chunk (reduces O-E-O HBM traffic by Kx)
    reversible_noisy_inv: bool = False  # Simulate ENOB noise during backward optical inversion

    # --- HoloFormer-3D v2 Breakthrough Mechanisms ---
    # 1) Asymmetric Physics-Aware Training (PAT-Sleep-Wake): real 4-6 bit noisy + drifted optical forward,
    #    clean digital shadow adjoint backward (eliminates 16-layer backward gradient-noise explosion!)
    pat_asymmetric_backward: bool = False
    # 2) WDM Input-Selective 4f Optical Wave Mixer ("Optical Mamba"): M parallel passive multi-scale
    #    optical wavelength filter banks dynamically routed per token by lightweight electro-optic gates
    use_wdm_selective_4f: bool = False
    wdm_wavelengths: int = 4            # Number of WDM optical resonator wavelength channels M
    wdm_routing_groups: int = 8         # Multi-head wavelength routing groups G
    wdm_static_kernels: bool = True     # True = 100% passive frozen 4f/FBG filter banks (0 optical writes!)
    # 3) Error-Feedback Residual Retention Sleep-Wake 2.0 (EF-PAT): retains top-r truncated SVD of
    #    un-written PCM quantization error E = (W + BA) - Q_PCM(W + BA) in electronic adapters (for 4-bit PCM!)
    sleep_wake_error_feedback: bool = False
    sleep_wake_ef_damping: float = 1.0
    # 4) 220 nm SOI Real-Device Physics Co-Simulation (R14 GSST vs R15 Sb2Se3 + Thermal MRR Crosstalk):
    #    - soi_pcm_material: "none" (abstract PCM), "gsst" (5.43 dB c-state loss), or "sb2se3" (0.0036 dB)
    #    - soi_pcm_write_jitter: stochastic crystalline-fraction programming jitter sigma_c (0.008 = 0.8%)
    #    - soi_pcm_pat_lut: True = Physics-Aware LUT on measured complex-index curve; False = naive lossless cos(phi)
    #    - soi_wdm_crosstalk_temp_k: <0 disables; >=0 injects exact coupled-mode 4x4 SOI MRR crosstalk at delta_T (K)
    soi_pcm_material: str = "none"
    soi_pcm_write_jitter: float = 0.008
    soi_pcm_pat_lut: bool = True
    soi_wdm_crosstalk_temp_k: float = -1.0

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_crest_factor(x: torch.Tensor) -> float:
    """Peak-to-RMS (Crest Factor) along channel dim, averaged over batch & tokens."""
    with torch.no_grad():
        x_f = x.detach().float()
        rms = torch.sqrt(torch.mean(x_f * x_f, dim=-1) + 1e-12)
        peak = torch.amax(torch.abs(x_f), dim=-1)
        return float(torch.mean(peak / rms).item())


def _fused_quant_poisson_eager(
    blocks_2d: torch.Tensor, qmax: float, inv_qmax: float, base_sigma: float, eps: float
) -> torch.Tensor:
    scale = blocks_2d.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_q = torch.round((blocks_2d / scale) * qmax).clamp(-qmax, qmax) * inv_qmax
    sigma = base_sigma * torch.sqrt(0.4 + 0.6 * x_q.abs().clamp(min=0.05))
    x_noisy = (x_q + torch.randn_like(x_q) * sigma).clamp(-1.05, 1.05)
    return x_noisy * scale


def _fused_quant_det_eager(
    blocks_2d: torch.Tensor, qmax: float, inv_qmax: float, eps: float
) -> torch.Tensor:
    scale = blocks_2d.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_q = torch.round((blocks_2d / scale) * qmax).clamp(-qmax, qmax) * inv_qmax
    return x_q * scale


_COMPILED_QUANT_CACHE: Dict[str, object] = {"init": False, "poisson": None, "det": None}


def _get_fused_quant_fns(is_cuda: bool):
    """
    Lazily compiles the 2D single-signature quantization kernels on CUDA via TorchInductor,
    fusing all ~18 elementwise/reduction/RNG ops into ONE single-pass Triton kernel!
    Automatically falls back to eager on CPU or if HOLO_DISABLE_COMPILE=1.
    """
    if not is_cuda or os.environ.get("HOLO_DISABLE_COMPILE", "0") == "1":
        return _fused_quant_poisson_eager, _fused_quant_det_eager

    if not _COMPILED_QUANT_CACHE["init"]:
        _COMPILED_QUANT_CACHE["init"] = True
        try:
            _COMPILED_QUANT_CACHE["poisson"] = torch.compile(
                _fused_quant_poisson_eager, dynamic=True, fullgraph=True
            )
            _COMPILED_QUANT_CACHE["det"] = torch.compile(
                _fused_quant_det_eager, dynamic=True, fullgraph=True
            )
        except Exception:
            _COMPILED_QUANT_CACHE["poisson"] = _fused_quant_poisson_eager
            _COMPILED_QUANT_CACHE["det"] = _fused_quant_det_eager

    return _COMPILED_QUANT_CACHE["poisson"], _COMPILED_QUANT_CACHE["det"]


def _quantize_optical_core(
    x: torch.Tensor,
    enob_bits: float,
    block_size: int,
    include_poisson: bool,
) -> torch.Tensor:
    """
    Fast vectorized b-bit ENOB optical quantizer + Eq. (1) shot-noise simulator.
    Flattens all block-floating-point tensors into a uniform 2D shape (-1, block_size)
    so TorchInductor compiles ONE single fused Triton kernel across the entire model!
    """
    if enob_bits >= 16.0:
        return x

    orig_shape = x.shape
    orig_dtype = x.dtype
    work_dtype = orig_dtype if (orig_dtype in (torch.float32, torch.bfloat16) and enob_bits <= 8.0) else torch.float32
    xf = x if x.dtype == work_dtype else x.to(work_dtype)
    eps = 1e-6 if work_dtype != torch.float32 else 1e-8
    qmax = max(1.0, (2.0 ** (enob_bits - 1.0)) - 1.0)
    inv_qmax = 1.0 / qmax
    base_sigma = 1.0 / (math.sqrt(1.5) * (2.0 ** enob_bits))

    fn_poisson, fn_det = _get_fused_quant_fns(xf.is_cuda)

    if block_size > 0 and xf.shape[-1] >= block_size:
        d = xf.shape[-1]
        rem = d % block_size
        if rem != 0:
            xf = F.pad(xf, (0, block_size - rem))
        blocks_2d = xf.reshape(-1, block_size)
        if include_poisson:
            out_2d = fn_poisson(blocks_2d, qmax, inv_qmax, base_sigma, eps)
        else:
            out_2d = fn_det(blocks_2d, qmax, inv_qmax, eps)
        out = out_2d.reshape(*xf.shape)
    else:
        # Naive optical fixed-point (single dynamic range over last 2 dims -> flatten to 2D!)
        flat_size = xf.shape[-2] * xf.shape[-1] if xf.ndim >= 2 else xf.shape[-1]
        blocks_2d = xf.reshape(-1, flat_size)
        if include_poisson:
            out_2d = fn_poisson(blocks_2d, qmax, inv_qmax, base_sigma, eps)
        else:
            out_2d = fn_det(blocks_2d, qmax, inv_qmax, eps)
        out = out_2d.reshape(*xf.shape)

    if out.shape[-1] != orig_shape[-1]:
        out = out[..., : orig_shape[-1]]
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


class _OpticalNoiseSTE(torch.autograd.Function):
    """Straight-through estimator wrapper around _quantize_optical_core."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        enob_bits: float,
        block_size: int,
        include_poisson: bool,
    ) -> torch.Tensor:
        return _quantize_optical_core(x, enob_bits, block_size, include_poisson)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


def apply_optical_enob(
    x: torch.Tensor,
    cfg: OpticalPhysicsConfig,
    force_enable: bool = False,
) -> torch.Tensor:
    if not (cfg.enable_optical_noise or force_enable):
        return x
    return _OpticalNoiseSTE.apply(
        x,
        float(cfg.enob_bits),
        int(cfg.block_fp_size),
        bool(cfg.include_poisson_shot),
    )


class _DriftedOpticalMatmul(torch.autograd.Function):
    """
    Single-matrix linear optical propagation Y = X W^T with ENOB shot noise + thermal drift.
    Supports Asymmetric Physics-Aware Training (pat_asymmetric=True):
      - Forward: real drifted, b-bit Poisson shot-noise-limited optical hardware
      - Backward: clean digital shadow adjoint (eliminates multi-layer backward gradient-noise explosion)
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        enob_bits: float,
        block_size: int,
        include_poisson: bool,
        fwd_bwd_drift: float,
        pat_asymmetric: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.enob_bits = enob_bits
        ctx.block_size = block_size
        ctx.include_poisson = include_poisson
        ctx.fwd_bwd_drift = fwd_bwd_drift
        ctx.pat_asymmetric = pat_asymmetric

        wt = w if w.dtype == x.dtype else w.to(x.dtype)
        # In PAT mode, physical thermal drift acts directly on the forward photonic readout
        if pat_asymmetric and fwd_bwd_drift > 0.0:
            w_std = wt.detach().float().std().clamp(min=1e-6).to(wt.dtype)
            w_fwd = wt + torch.randn_like(wt) * (fwd_bwd_drift * w_std)
        else:
            w_fwd = wt
        xq = _quantize_optical_core(x, enob_bits, block_size, include_poisson) if enob_bits < 16.0 else x
        wq = _quantize_optical_core(w_fwd, enob_bits, block_size, False) if enob_bits < 16.0 else w_fwd
        y = F.linear(xq, wq)
        yq = _quantize_optical_core(y, enob_bits, block_size, include_poisson) if enob_bits < 16.0 else y
        return yq

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w = ctx.saved_tensors
        drift = ctx.fwd_bwd_drift
        enob = ctx.enob_bits
        bs = ctx.block_size
        pois = ctx.include_poisson
        pat = ctx.pat_asymmetric

        go = grad_output if grad_output.dtype == x.dtype else grad_output.to(x.dtype)
        wt = w if w.dtype == x.dtype else w.to(x.dtype)

        if pat:
            # Asymmetric PAT backward: clean high-precision digital shadow adjoint!
            grad_x = go.matmul(wt)
        else:
            if drift > 0.0:
                w_std = wt.detach().float().std().clamp(min=1e-6).to(wt.dtype)
                w_bwd = wt + torch.randn_like(wt) * (drift * w_std)
            else:
                w_bwd = wt

            if enob < 16.0:
                go_q = _quantize_optical_core(go, enob, bs, pois)
                wb_q = _quantize_optical_core(w_bwd, enob, bs, False)
                grad_x = _quantize_optical_core(go_q.matmul(wb_q), enob, bs, pois)
            else:
                grad_x = go.matmul(w_bwd)

        if ctx.needs_input_grad[1]:
            x_2d = x.reshape(-1, x.shape[-1])
            go_2d = go.reshape(-1, go.shape[-1])
            grad_w = go_2d.transpose(0, 1).matmul(x_2d).to(w.dtype)
        else:
            grad_w = None

        return grad_x.to(grad_output.dtype), grad_w, None, None, None, None, None


class _BatchedDriftedOpticalTileMM(torch.autograd.Function):
    """
    Fully Batched Photonic Tile Matrix Multiplication (replaces per-tile Python loop!):
      x_bt:    (n_blocks, M, N)  [already transposed & contiguous]
      w_tiles: (n_blocks, N, N)
      Returns: (n_blocks, M, N)  where Y[b] = X[b] @ W[b]^T under physical ENOB + shot noise + drift.

    Supports Asymmetric Physics-Aware Training (pat_asymmetric=True):
      - Forward: real drifted, b-bit Poisson shot-noise-limited optical tile propagation
      - Backward: clean high-precision digital shadow adjoint (zero 16-layer backward noise explosion!)
    """

    @staticmethod
    def forward(
        ctx,
        x_bt: torch.Tensor,
        w_tiles: torch.Tensor,
        enob_bits: float,
        block_size: int,
        include_poisson: bool,
        fwd_bwd_drift: float,
        pat_asymmetric: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_bt, w_tiles)
        ctx.enob_bits = enob_bits
        ctx.block_size = block_size
        ctx.include_poisson = include_poisson
        ctx.fwd_bwd_drift = fwd_bwd_drift
        ctx.pat_asymmetric = pat_asymmetric

        wt = w_tiles if w_tiles.dtype == x_bt.dtype else w_tiles.to(x_bt.dtype)
        # In PAT mode, apply per-tile physical thermal drift directly to the forward optical readout
        if pat_asymmetric and fwd_bwd_drift > 0.0:
            w_std = wt.detach().float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6).to(wt.dtype)
            w_fwd = wt + torch.randn_like(wt) * (fwd_bwd_drift * w_std)
        else:
            w_fwd = wt

        if enob_bits < 16.0:
            xq = _quantize_optical_core(x_bt, enob_bits, block_size, include_poisson)
            wq = _quantize_optical_core(w_fwd, enob_bits, block_size, False)
            y = torch.bmm(xq, wq.transpose(-1, -2))
            yq = _quantize_optical_core(y, enob_bits, block_size, include_poisson)
            return yq
        return torch.bmm(x_bt, w_fwd.transpose(-1, -2))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_bt, w_tiles = ctx.saved_tensors
        drift = ctx.fwd_bwd_drift
        enob = ctx.enob_bits
        bs = ctx.block_size
        pois = ctx.include_poisson
        pat = ctx.pat_asymmetric

        go = grad_output if grad_output.dtype == x_bt.dtype else grad_output.to(x_bt.dtype)
        wt = w_tiles if w_tiles.dtype == x_bt.dtype else w_tiles.to(x_bt.dtype)

        if pat:
            # Asymmetric PAT backward: clean digital shadow adjoint (zero backward shot noise/drift cascade!)
            grad_x = torch.bmm(go, wt)
        else:
            # Simulate reciprocal backward optical path with per-tile thermal drift (§5.3)
            if drift > 0.0:
                w_std = wt.detach().float().std(dim=(-2, -1), keepdim=True).clamp(min=1e-6).to(wt.dtype)
                w_bwd = wt + torch.randn_like(wt) * (drift * w_std)
            else:
                w_bwd = wt

            if enob < 16.0:
                go_q = _quantize_optical_core(go, enob, bs, pois)
                wb_q = _quantize_optical_core(w_bwd, enob, bs, False)
                grad_x = _quantize_optical_core(torch.bmm(go_q, wb_q), enob, bs, pois)
            else:
                grad_x = torch.bmm(go, w_bwd)

        if ctx.needs_input_grad[1]:
            grad_w = torch.bmm(go.transpose(-1, -2), x_bt).to(w_tiles.dtype)
        else:
            grad_w = None

        return grad_x.to(grad_output.dtype), grad_w, None, None, None, None, None


class Parseval2DFFT(nn.Module):
    """
    Orthonormal 2D Optical Fourier Wavefront Transform (4f Lens Stage).

    Reshapes a channel vector of size D into a 3D optical field (WDM_bands, H, W)
    and applies an exact orthonormal 2D Discrete Hartley Transform (real-valued,
    self-inverse, Parseval-exact: F = Re(FFT2) - Im(FFT2)).

    Optimization: Precomputes the exact real orthonormal (HW x HW) 2D-DHT matrix
    as a non-persistent buffer (100% checkpoint-compatible with older state_dicts!)
    so forward/backward runs as ONE native BF16 Tensor-Core GEMM instead of
    hundreds of FP32 complex fft2 kernel launches + dtype casts!
    """

    def __init__(self, dim: int, tile_size: int = 128):
        super().__init__()
        self.dim = dim
        hw = min(tile_size, dim)
        while dim % hw != 0 and hw > 1:
            hw //= 2
        self.bands = dim // hw
        h = int(math.isqrt(hw))
        while hw % h != 0 and h > 1:
            h -= 1
        self.h = h
        self.w = hw // h
        self.hw = hw

        # Exact orthonormal symmetric 2D-DHT matrix (persistent=False keeps state_dict 100% unchanged!)
        eye = torch.eye(hw, dtype=torch.float32).reshape(hw, self.h, self.w)
        h_mat = self._dht2d(eye).reshape(hw, hw).contiguous()
        self.register_buffer("h_mat", h_mat, persistent=False)

        # Running telemetry (no grad)
        self.last_crest_before: float = 0.0
        self.last_crest_after: float = 0.0

    @staticmethod
    def _dht2d(z: torch.Tensor) -> torch.Tensor:
        """Reference orthonormal 2D Discrete Hartley Transform: self-inverse, real, Parseval-exact."""
        orig_dtype = z.dtype
        fft2 = torch.fft.fft2(z.float(), norm="ortho")
        out = fft2.real - fft2.imag
        return out.to(orig_dtype)

    def forward(self, x: torch.Tensor, track_crest: bool = False) -> torch.Tensor:
        if track_crest:
            self.last_crest_before = compute_crest_factor(x)
        orig_shape = x.shape
        z = x.reshape(*orig_shape[:-1], self.bands, self.hw)
        h_w = self.h_mat if self.h_mat.dtype == x.dtype else self.h_mat.to(x.dtype)
        y = F.linear(z, h_w).reshape(*orig_shape)
        if track_crest:
            self.last_crest_after = compute_crest_factor(y)
        return y


def pcm_asymmetric_write(
    w_old: torch.Tensor,
    delta: torch.Tensor,
    bits: float = 6.0,
    asymmetry: float = 0.15,
    noise_std: float = 0.015,
) -> torch.Tensor:
    """
    Simulates a physical non-volatile PCM / volumetric hologram exposure write (§4.5, §6.7):
      - Positive (SET) vs negative (RESET) conductance update asymmetry
      - Saturation near weight rail limits
      - Stochastic pulse-to-pulse write noise
      - Finite multi-level b-bit quantization
    """
    with torch.no_grad():
        wf = w_old.float()
        df = delta.float()

        # Asymmetric SET vs RESET response (§4.5)
        pos_mask = (df >= 0).float()
        asym_scale = pos_mask * (1.0 + asymmetry) + (1.0 - pos_mask) * (1.0 - asymmetry)
        df_eff = df * asym_scale

        w_target = wf + df_eff

        # Stochastic write noise proportional to |delta| + tiny floor
        if noise_std > 0.0:
            w_rms = w_target.std().clamp(min=1e-6)
            sigma = noise_std * (0.7 * df_eff.abs() + 0.3 * w_rms * 0.1)
            w_target = w_target + torch.randn_like(w_target) * sigma

        # Multi-level PCM quantization per row/tile
        if bits < 16.0:
            scale = w_target.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            qmax = max(1.0, (2.0 ** (bits - 1.0)) - 1.0)
            w_target = torch.round((w_target / scale) * qmax).clamp(-qmax, qmax) / qmax * scale

        return w_target.to(w_old.dtype)


# ---------------------------------------------------------------------------
# 220 nm SOI Real-Device Physics Co-Simulation (Matches photonic_circuit_sim.py)
# ---------------------------------------------------------------------------
SOI_LAMBDA_0_M = 1550.0e-9
SOI_N_EFF_0 = 2.40
SOI_N_G_0 = 4.20
SOI_ALPHA_WG_NP_M = 2.0 * 100.0 / (10.0 * math.log10(math.e))  # 2.0 dB/cm -> ~46.05 m^-1
SOI_DN_DT_SI = 1.86e-4  # K^-1

SOI_PCM_MATERIALS: Dict[str, Dict[str, object]] = {
    # Lossy GSST (Ge2Sb2Se4Te1, Zhang et al., Nature Comms 2019): 5.43 dB c-state arm loss
    "gsst": {"n_a": 3.32 + 0.0002j, "n_c": 5.08 + 0.35j, "gamma_pcm": 0.044},
    # Ultra-low-loss Sb2Se3 (Delaney et al., Adv. Funct. Mater. 2020): 0.0036 dB c-state arm loss
    "sb2se3": {"n_a": 3.285 + 1e-5j, "n_c": 4.05 + 1e-4j, "gamma_pcm": 0.044},
}

_SOI_PCM_LUT_CACHE: Dict[Tuple[str, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}


def _lorentz_lorenz_complex_index_torch(
    c_frac: torch.Tensor, n_a: complex, n_c: complex
) -> torch.Tensor:
    """Exact Lorentz-Lorenz effective-medium complex refractive index n(c) + i*k(c) in complex128."""
    eps_a = n_a * n_a
    eps_c = n_c * n_c
    L_a = (eps_a - 1.0) / (eps_a + 2.0)
    L_c = (eps_c - 1.0) / (eps_c + 2.0)
    c64 = c_frac.to(torch.float64)
    L_eff = (1.0 - c64) * L_a + c64 * L_c
    eps_eff = (1.0 + 2.0 * L_eff) / (1.0 - L_eff)
    return torch.sqrt(eps_eff)


def _get_soi_pcm_lut(
    material: str, bits: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Returns cached (c_lvls, w_l_ideal, w_l_real, L_pi_m) for a 220 nm SOI balanced PCM MZI cell.
    Exact bit-for-bit match to photonic_circuit_sim._eval_single_pcm_material().
    """
    mat_key = material.lower()
    if mat_key not in SOI_PCM_MATERIALS:
        raise ValueError(f"Unknown SOI PCM material '{material}'. Expected one of {list(SOI_PCM_MATERIALS)}")
    n_lvls = max(4, int(round(2.0 ** bits)))
    cache_key = (mat_key, n_lvls, str(device))
    if cache_key in _SOI_PCM_LUT_CACHE:
        return _SOI_PCM_LUT_CACHE[cache_key]

    spec = SOI_PCM_MATERIALS[mat_key]
    n_a: complex = spec["n_a"]  # type: ignore[assignment]
    n_c: complex = spec["n_c"]  # type: ignore[assignment]
    gamma: float = float(spec["gamma_pcm"])  # type: ignore[arg-type]

    # Build 500-point dense calibration curve (matches photonic_circuit_sim.py exactly)
    c_dense = torch.linspace(0.0, 1.0, 500, dtype=torch.float64)
    n_dense = _lorentz_lorenz_complex_index_torch(c_dense, n_a, n_c)
    dn_dense = n_dense.real - n_a.real
    L_pi_m = float(SOI_LAMBDA_0_M / (2.0 * gamma * float(dn_dense[-1].item())))
    phi_dense = (2.0 * math.pi / SOI_LAMBDA_0_M) * gamma * dn_dense * L_pi_m

    w_grid = torch.linspace(1.0, -1.0, n_lvls, dtype=torch.float64)
    phi_grid = torch.acos(w_grid.clamp(-1.0, 1.0))

    # Piecewise-linear interpolation of c_lvls on phi_dense (matches np.interp exactly)
    idx_hi = torch.searchsorted(phi_dense, phi_grid).clamp(1, len(phi_dense) - 1)
    idx_lo = idx_hi - 1
    p_lo = phi_dense[idx_lo]
    p_hi = phi_dense[idx_hi]
    frac = ((phi_grid - p_lo) / (p_hi - p_lo).clamp(min=1e-15)).clamp(0.0, 1.0)
    c_lvls = c_dense[idx_lo] + frac * (c_dense[idx_hi] - c_dense[idx_lo])

    n_l = _lorentz_lorenz_complex_index_torch(c_lvls, n_a, n_c)
    phi_l = (2.0 * math.pi / SOI_LAMBDA_0_M) * gamma * (n_l.real - n_a.real) * L_pi_m
    tau_l = torch.exp(-(2.0 * math.pi / SOI_LAMBDA_0_M) * gamma * n_l.imag * L_pi_m)
    w_l_real = (tau_l * torch.cos(phi_l)).to(device=device, dtype=torch.float32)
    w_l_ideal = torch.cos(phi_l).to(device=device, dtype=torch.float32)
    c_lvls_dev = c_lvls.to(device=device, dtype=torch.float32)

    out = (c_lvls_dev, w_l_ideal, w_l_real, L_pi_m)
    _SOI_PCM_LUT_CACHE[cache_key] = out
    return out


def soi_pcm_complex_mzi_write(
    w_old: torch.Tensor,
    delta: Optional[torch.Tensor],
    material: str = "sb2se3",
    bits: float = 6.0,
    write_jitter: float = 0.008,
    use_pat_lut: bool = True,
    asymmetry: float = 0.15,
) -> torch.Tensor:
    """
    Programs an optical weight tensor onto a physical 220 nm SOI balanced PCM MZI array
    using the exact Lorentz-Lorenz complex refractive index n(c) + i*k(c):
      w_real(c) = exp(-2*pi*Gamma*k(c)*L_pi / lambda_0) * cos(2*pi*Gamma*(n(c) - n_a)*L_pi / lambda_0)
    Includes physical crystallization pulse jitter sigma_c (default 0.8%) and SET/RESET asymmetry.
    """
    with torch.no_grad():
        wf = w_old.float()
        if delta is not None:
            df = delta.float()
            pos_mask = (df >= 0).float()
            asym_scale = pos_mask * (1.0 + asymmetry) + (1.0 - pos_mask) * (1.0 - asymmetry)
            w_target = wf + df * asym_scale
        else:
            w_target = wf

        scale = w_target.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        w_norm = (w_target / scale).clamp(-1.0, 1.0)

        mat_key = material.lower()
        spec = SOI_PCM_MATERIALS[mat_key]
        n_a: complex = spec["n_a"]  # type: ignore[assignment]
        n_c: complex = spec["n_c"]  # type: ignore[assignment]
        gamma: float = float(spec["gamma_pcm"])  # type: ignore[arg-type]

        c_lvls, w_l_ideal, w_l_real, L_pi_m = _get_soi_pcm_lut(mat_key, bits, w_target.device)
        lut_ref = w_l_real if use_pat_lut else w_l_ideal  # (n_lvls,)

        # Chunked nearest-level lookup keeps temporary VRAM < 16 MB on any GPU
        flat = w_norm.reshape(-1)
        n_elem = flat.numel()
        c_prog_flat = torch.empty_like(flat)
        chunk = 65536
        for s0 in range(0, n_elem, chunk):
            s1 = min(n_elem, s0 + chunk)
            idx = torch.argmin((flat[s0:s1, None] - lut_ref[None, :]).abs(), dim=1)
            c_prog_flat[s0:s1] = c_lvls[idx]

        if write_jitter > 0.0:
            c_prog_flat = (c_prog_flat + torch.randn_like(c_prog_flat) * write_jitter).clamp(0.0, 1.0)

        # Evaluate exact complex refractive index and balanced MZI readout
        n_p = _lorentz_lorenz_complex_index_torch(c_prog_flat, n_a, n_c)
        k_const = (2.0 * math.pi / SOI_LAMBDA_0_M) * gamma * L_pi_m
        phi_p = k_const * (n_p.real - n_a.real)
        tau_p = torch.exp(-k_const * n_p.imag)
        w_phys = (tau_p * torch.cos(phi_p)).to(torch.float32).reshape_as(w_norm)
        return (w_phys * scale).to(w_old.dtype)


def build_soi_wdm_crosstalk_matrix(
    num_wavelengths: int = 4,
    temp_drift_k: float = 2.0,
    channel_spacing_nm: float = 2.0,
    self_coupling_r: float = 0.94,
    base_radius_um: float = 10.0,
) -> torch.Tensor:
    """
    Computes the exact steady-state coupled-mode M x M SOI add-drop MRR power crosstalk matrix
    at ambient thermal detuning delta_T = temp_drift_k (K), normalized by diagonal receiver gain
    (exact match to photonic_circuit_sim.py).
    """
    lam0_nm = 1550.0
    offsets = torch.linspace(-(num_wavelengths - 1) / 2.0, (num_wavelengths - 1) / 2.0, num_wavelengths, dtype=torch.float64)
    lams_nm = lam0_nm + offsets * channel_spacing_nm

    def _neff(lam: torch.Tensor, dn_extra: float = 0.0) -> torch.Tensor:
        return (SOI_N_EFF_0 + dn_extra) - ((SOI_N_G_0 - SOI_N_EFF_0) / lam0_nm) * (lam - lam0_nm)

    # Solve exact resonant ring radii at delta_T = 0 K
    radii_um = []
    for lv in lams_nm.tolist():
        neff_i = float(_neff(torch.tensor([lv], dtype=torch.float64))[0].item())
        L_approx = 2.0 * math.pi * base_radius_um * 1e-6
        m_mode = round(neff_i * L_approx / (lv * 1e-9))
        L_exact = m_mode * (lv * 1e-9) / neff_i
        radii_um.append(L_exact / (2.0 * math.pi * 1e-6))

    dn_extra = SOI_DN_DT_SI * float(temp_drift_k)
    C_lin = torch.zeros((num_wavelengths, num_wavelengths), dtype=torch.float64)
    r = float(self_coupling_r)
    kappa2 = 1.0 - r * r
    for i, rad in enumerate(radii_um):
        L_m = 2.0 * math.pi * rad * 1e-6
        neff_vec = _neff(lams_nm, dn_extra=dn_extra)
        theta = 2.0 * math.pi * neff_vec * L_m / (lams_nm * 1e-9)
        a = math.exp(-0.5 * SOI_ALPHA_WG_NP_M * L_m)
        ejt = torch.exp(1j * theta)
        denom = 1.0 - (r * r) * a * ejt
        s_drop = -kappa2 * math.sqrt(a) * torch.exp(0.5j * theta) / denom
        C_lin[i, :] = (s_drop.abs() ** 2)

    # Receiver gain calibration (normalize diagonal drop transmission to 1.0)
    C_norm = C_lin / torch.diag(C_lin).clamp(min=1e-12).unsqueeze(1)
    return C_norm.to(torch.float32)


class DualTimescaleOpticalLinear(nn.Module):
    """
    3D Optical-Native Linear Operator combining:
      1. Short-Cascade Photonic Tile Structure (tile_size N in [64, 256], §6.4 window):
         Uses 2-stage block-diagonal optical tiles separated by a passive waveguide
         strided permutation (Monarch/Butterfly optical cross-connect) so every tile
         obeys N <= 256 (avoiding MZI 0.1 dB/stage exponential loss blowup!).
      2. Optional 2D Spatial 4f Parseval Outlier Spreading before optical modulation.
      3. Dual-Timescale "Sleep-Wake" Holographic Consolidation:
         - In Wake phase (R steps): bulk tile weights W_vol are STATIC (no grad,
           zero interior Delta-W taps, zero write energy!); only fast electronic
           low-rank boundary adapters (A, B) train!
         - In Sleep phase (every R steps): consolidate B @ A into W_vol via
           pcm_asymmetric_write(), reset B <- 0 and re-init A orthogonally!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        cfg: OpticalPhysicsConfig,
        bias: bool = False,
        use_tiled_monarch: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.cfg = cfg
        self.use_tiled_monarch = use_tiled_monarch

        # Determine physical optical tile size N_tile dividing both dims cleanly
        n_tile = min(cfg.tile_size, in_features, out_features)
        while (in_features % n_tile != 0 or out_features % n_tile != 0) and n_tile > 16:
            n_tile //= 2
        self.tile_size = n_tile
        self.in_blocks = in_features // n_tile
        self.out_blocks = out_features // n_tile

        # 2D Spatial 4f Parseval wavefront pre-conditioner
        self.parseval = Parseval2DFFT(in_features, tile_size=n_tile) if cfg.use_2d_fft_parseval else None

        # Optical bulk weights
        # For Sleep-Wake or Frozen-Bulk modes, bulk weights are stored as buffers (non-trainable during Wake!)
        # For standard end-to-end training modes, bulk weights are trainable nn.Parameters.
        bulk_trainable = not (cfg.sleep_wake_mode or cfg.frozen_bulk_only)

        if self.use_tiled_monarch and (self.in_blocks > 1 or self.out_blocks > 1):
            # Two-stage optical tile-shuffle-tile (each tile is strictly N_tile x N_tile!)
            # Stage 1: in_blocks tiles of (N_tile, N_tile)
            # Passive optical shuffle + fan-out/fan-in between Stage 1 and Stage 2
            # Stage 2: out_blocks tiles of (N_tile, N_tile)
            w1_init = torch.empty(self.in_blocks, n_tile, n_tile)
            w2_init = torch.empty(self.out_blocks, n_tile, n_tile)
            for b in range(self.in_blocks):
                nn.init.orthogonal_(w1_init[b])
            for b in range(self.out_blocks):
                nn.init.orthogonal_(w2_init[b])
            # Scale for variance preservation across fan-in/fan-out
            w2_init.mul_(1.0 / math.sqrt(max(1.0, self.in_features / self.out_features)))

            if bulk_trainable:
                self.w1 = nn.Parameter(w1_init)
                self.w2 = nn.Parameter(w2_init)
            else:
                self.register_buffer("w1", w1_init)
                self.register_buffer("w2", w2_init)
            self.w_dense = None

            # Precompute passive strided permutation indices (deterministic waveguide shuffle)
            # Interleaves channels across all in_blocks so every stage-2 tile receives inputs
            # from every stage-1 tile!
            idx = torch.arange(in_features)
            perm = (idx % self.in_blocks) * n_tile + (idx // self.in_blocks)
            self.register_buffer("perm_idx", perm, persistent=False)
        else:
            # Single optical tile (when dim <= tile_size) or dense optical matrix
            w_init = torch.empty(out_features, in_features)
            nn.init.kaiming_uniform_(w_init, a=math.sqrt(5))
            if bulk_trainable:
                self.w_dense = nn.Parameter(w_init)
            else:
                self.register_buffer("w_dense", w_init)
            self.w1 = None
            self.w2 = None

        # Fast 2D Electronic Boundary Low-Rank Adapter (used in Sleep-Wake & Frozen-Bulk modes)
        self.has_boundary_adapter = cfg.sleep_wake_mode or cfg.frozen_bulk_only
        if self.has_boundary_adapter:
            r = min(cfg.boundary_rank, in_features, out_features)
            self.rank = r
            if self.use_tiled_monarch and self.w1 is not None:
                # Per-tile consolidatable adapters for Stage 1 & Stage 2 so 100% of updates fold
                # cleanly into each N_tile x N_tile optical tile while keeping >70% MACs optical!
                r_tile = max(8, min(r // 2, n_tile // 4))
                self.r_tile = r_tile
                self.adapter_a = None
                self.adapter_b = None
                self.s1_a = nn.Parameter(torch.empty(self.in_blocks, r_tile, n_tile))
                self.s1_b = nn.Parameter(torch.zeros(self.in_blocks, n_tile, r_tile))
                self.s2_a = nn.Parameter(torch.empty(self.out_blocks, r_tile, n_tile))
                self.s2_b = nn.Parameter(torch.zeros(self.out_blocks, n_tile, r_tile))
                self._init_adapters()
            else:
                self.r_tile = 0
                self.adapter_a = nn.Parameter(torch.empty(r, in_features))
                self.adapter_b = nn.Parameter(torch.zeros(out_features, r))
                self.s1_a = self.s1_b = self.s2_a = self.s2_b = None
                self._init_adapters()
        else:
            self.rank = 0
            self.adapter_a = self.adapter_b = None
            self.s1_a = self.s1_b = self.s2_a = self.s2_b = None

        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.write_cycles: int = 0
        self.track_crest: bool = False

        # If running real 220 nm SOI complex-index PCM physics (GSST or Sb2Se3), physically
        # program the initial bulk optical weights onto the balanced MZI cells at Step 0.
        if self.cfg.soi_pcm_material.lower() != "none":
            with torch.no_grad():
                if self.w1 is not None:
                    self.w1.copy_(self._program_pcm_weight(self.w1, None))
                if self.w2 is not None:
                    self.w2.copy_(self._program_pcm_weight(self.w2, None))
                if self.w_dense is not None:
                    self.w_dense.copy_(self._program_pcm_weight(self.w_dense, None))

    def _program_pcm_weight(
        self, w_old: torch.Tensor, delta: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Dispatches between real 220 nm SOI complex-index MZI physics and abstract PCM model."""
        if self.cfg.soi_pcm_material.lower() != "none":
            return soi_pcm_complex_mzi_write(
                w_old,
                delta,
                material=self.cfg.soi_pcm_material,
                bits=self.cfg.pcm_write_bits,
                write_jitter=self.cfg.soi_pcm_write_jitter,
                use_pat_lut=self.cfg.soi_pcm_pat_lut,
                asymmetry=self.cfg.pcm_write_asymmetry,
            )
        if delta is None:
            return w_old
        return pcm_asymmetric_write(
            w_old,
            delta,
            bits=self.cfg.pcm_write_bits,
            asymmetry=self.cfg.pcm_write_asymmetry,
            noise_std=self.cfg.pcm_write_noise,
        )

    def _init_adapters(self):
        with torch.no_grad():
            if self.adapter_a is not None:
                nn.init.kaiming_uniform_(self.adapter_a, a=math.sqrt(5))
                nn.init.zeros_(self.adapter_b)
            if self.s1_a is not None:
                for b in range(self.in_blocks):
                    nn.init.kaiming_uniform_(self.s1_a[b], a=math.sqrt(5))
                nn.init.zeros_(self.s1_b)
                for b in range(self.out_blocks):
                    nn.init.kaiming_uniform_(self.s2_a[b], a=math.sqrt(5))
                nn.init.zeros_(self.s2_b)

    def _optical_tile_mm(
        self,
        x_blocks: torch.Tensor,
        w_tiles: torch.Tensor,
        adapter_a: Optional[torch.Tensor] = None,
        adapter_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fully batched N_tile x N_tile photonic tile matmul (single Tensor-Core bmm!).
        Replaces per-tile Python loops and einsum overhead while optionally fusing
        the per-tile electronic Sleep-Wake adapter (B @ A) in the same transposed layout.

        x_blocks:  (..., num_blocks, tile_size)
        w_tiles:   (num_blocks, tile_size, tile_size)
        """
        cfg = self.cfg
        orig_shape = x_blocks.shape
        n_blocks = w_tiles.shape[0]
        n_tile = self.tile_size

        # Single contiguous transpose: (..., B, N) -> (B, M, N)
        x_bt = x_blocks.reshape(-1, n_blocks, n_tile).transpose(0, 1).contiguous()
        if torch.is_autocast_enabled(x_bt.device.type):
            amp_dt = torch.get_autocast_dtype(x_bt.device.type)
            if x_bt.dtype != amp_dt:
                x_bt = x_bt.to(amp_dt)

        if not cfg.enable_optical_noise and cfg.fwd_bwd_drift == 0.0:
            wt = w_tiles if w_tiles.dtype == x_bt.dtype else w_tiles.to(x_bt.dtype)
            y_bt = torch.bmm(x_bt, wt.transpose(-1, -2))
        else:
            y_bt = _BatchedDriftedOpticalTileMM.apply(
                x_bt,
                w_tiles,
                float(cfg.enob_bits),
                int(cfg.block_fp_size),
                bool(cfg.include_poisson_shot),
                float(cfg.fwd_bwd_drift),
                bool(cfg.pat_asymmetric_backward),
            )

        # Fuse fast electronic per-tile low-rank adapter (Wake phase) directly in (B, M, N) layout
        if adapter_a is not None and adapter_b is not None:
            aa = adapter_a if adapter_a.dtype == x_bt.dtype else adapter_a.to(x_bt.dtype)
            ab = adapter_b if adapter_b.dtype == x_bt.dtype else adapter_b.to(x_bt.dtype)
            a_mid = torch.bmm(x_bt, aa.transpose(-1, -2))
            y_bt = y_bt + torch.bmm(a_mid, ab.transpose(-1, -2))

        return y_bt.transpose(0, 1).reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape

        # Step 1: 2D Optical Fourier Parseval outlier spreading (precomputed exact BF16 matrix!)
        x_opt = self.parseval(x, track_crest=self.track_crest) if self.parseval is not None else x

        # Step 2: Optical bulk propagation
        if self.w1 is not None:
            # Stage 1: in_blocks parallel N_tile x N_tile optical tiles (+ fused Wake adapter)
            x_blk = x_opt.reshape(*orig_shape[:-1], self.in_blocks, self.tile_size)
            h1 = self._optical_tile_mm(x_blk, self.w1, self.s1_a, self.s1_b)

            # Passive waveguide strided shuffle across tiles:
            # Exact zero-gather equivalence to h1.reshape(..., in_features).index_select(-1, perm_idx)!
            h1_shuf = h1.transpose(-1, -2).reshape(*orig_shape[:-1], self.in_features)

            # Passive optical fan-out (splitter) or coherent fan-in (combiner) supporting arbitrary block ratios
            if self.out_features > self.in_features:
                reps = (self.out_features + self.in_features - 1) // self.in_features
                h1_mid = h1_shuf.repeat(*([1] * (h1_shuf.ndim - 1)), reps)[..., : self.out_features]
                h1_mid = h1_mid.reshape(*orig_shape[:-1], self.out_blocks, self.tile_size)
            elif self.out_features < self.in_features:
                pad_len = (self.out_features - (self.in_features % self.out_features)) % self.out_features
                h1_pad = F.pad(h1_shuf, (0, pad_len)) if pad_len > 0 else h1_shuf
                fold = h1_pad.shape[-1] // self.out_features
                h1_mid = h1_pad.reshape(*orig_shape[:-1], fold, self.out_blocks, self.tile_size).mean(dim=-3)
            else:
                h1_mid = h1_shuf.reshape(*orig_shape[:-1], self.out_blocks, self.tile_size)

            # Stage 2: out_blocks parallel N_tile x N_tile optical tiles (+ fused Wake adapter)
            h2 = self._optical_tile_mm(h1_mid, self.w2, self.s2_a, self.s2_b)
            y = h2.reshape(*orig_shape[:-1], self.out_features)
        else:
            if self.cfg.enable_optical_noise or self.cfg.fwd_bwd_drift > 0.0:
                y = _DriftedOpticalMatmul.apply(
                    x_opt,
                    self.w_dense,
                    float(self.cfg.enob_bits),
                    int(self.cfg.block_fp_size),
                    bool(self.cfg.include_poisson_shot),
                    float(self.cfg.fwd_bwd_drift),
                    bool(self.cfg.pat_asymmetric_backward),
                )
            else:
                y = F.linear(x_opt, self.w_dense)

        # Global fast 2D electronic boundary residual (exact FP32/BF16 electronic assist)
        if self.adapter_a is not None:
            y = y + F.linear(F.linear(x, self.adapter_a), self.adapter_b)

        if self.bias is not None:
            y = y + self.bias
        return y

    def consolidate_to_volume(self, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        """
        Sleep / Exposure Phase of Dual-Timescale Holographic Training:
        Folds accumulated fast electronic tile adapters (B @ A) into the 3D optical
        bulk W_vol using realistic asymmetric noisy PCM/hologram writing, then
        re-initializes the adapters into a fresh orthogonal subspace and resets
        ONLY their stale AdamW momentum states!
        """
        if not self.cfg.sleep_wake_mode or self.cfg.frozen_bulk_only:
            return {"consolidated": 0.0, "rel_delta": 0.0}

        rel_deltas = []
        reset_params: List[nn.Parameter] = []

        with torch.no_grad():
            if self.w1 is not None and self.s1_a is not None:
                # Fold Stage 1 tile adapters: delta_w1[b] = s1_b[b] @ s1_a[b]
                delta1 = torch.bmm(self.s1_b, self.s1_a)
                target1 = self.w1 + delta1
                rel1 = float((delta1.norm() / (self.w1.norm() + 1e-8)).item())
                written1 = self._program_pcm_weight(self.w1, delta1)
                self.w1.copy_(written1)
                rel_deltas.append(rel1)

                # Fold Stage 2 tile adapters: delta_w2[b] = s2_b[b] @ s2_a[b]
                delta2 = torch.bmm(self.s2_b, self.s2_a)
                target2 = self.w2 + delta2
                rel2 = float((delta2.norm() / (self.w2.norm() + 1e-8)).item())
                written2 = self._program_pcm_weight(self.w2, delta2)
                self.w2.copy_(written2)
                rel_deltas.append(rel2)

                if self.cfg.sleep_wake_error_feedback:
                    damp = float(self.cfg.sleep_wake_ef_damping)
                    r_t = self.r_tile
                    # Retain top-r_tile truncated SVD of unwritten PCM residual E = target - written
                    err1 = (target1 - written1).float() * damp
                    u1, s1, vh1 = torch.linalg.svd(err1, full_matrices=False)
                    sq1 = torch.sqrt(s1[:, :r_t].clamp(min=0.0))
                    self.s1_b.copy_((u1[:, :, :r_t] * sq1.unsqueeze(1)).to(self.s1_b.dtype))
                    self.s1_a.copy_((sq1.unsqueeze(2) * vh1[:, :r_t, :]).to(self.s1_a.dtype))

                    err2 = (target2 - written2).float() * damp
                    u2, s2, vh2 = torch.linalg.svd(err2, full_matrices=False)
                    sq2 = torch.sqrt(s2[:, :r_t].clamp(min=0.0))
                    self.s2_b.copy_((u2[:, :, :r_t] * sq2.unsqueeze(1)).to(self.s2_b.dtype))
                    self.s2_a.copy_((sq2.unsqueeze(2) * vh2[:, :r_t, :]).to(self.s2_a.dtype))
                else:
                    # Fresh subspace re-init for tile adapters (v1/v2 standard Sleep-Wake)
                    for b in range(self.in_blocks):
                        nn.init.kaiming_uniform_(self.s1_a[b], a=math.sqrt(5))
                    nn.init.zeros_(self.s1_b)
                    for b in range(self.out_blocks):
                        nn.init.kaiming_uniform_(self.s2_a[b], a=math.sqrt(5))
                    nn.init.zeros_(self.s2_b)
                reset_params.extend([self.s1_a, self.s1_b, self.s2_a, self.s2_b])

            elif self.w_dense is not None and self.adapter_a is not None:
                delta = self.adapter_b @ self.adapter_a
                target = self.w_dense + delta
                rel = float((delta.norm() / (self.w_dense.norm() + 1e-8)).item())
                written = self._program_pcm_weight(self.w_dense, delta)
                self.w_dense.copy_(written)
                rel_deltas.append(rel)
                if self.cfg.sleep_wake_error_feedback:
                    damp = float(self.cfg.sleep_wake_ef_damping)
                    r = self.rank
                    err = (target - written).float() * damp
                    u, s, vh = torch.linalg.svd(err, full_matrices=False)
                    sq = torch.sqrt(s[:r].clamp(min=0.0))
                    self.adapter_b.copy_((u[:, :r] * sq.unsqueeze(0)).to(self.adapter_b.dtype))
                    self.adapter_a.copy_((sq.unsqueeze(1) * vh[:r, :]).to(self.adapter_a.dtype))
                else:
                    nn.init.kaiming_uniform_(self.adapter_a, a=math.sqrt(5))
                    nn.init.zeros_(self.adapter_b)
                reset_params.extend([self.adapter_a, self.adapter_b])

        # Selective AdamW momentum reset for consolidated adapters (prevents post-write shock!)
        if optimizer is not None:
            for p in reset_params:
                if p in optimizer.state:
                    state = optimizer.state[p]
                    if "exp_avg" in state:
                        state["exp_avg"].zero_()
                    if "exp_avg_sq" in state:
                        state["exp_avg_sq"].zero_()

        self.write_cycles += 1
        return {
            "consolidated": 1.0,
            "rel_delta": sum(rel_deltas) / max(1, len(rel_deltas)),
        }

    def unitary_penalty(self) -> torch.Tensor:
        """Optional ||W^T W - I||_F^2 penalty for single-unitary MZI tiles (0.1 dB/stage)."""
        if self.w1 is None:
            return torch.tensor(0.0, device=self.w_dense.device)
        eye = torch.eye(self.tile_size, device=self.w1.device, dtype=self.w1.dtype).unsqueeze(0)
        p1 = ((torch.bmm(self.w1.transpose(-1, -2), self.w1) - eye) ** 2).mean()
        p2 = ((torch.bmm(self.w2.transpose(-1, -2), self.w2) - eye) ** 2).mean()
        return 0.5 * (p1 + p2)

    def mac_breakdown(self, num_tokens: int) -> Tuple[int, int]:
        """Return (optical_macs, electronic_macs) for exact Paper Eq. (2) energy accounting."""
        if self.w1 is not None:
            opt_macs = num_tokens * (self.in_blocks + self.out_blocks) * (self.tile_size ** 2)
            elec_macs = 0
            if self.s1_a is not None:
                elec_macs += num_tokens * 2 * (self.in_blocks + self.out_blocks) * self.tile_size * self.r_tile
            if self.adapter_a is not None:
                elec_macs += num_tokens * self.rank * (self.in_features + self.out_features)
        else:
            opt_macs = num_tokens * self.in_features * self.out_features
            elec_macs = num_tokens * self.rank * (self.in_features + self.out_features) if self.adapter_a is not None else 0
        return opt_macs, elec_macs


class Causal4fOpticalWaveMixer(nn.Module):
    """
    Strictly Causal 4f Optical Spectral Wave Mixer (Attention Replacement).

    Maps directly to the single-layer 4f optical Fourier system (§1.2, §3.1):
      1. Input electro-optic boundary modulation (EOM gate g1 * v)
      2. Strictly causal 4f spectral convolution via 2T zero-padded FFT:
            y_spec = IFFT_2T( FFT_2T(k_causal) * FFT_2T(x) )[:T]
         where k_causal is parameterized as a physical multi-mode damped optical
         resonator bank (exponentially decaying oscillatory modes + local near-field taps),
         ensuring arbitrary context-length stability and zero future leakage!
      3. Output electro-optic boundary modulation (EOM gate g2 * y_spec) + optical tile projection.
    """

    def __init__(
        self,
        dim: int,
        cfg: OpticalPhysicsConfig,
        num_modes: int = 4,
        short_kernel: int = 5,
    ):
        super().__init__()
        self.dim = dim
        self.cfg = cfg
        self.num_modes = num_modes
        self.short_kernel = short_kernel

        # Input optical projection produces (v, g1, g2) -> 3 * dim
        self.in_proj = DualTimescaleOpticalLinear(dim, 3 * dim, cfg, use_tiled_monarch=True)
        # Local near-field causal depthwise coupling (kernel_size = short_kernel)
        self.short_conv = nn.Conv1d(dim, dim, kernel_size=short_kernel, groups=dim, padding=0)
        # Multi-mode optical resonator parameters for causal 4f filter kernel k(tau)
        # k_c(tau) = sum_m amp_{c,m} * exp(-decay_{c,m} * tau) * cos(omega_{c,m} * tau + phase_{c,m})
        # Multi-scale initialization spanning local (decay~0.5) to long-range (decay~0.003)
        decays = torch.linspace(-5.5, -0.5, num_modes).unsqueeze(0).expand(dim, num_modes).clone()
        self.log_decay = nn.Parameter(decays)
        self.omega = nn.Parameter(torch.randn(dim, num_modes) * 0.25)
        self.phase = nn.Parameter(torch.zeros(dim, num_modes))
        self.amp = nn.Parameter(torch.randn(dim, num_modes) * (0.5 / math.sqrt(num_modes)))
        # Direct zero-lag optical passthrough (D-term)
        self.direct_gain = nn.Parameter(torch.ones(dim) * 0.5)

        # Output optical projection
        self.out_proj = DualTimescaleOpticalLinear(dim, dim, cfg, use_tiled_monarch=True)
        # Cached time index buffer (persistent=False for 100% checkpoint compatibility)
        self.register_buffer("_t_cache", torch.arange(2048, dtype=torch.float32), persistent=False)

    def _build_causal_kernel(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Construct strictly causal optical resonator impulse response k of shape (dim, seq_len)."""
        if seq_len <= self._t_cache.shape[0] and self._t_cache.device == device:
            t = self._t_cache[:seq_len]
        else:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
        t_view = t.view(1, 1, seq_len)
        decay = torch.exp(self.log_decay.float().clamp(-7.0, 1.5))
        envelope = torch.exp(-decay.unsqueeze(-1) * t_view)
        osc = torch.cos(self.omega.float().unsqueeze(-1) * t_view + self.phase.float().unsqueeze(-1))
        k = torch.sum(self.amp.float().unsqueeze(-1) * envelope * osc, dim=1)
        k = k * (1.0 / (math.sqrt(seq_len) ** 0.5))
        k[:, 0] = k[:, 0] + self.direct_gain.float()
        return k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        orig_dtype = x.dtype

        proj = self.in_proj(x)
        v, g1, g2 = proj.chunk(3, dim=-1)

        # Strictly causal short near-field conv (left-pad only!)
        v_t = v.transpose(1, 2)  # (B, C, T)
        v_short = self.short_conv(F.pad(v_t, (self.short_kernel - 1, 0))).transpose(1, 2)

        # Input EOM phase/amplitude modulation
        u = v_short * F.silu(g1)

        # Strictly causal 4f optical Fourier convolution via 2T zero-padded rfft
        fft_len = 2 * seq_len
        u_f = torch.fft.rfft(u.float(), n=fft_len, dim=1)  # (B, T+1, C)
        k = self._build_causal_kernel(seq_len, x.device)    # (C, T)
        k_f = torch.fft.rfft(k, n=fft_len, dim=-1).transpose(0, 1).unsqueeze(0)  # (1, T+1, C)

        # Optical Fourier plane multiplication (4f mask plane) + optional optical ENOB noise
        spec = u_f * k_f
        if self.cfg.enable_optical_noise:
            spec_ri = torch.view_as_real(spec).reshape(bsz, spec.shape[1], dim * 2)
            spec_ri = apply_optical_enob(spec_ri, self.cfg)
            spec = torch.view_as_complex(spec_ri.reshape(bsz, spec.shape[1], dim, 2).contiguous())

        y_wave = torch.fft.irfft(spec, n=fft_len, dim=1)[:, :seq_len, :].to(orig_dtype)
        if self.cfg.enable_optical_noise:
            y_wave = apply_optical_enob(y_wave, self.cfg)

        # Output EOM gate + optical tile projection
        y_gated = y_wave * F.silu(g2)
        return self.out_proj(y_gated)


class WDMSelective4fWaveMixer(nn.Module):
    """
    HoloFormer-3D v2 Breakthrough Architecture:
    WDM Input-Selective 4f Optical Wave Mixer ("Optical Mamba").

    Breaks single-kernel 4f shift-invariance at O(1) optical propagation depth WITHOUT
    dynamic QK^T attention or Softmax:
      1. M parallel WDM wavelength channels (lambda_1 ... lambda_M) traverse PASSIVE,
         STATIC, ZERO-WRITE multi-scale optical 4f/FBG resonator filter banks {k_{g,m}(tau)}
         spanning log-spaced memory horizons (local ~2 tokens to global ~400+ tokens)
         with quadrature phase diversity and unit passive energy norm (||k||_2 = 1).
      2. A tiny electronic electro-optic wavelength router predicts per-token, per-group
         content-selective injection weights alpha_{t,g,m}(x_t) and photodetector readout
         weights beta_{t,g,m}(x_t):
             y_{t,g} = sum_{m=1}^{M} beta_{t,g,m}(x_t) * [ k_{g,m} * (alpha_{.,g,m}(x) * v) ]_t
         yielding an input-dependent rank-M bilinear causal sequence operator:
             K_eff(t, s; x) = sum_m beta_{t,m}(x_t) * k_m(t - s) * alpha_{s,m}(x_s)
         at O(M T log T) digital simulation cost and O(1) parallel WDM optical depth!
      3. Strictly causal (2T zero-padded rFFT + [:T] truncation + left-padded short delay line).
    """

    def __init__(
        self,
        dim: int,
        cfg: OpticalPhysicsConfig,
        short_kernel: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.cfg = cfg
        self.short_kernel = short_kernel
        self.num_wavelengths = max(2, int(cfg.wdm_wavelengths))

        # Multi-head wavelength routing groups G dividing dim cleanly
        g = min(max(1, int(cfg.wdm_routing_groups)), dim)
        while dim % g != 0 and g > 1:
            g -= 1
        self.wdm_groups = g
        self.head_dim = dim // g
        self.static_kernels = bool(cfg.wdm_static_kernels)

        # Optical input projection produces (v, g_out) -> 2 * dim (33% fewer optical MACs than v1!)
        self.in_proj = DualTimescaleOpticalLinear(dim, 2 * dim, cfg, use_tiled_monarch=True)

        # Near-field causal optical delay line (strictly left-padded)
        self.short_conv = nn.Conv1d(dim, dim, kernel_size=short_kernel, groups=dim, padding=0)

        # Lightweight electronic WDM wavelength modulator/detector router:
        # outputs (alpha_write, beta_read) of shape (B, T, G, M) each (<0.5% of layer params)
        router_out = 2 * self.wdm_groups * self.num_wavelengths
        self.wdm_router = nn.Linear(dim, router_out, bias=True)
        nn.init.normal_(self.wdm_router.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            half = self.wdm_groups * self.num_wavelengths
            # EOM injection gate starts at sigmoid(0.0) = 0.5 (linear bias point of MZM!)
            self.wdm_router.bias[:half].zero_()
            # Balanced photodetector readout starts evenly across all M wavelengths
            self.wdm_router.bias[half:].fill_(1.0 / math.sqrt(self.num_wavelengths))

        # Per-group, per-wavelength learnable electronic scaling gain (initialized to 1.0)
        self.wdm_scale = nn.Parameter(torch.ones(1, 1, self.wdm_groups, self.num_wavelengths, 1))

        # Multi-scale passive 4f/FBG optical resonator filter bank parameters: (G, M)
        # Log-spaced decays spanning sharp local (decay ~0.7) to global (decay ~0.0025)
        base_log_decays = torch.linspace(-6.0, -0.35, self.num_wavelengths)
        group_offsets = torch.linspace(-0.25, 0.25, self.wdm_groups).unsqueeze(1)
        log_decay_init = (base_log_decays.unsqueeze(0) + group_offsets).clamp(-6.5, 0.2)

        # Quadrature frequency & phase diversity across groups (real/imag optical resonator modes)
        omega_init = torch.zeros(self.wdm_groups, self.num_wavelengths)
        phase_init = torch.zeros(self.wdm_groups, self.num_wavelengths)
        for gi in range(self.wdm_groups):
            # Alternate pure exponential envelopes and damped oscillatory positional modes
            freq_scale = 0.0 if (gi % 2 == 0) else (0.04 * ((gi // 2) + 1))
            omega_init[gi] = freq_scale * torch.linspace(0.5, 2.0, self.num_wavelengths)
            phase_init[gi] = (math.pi / 2.0) if (gi % 4 == 3) else 0.0

        if self.static_kernels:
            # 100% passive frozen 4f/FBG optical masks -> ZERO optical writes ever required!
            self.register_buffer("log_decay", log_decay_init)
            self.register_buffer("omega", omega_init)
            self.register_buffer("phase", phase_init)
        else:
            self.log_decay = nn.Parameter(log_decay_init)
            self.omega = nn.Parameter(omega_init)
            self.phase = nn.Parameter(phase_init)

        # Direct zero-lag optical passthrough (D-term)
        self.direct_gain = nn.Parameter(torch.ones(dim) * 0.5)

        # Output short-cascade optical tile projection
        self.out_proj = DualTimescaleOpticalLinear(dim, dim, cfg, use_tiled_monarch=True)

        self.register_buffer("_t_cache", torch.arange(2048, dtype=torch.float32), persistent=False)
        self._spec_cache: Dict[Tuple[int, str], torch.Tensor] = {}

        # Live selectivity telemetry
        self.last_alpha_std: float = 0.0
        self.last_beta_std: float = 0.0

        # Optional physical 220 nm SOI coupled-mode M x M WDM MRR crosstalk matrix (non-persistent buffer)
        if cfg.soi_wdm_crosstalk_temp_k >= 0.0:
            xt_mat = build_soi_wdm_crosstalk_matrix(
                num_wavelengths=self.num_wavelengths,
                temp_drift_k=float(cfg.soi_wdm_crosstalk_temp_k),
            )
            self.register_buffer("_soi_wdm_xtalk", xt_mat, persistent=False)
        else:
            self._soi_wdm_xtalk = None

    def _build_spectral_bank(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build/fetch passive causal WDM 4f spectral transfer bank of shape (1, T+1, G, M, 1)."""
        cache_key = (seq_len, str(device))
        if self.static_kernels and cache_key in self._spec_cache:
            return self._spec_cache[cache_key]

        if seq_len <= self._t_cache.shape[0] and self._t_cache.device == device:
            t = self._t_cache[:seq_len]
        else:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)

        t_view = t.view(1, 1, seq_len)  # (1, 1, T)
        decay = torch.exp(self.log_decay.float().clamp(-7.0, 1.5)).unsqueeze(-1)  # (G, M, 1)
        envelope = torch.exp(-decay * t_view)
        osc = torch.cos(self.omega.float().unsqueeze(-1) * t_view + self.phase.float().unsqueeze(-1))
        k = envelope * osc  # (G, M, T), strictly causal (t >= 0)
        # Passive bounded-gain normalization (L1 norm = 1.0) so short & long wavelengths
        # maintain matched O(1) variance across any sequence length T!
        k = k / (k.abs().sum(dim=-1, keepdim=True).clamp(min=1e-6))

        fft_len = 2 * seq_len
        k_f = torch.fft.rfft(k, n=fft_len, dim=-1)  # (G, M, T+1)
        k_f = k_f.permute(2, 0, 1).unsqueeze(0).unsqueeze(-1).contiguous()  # (1, T+1, G, M, 1)

        if self.static_kernels:
            self._spec_cache[cache_key] = k_f
        return k_f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        orig_dtype = x.dtype

        # Step 1: Optical input projection -> (payload v, output EOM gate g_out)
        v, g_out = self.in_proj(x).chunk(2, dim=-1)

        # Step 2: Strictly causal near-field short optical delay line (left-pad only!)
        v_short = self.short_conv(F.pad(v.transpose(1, 2), (self.short_kernel - 1, 0))).transpose(1, 2)

        # Step 3: Content-selective WDM wavelength injection (alpha in (0,1)) & balanced readout (beta)
        routing = self.wdm_router(x)  # (B, T, 2*G*M)
        alpha_raw, beta_raw = routing.chunk(2, dim=-1)
        alpha = torch.sigmoid(alpha_raw).reshape(bsz, seq_len, self.wdm_groups, self.num_wavelengths)
        beta = beta_raw.reshape(bsz, seq_len, self.wdm_groups, self.num_wavelengths)

        if not self.training:
            with torch.no_grad():
                self.last_alpha_std = float(alpha.float().std(dim=1).mean().item())
                self.last_beta_std = float(beta.float().std(dim=1).mean().item())

        # Step 4: Parallel WDM 4f spectral filtering across M passive wavelength channels
        v_g = v_short.reshape(bsz, seq_len, self.wdm_groups, self.head_dim)
        # Broadcast payload across M wavelengths with input-selective EOM transmittance alpha_{t,g,m}
        u = v_g.unsqueeze(-2) * alpha.unsqueeze(-1)  # (B, T, G, M, H)

        if self._soi_wdm_xtalk is not None:
            # Real 220 nm SOI coupled-mode M x M MRR crosstalk across wavelength channels M.
            # Uses pure elementwise weighted sum (avoids PyTorch 2.14+cu130 TF32 5D einsum corruption at B*T*G > 65535!).
            xt = self._soi_wdm_xtalk.to(u.dtype)
            ch_outs = []
            for m_out in range(self.num_wavelengths):
                acc = xt[m_out, 0] * u[..., 0, :]
                for m_in in range(1, self.num_wavelengths):
                    acc = acc + xt[m_out, m_in] * u[..., m_in, :]
                ch_outs.append(acc)
            u_xt = torch.stack(ch_outs, dim=-2)
            if self.cfg.pat_asymmetric_backward:
                # Asymmetric PAT: real thermal MRR crosstalk in optical forward, clean shadow adjoint in backward
                u = u + (u_xt - u).detach()
            else:
                u = u_xt

        fft_len = 2 * seq_len
        u_f = torch.fft.rfft(u.float(), n=fft_len, dim=1)  # (B, T+1, G, M, H)
        k_f = self._build_spectral_bank(seq_len, x.device)  # (1, T+1, G, M, 1)

        spec = u_f * k_f
        if self.cfg.enable_optical_noise:
            spec_ri = torch.view_as_real(spec).reshape(bsz, spec.shape[1], self.num_wavelengths * dim * 2)
            spec_ri = apply_optical_enob(spec_ri, self.cfg)
            spec = torch.view_as_complex(
                spec_ri.reshape(bsz, spec.shape[1], self.wdm_groups, self.num_wavelengths, self.head_dim, 2).contiguous()
            )

        z = torch.fft.irfft(spec, n=fft_len, dim=1)[:, :seq_len].to(orig_dtype)  # (B, T, G, M, H)

        # Step 5: Content-selective WDM balanced photodetector summation + direct optical passthrough
        w_read = beta.to(orig_dtype).unsqueeze(-1) * self.wdm_scale.to(orig_dtype)
        y_wave = (z * w_read).sum(dim=-2).reshape(bsz, seq_len, dim)
        y_wave = y_wave + v_short * self.direct_gain.to(orig_dtype)

        if self.cfg.enable_optical_noise:
            y_wave = apply_optical_enob(y_wave, self.cfg)

        # Step 6: Output EOM gate + short-cascade optical tile projection
        y_gated = y_wave * F.silu(g_out)
        return self.out_proj(y_gated)


class _ReversibleOpticalChunkFn(torch.autograd.Function):
    """
    True Memory-Saving Reversible Dual-Polarization (TE/TM) Optical Residual Chunk.

    Eliminates intermediate HBM activation storage across K optical layers (§4.4, §6.5):
      Forward (per layer l in 0..K-1):
        E_te' = E_te + F_l(E_tm)
        E_tm' = E_tm + G_l(E_te')
      Backward (in reverse l = K-1..0):
        Reconstruct E_tm = E_tm' - G_l(E_te') and E_te = E_te' - F_l(E_tm) on-the-fly!

    Preserves forward AMP autocast dtype (BF16/FP16) during backward recomputation so
    all reverse passes execute on Tensor Cores instead of falling back to FP32 sgemm!
    """

    @staticmethod
    def forward(
        ctx,
        e_te: torch.Tensor,
        e_tm: torch.Tensor,
        blocks: nn.ModuleList,
        cfg: OpticalPhysicsConfig,
        telemetry_dict: dict,
        *params,
    ):
        ctx.blocks = blocks
        ctx.cfg = cfg
        ctx.telemetry_dict = telemetry_dict
        dev_type = e_te.device.type
        ctx.amp_enabled = torch.is_autocast_enabled(dev_type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev_type) if ctx.amp_enabled else e_te.dtype

        if telemetry_dict is not None and telemetry_dict.get("measure_inv_snr", False):
            ctx.gt_in = (e_te.detach().clone(), e_tm.detach().clone())
        else:
            ctx.gt_in = None

        with torch.no_grad():
            x1, x2 = e_te, e_tm
            for blk in blocks:
                x1 = x1 + blk.f_branch(x2)
                x2 = x2 + blk.g_branch(x1)

        # Only save the FINAL chunk outputs (x1, x2) — O(1) memory instead of O(K)!
        ctx.save_for_backward(x1.detach(), x2.detach())
        return x1, x2

    @staticmethod
    def backward(ctx, grad_x1: torch.Tensor, grad_x2: torch.Tensor):
        y1, y2 = ctx.saved_tensors
        blocks = ctx.blocks
        cfg = ctx.cfg
        dev_type = y1.device.type
        amp_enabled = ctx.amp_enabled
        amp_dtype = ctx.amp_dtype

        cur_y1 = y1.detach().clone()
        cur_y2 = y2.detach().clone()
        dy1 = grad_x1.detach().clone()
        dy2 = grad_x2.detach().clone()

        param_grads: Dict[int, torch.Tensor] = {}

        for blk in reversed(blocks):
            # 1) Invert G branch: x2 = y2 - G(y1) under preserved BF16/FP16 Tensor-Core autocast!
            cur_y1_req = cur_y1.detach().requires_grad_(True)
            with torch.enable_grad(), torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
                g_out = blk.g_branch(cur_y1_req)
                g_params = [p for p in blk.g_branch.parameters() if p.requires_grad]
                grads_g = torch.autograd.grad(
                    g_out,
                    (cur_y1_req, *g_params),
                    dy2,
                    allow_unused=True,
                )
            dx1_from_g = grads_g[0]
            for p, gp in zip(g_params, grads_g[1:]):
                if gp is not None:
                    pid = id(p)
                    param_grads[pid] = gp if pid not in param_grads else param_grads[pid] + gp

            with torch.no_grad():
                inv_g = g_out.detach()
                if cfg.reversible_noisy_inv and cfg.enable_optical_noise:
                    inv_g = apply_optical_enob(inv_g, cfg, force_enable=True)
                cur_x2 = cur_y2 - inv_g.to(cur_y2.dtype)
                if dx1_from_g is not None:
                    dy1 = dy1 + dx1_from_g.to(dy1.dtype)

            # 2) Invert F branch: x1 = y1 - F(x2) under preserved BF16/FP16 Tensor-Core autocast!
            cur_x2_req = cur_x2.detach().requires_grad_(True)
            with torch.enable_grad(), torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
                f_out = blk.f_branch(cur_x2_req)
                f_params = [p for p in blk.f_branch.parameters() if p.requires_grad]
                grads_f = torch.autograd.grad(
                    f_out,
                    (cur_x2_req, *f_params),
                    dy1,
                    allow_unused=True,
                )
            dx2_from_f = grads_f[0]
            for p, fp in zip(f_params, grads_f[1:]):
                if fp is not None:
                    pid = id(p)
                    param_grads[pid] = fp if pid not in param_grads else param_grads[pid] + fp

            with torch.no_grad():
                inv_f = f_out.detach()
                if cfg.reversible_noisy_inv and cfg.enable_optical_noise:
                    inv_f = apply_optical_enob(inv_f, cfg, force_enable=True)
                cur_x1 = cur_y1 - inv_f.to(cur_y1.dtype)
                if dx2_from_f is not None:
                    dy2 = dy2 + dx2_from_f.to(dy2.dtype)

            cur_y1, cur_y2 = cur_x1, cur_x2

        # Compute reversible inversion SNR if diagnostic is active
        if ctx.gt_in is not None and ctx.telemetry_dict is not None:
            gt1, gt2 = ctx.gt_in
            sig_pow = (gt1.float().pow(2).mean() + gt2.float().pow(2).mean()).item()
            err_pow = ((gt1 - cur_y1).float().pow(2).mean() + (gt2 - cur_y2).float().pow(2).mean()).item()
            snr_db = 10.0 * math.log10((sig_pow + 1e-12) / (err_pow + 1e-12))
            ctx.telemetry_dict["last_inv_snr_db"] = snr_db

        # Map collected parameter gradients back in exact order of *params
        all_params = [p for blk in blocks for p in blk.parameters() if p.requires_grad]
        ordered_pgrads = [param_grads.get(id(p), None) for p in all_params]
        return (dy1, dy2, None, None, None, *ordered_pgrads)


class ReversibleOpticalChunk(nn.Module):
    """Wraps K Dual-Polarization (TE/TM) HoloFormer blocks in a single reversible optical chunk."""

    def __init__(self, blocks: List[nn.Module], cfg: OpticalPhysicsConfig):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.cfg = cfg
        self.telemetry: Dict[str, float] = {"measure_inv_snr": False, "last_inv_snr_db": 99.0}

    def forward(self, e_te: torch.Tensor, e_tm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # When HOLO_NO_RECOMPUTE=1 (high-VRAM GPUs like 32GB 4080S / 4090 / A100),
        # run the exact same TE/TM reversible equations via standard autograd on regular
        # training steps to avoid 2x redundant quantization+forward recomputation,
        # while STILL executing true reversible inversion whenever measure_inv_snr=True (eval & R8)!
        skip_recompute = (
            os.environ.get("HOLO_NO_RECOMPUTE", "0") == "1"
            and not self.telemetry.get("measure_inv_snr", False)
        )
        if self.training and torch.is_grad_enabled() and not skip_recompute:
            params = [p for blk in self.blocks for p in blk.parameters() if p.requires_grad]
            return _ReversibleOpticalChunkFn.apply(
                e_te, e_tm, self.blocks, self.cfg, self.telemetry, *params
            )
        else:
            x1, x2 = e_te, e_tm
            for blk in self.blocks:
                x1 = x1 + blk.f_branch(x2)
                x2 = x2 + blk.g_branch(x1)
            return x1, x2
