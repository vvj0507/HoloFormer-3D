"""
HoloFormer-3D & Baseline Transformer Language Model Architectures.

Provides a unified, strictly causal, parameter-transparent suite of models:
  - Transformer_Baseline: Standard Causal Multi-Head Self-Attention (RoPE + SDPA) + SwiGLU MLP.
  - HoloFormer3D: Native 3D Optical-Computing LLM Architecture featuring:
      * Dual-Polarization (TE/TM) Reversible Optical Residual Streams (eliminating O(L) HBM O-E-O tax)
      * Strictly Causal 4f Optical Spectral Wave Mixing (replaces dynamic QK^T / Softmax)
      * 2D Spatial 4f Fourier Parseval Outlier Spreading (crushes activation crest factor for 4-6 bit ENOB)
      * Short-Cascade N_tile x N_tile Photonic Tensor Tiles (N_tile in [64, 256], §6.4 window)
      * Dual-Timescale "Sleep-Wake" Holographic Consolidation (static 3D volume + fast 2D electronic adapters)
  - HoloFormer3D_Hybrid3to1: 3:1 interleaved Optical Wave layers + Electronic Attention layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .optical_physics import (
    Causal4fOpticalWaveMixer,
    DualTimescaleOpticalLinear,
    OpticalPhysicsConfig,
    Parseval2DFFT,
    ReversibleOpticalChunk,
    WDMSelective4fWaveMixer,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0, device=None):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    seq_len = x.shape[2]
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    """Standard Electronic Causal Multi-Head Self-Attention with RoPE & Flash/SDPA."""

    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 1024, dropout: float = 0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if seq_len > self.rope_cos.shape[0]:
            cos, sin = precompute_rope_freqs(self.head_dim, seq_len, device=x.device)
        else:
            cos, sin = self.rope_cos, self.rope_sin

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(y)


class DigitalSwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, max_seq_len: int = 1024):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, max_seq_len=max_seq_len)
        self.norm2 = RMSNorm(dim)
        self.mlp = DigitalSwiGLUMLP(dim, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Holo3DSwiGLUMLP(nn.Module):
    """3D Optical-Tile SwiGLU MLP using short-cascade photonic tiles + 2D-FFT Parseval."""

    def __init__(self, dim: int, hidden_dim: int, cfg: OpticalPhysicsConfig):
        super().__init__()
        self.w_gate_up = DualTimescaleOpticalLinear(dim, 2 * hidden_dim, cfg, use_tiled_monarch=True)
        self.w_down = DualTimescaleOpticalLinear(hidden_dim, dim, cfg, use_tiled_monarch=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class _BranchWrapper(nn.Module):
    """Wraps RMSNorm + Operator + learnable layer-scale for reversible TE/TM coupling stability."""

    def __init__(self, dim: int, op: nn.Module, init_scale: float = 0.5):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.op = op
        self.layer_scale = nn.Parameter(torch.ones(dim) * init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(self.norm(x)) * self.layer_scale


class HoloFormer3DBlock(nn.Module):
    """
    Single Dual-Polarization (TE/TM) Reversible 3D Optical Block:
      E_te' = E_te + f_branch(E_tm)   [Sequence Mixing: Causal 4f, WDM-Selective 4f, or Hybrid Attn]
      E_tm' = E_tm + g_branch(E_te')  [Channel/Spatial Mixing: 3D Optical-Tile HoloMLP]
    """

    def __init__(
        self,
        stream_dim: int,
        ffn_dim: int,
        cfg: OpticalPhysicsConfig,
        use_digital_attn: bool = False,
        n_heads: int = 8,
        max_seq_len: int = 1024,
        init_scale: float = 0.5,
    ):
        super().__init__()
        self.use_digital_attn = use_digital_attn
        if use_digital_attn:
            seq_op = CausalSelfAttention(stream_dim, n_heads, max_seq_len=max_seq_len)
        elif cfg.use_wdm_selective_4f:
            seq_op = WDMSelective4fWaveMixer(stream_dim, cfg)
        else:
            seq_op = Causal4fOpticalWaveMixer(stream_dim, cfg)

        mlp_op = Holo3DSwiGLUMLP(stream_dim, ffn_dim, cfg)

        self.f_branch = _BranchWrapper(stream_dim, seq_op, init_scale=init_scale)
        self.g_branch = _BranchWrapper(stream_dim, mlp_op, init_scale=init_scale)


@dataclass
class ModelConfig:
    arch: str = "holoformer3d"          # "transformer", "holoformer3d", "holoformer3d_hybrid"
    vocab_size: int = 50257
    max_seq_len: int = 512
    d_model: int = 512                  # Full hidden dimension (split into TE/TM = d_model/2 each in HoloFormer)
    n_layers: int = 12
    n_heads: int = 8
    ffn_dim: int = 1536                 # Standard Transformer SwiGLU hidden dim
    holo_ffn_dim: int = 1024            # Per-stream optical MLP hidden dim (must be multiple of tile_size)
    hybrid_attn_every: int = 4          # In holoformer3d_hybrid, every k-th layer uses digital attention
    optical: OpticalPhysicsConfig = field(default_factory=OpticalPhysicsConfig)

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


class UnifiedOpticalLM(nn.Module):
    """
    Unified Causal Language Model wrapper supporting both Baseline Transformer and HoloFormer-3D.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        if config.arch == "transformer":
            self.layers = nn.ModuleList(
                [
                    TransformerBlock(
                        config.d_model,
                        config.n_heads,
                        config.ffn_dim,
                        max_seq_len=config.max_seq_len,
                    )
                    for _ in range(config.n_layers)
                ]
            )
            self.chunks = None
        elif config.arch in ("holoformer3d", "holoformer3d_hybrid"):
            assert config.d_model % 2 == 0, "d_model must be even for TE/TM polarization split"
            stream_dim = config.d_model // 2
            stream_heads = max(1, config.n_heads // 2)
            while stream_dim % stream_heads != 0 and stream_heads > 1:
                stream_heads -= 1

            init_scale = 1.0 / math.sqrt(max(1, config.n_layers))
            all_blocks: List[HoloFormer3DBlock] = []
            for idx in range(config.n_layers):
                use_attn = (
                    config.arch == "holoformer3d_hybrid"
                    and ((idx + 1) % config.hybrid_attn_every == 0)
                )
                all_blocks.append(
                    HoloFormer3DBlock(
                        stream_dim=stream_dim,
                        ffn_dim=config.holo_ffn_dim,
                        cfg=config.optical,
                        use_digital_attn=use_attn,
                        n_heads=stream_heads,
                        max_seq_len=config.max_seq_len,
                        init_scale=init_scale,
                    )
                )

            k = max(1, min(config.optical.reversible_chunk_size, config.n_layers))
            self.chunks = nn.ModuleList(
                [
                    ReversibleOpticalChunk(all_blocks[i : i + k], config.optical)
                    for i in range(0, config.n_layers, k)
                ]
            )
            self.carrier_norm = RMSNorm(config.d_model)
            self.layers = None
        else:
            raise ValueError(f"Unknown arch: {config.arch}")

        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_emb(input_ids)

        if self.layers is not None:
            for layer in self.layers:
                x = layer(x)
        else:
            # Normalize optical carrier field to O(1) RMS before TE/TM split so noisy
            # 4-6 bit reversible optical subtraction avoids catastrophic cancellation!
            x = self.carrier_norm(x)
            e_te, e_tm = x.chunk(2, dim=-1)
            for chunk in self.chunks:
                e_te, e_tm = chunk(e_te, e_tm)
            x = torch.cat((e_te, e_tm), dim=-1)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
        return logits, loss

    def optical_linear_modules(self) -> List[DualTimescaleOpticalLinear]:
        return [m for m in self.modules() if isinstance(m, DualTimescaleOpticalLinear)]

    def parseval_modules(self) -> List[Parseval2DFFT]:
        return [m for m in self.modules() if isinstance(m, Parseval2DFFT)]

    def set_telemetry_tracking(self, enabled: bool):
        for m in self.optical_linear_modules():
            m.track_crest = enabled
        if self.chunks is not None:
            for ch in self.chunks:
                ch.telemetry["measure_inv_snr"] = enabled

    def collect_telemetry(self) -> Dict[str, float]:
        crest_before = [m.last_crest_before for m in self.parseval_modules() if m.last_crest_before > 0]
        crest_after = [m.last_crest_after for m in self.parseval_modules() if m.last_crest_after > 0]
        inv_snrs = []
        if self.chunks is not None:
            for ch in self.chunks:
                if ch.telemetry.get("measure_inv_snr", False):
                    inv_snrs.append(ch.telemetry.get("last_inv_snr_db", 99.0))
        writes = [m.write_cycles for m in self.optical_linear_modules()]
        wdm_mods = [m for m in self.modules() if isinstance(m, WDMSelective4fWaveMixer)]
        out = {
            "crest_before": sum(crest_before) / len(crest_before) if crest_before else 0.0,
            "crest_after": sum(crest_after) / len(crest_after) if crest_after else 0.0,
            "crest_reduction_ratio": (
                (sum(crest_before) / len(crest_before)) / (sum(crest_after) / len(crest_after) + 1e-8)
                if crest_before and crest_after
                else 1.0
            ),
            "rev_inv_snr_db": sum(inv_snrs) / len(inv_snrs) if inv_snrs else 99.0,
            "max_write_cycles": max(writes) if writes else 0,
        }
        if wdm_mods:
            out["wdm_alpha_std"] = sum(m.last_alpha_std for m in wdm_mods) / len(wdm_mods)
            out["wdm_beta_std"] = sum(m.last_beta_std for m in wdm_mods) / len(wdm_mods)
        return out

    def consolidate_all_optical_volumes(self, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        """Trigger Sleep / Exposure holographic consolidation across all DualTimescaleOpticalLinear layers."""
        mods = self.optical_linear_modules()
        if not mods:
            return {"num_layers": 0, "mean_rel_delta": 0.0, "write_cycles": 0}
        deltas = []
        for m in mods:
            res = m.consolidate_to_volume(optimizer=optimizer)
            if res["consolidated"] > 0:
                deltas.append(res["rel_delta"])
        return {
            "num_layers": len(deltas),
            "mean_rel_delta": sum(deltas) / max(1, len(deltas)),
            "write_cycles": mods[0].write_cycles if mods else 0,
        }

    def unitary_reg_loss(self) -> torch.Tensor:
        weight = self.config.optical.unitary_reg_weight
        if weight <= 0.0:
            return torch.tensor(0.0, device=self.tok_emb.weight.device)
        mods = self.optical_linear_modules()
        if not mods:
            return torch.tensor(0.0, device=self.tok_emb.weight.device)
        return weight * sum(m.unitary_penalty() for m in mods) / len(mods)

    def get_architecture_stats(self, seq_len: Optional[int] = None) -> Dict[str, float]:
        """
        Exact parameter and per-token MAC breakdown (Optical vs Electronic) for Paper §8.1 reporting.
        """
        T = seq_len or self.config.max_seq_len
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        buffer_bulk_params = sum(
            b.numel()
            for name, b in self.named_buffers()
            if name.endswith((".w1", ".w2", ".w_dense"))
        )
        total_params = trainable_params + buffer_bulk_params
        non_emb_params = total_params - self.tok_emb.weight.numel()

        # Per-token forward MACs breakdown
        opt_macs_per_tok = 0.0
        elec_macs_per_tok = 0.0

        # Embedding/LM-head electronic linear projection
        elec_macs_per_tok += self.config.d_model * self.config.vocab_size

        if self.layers is not None:
            # Standard Transformer: 100% electronic
            D = self.config.d_model
            F_dim = self.config.ffn_dim
            for _ in self.layers:
                # QKV + O projections + SwiGLU (3 matrices) + Attention QK^T & PV (2 * T * D)
                elec_macs_per_tok += (4 * D * D) + (3 * D * F_dim) + (2 * T * D)
        else:
            # HoloFormer-3D: sum exact optical vs electronic MACs across every module
            for m in self.optical_linear_modules():
                om, em = m.mac_breakdown(num_tokens=1)
                opt_macs_per_tok += om
                elec_macs_per_tok += em
            # Add 4f spectral convolution optical MACs (~ O(D log T) effective FFT/4f work)
            for m in self.modules():
                if isinstance(m, Causal4fOpticalWaveMixer):
                    # 4f Fourier optical plane multiplication: ~ 2 * dim complex mults per token in optical domain
                    # plus electronic short conv (short_kernel * dim) and 2 elementwise EOM gates
                    opt_macs_per_tok += 4 * m.dim * math.log2(max(2, 2 * T))
                    elec_macs_per_tok += (m.short_kernel + 4) * m.dim
                elif isinstance(m, WDMSelective4fWaveMixer):
                    # M parallel passive WDM 4f spectral channels + lightweight electronic WDM router (2*G*M)
                    opt_macs_per_tok += 4 * m.num_wavelengths * m.dim * math.log2(max(2, 2 * T))
                    router_macs = m.dim * (2 * m.wdm_groups * m.num_wavelengths)
                    elec_macs_per_tok += router_macs + (m.short_kernel + 4 + 2 * m.num_wavelengths) * m.dim
                elif isinstance(m, CausalSelfAttention):
                    D_s = m.dim
                    elec_macs_per_tok += (4 * D_s * D_s) + (2 * T * D_s)

        total_macs = opt_macs_per_tok + elec_macs_per_tok
        return {
            "total_params": float(total_params),
            "trainable_params": float(trainable_params),
            "static_optical_bulk_params": float(buffer_bulk_params),
            "non_emb_params": float(non_emb_params),
            "opt_macs_per_tok_fwd": float(opt_macs_per_tok),
            "elec_macs_per_tok_fwd": float(elec_macs_per_tok),
            "optical_mac_fraction": float(opt_macs_per_tok / max(1.0, total_macs)),
            "reversible_chunk_k": float(self.config.optical.reversible_chunk_size if self.chunks is not None else 1),
        }
