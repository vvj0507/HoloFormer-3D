"""
Resumable Training, Sleep-Wake Consolidation Scheduler & Physical Stress-Test Engine.

Designed for Google Colab (~200 Compute Units, A100/L4) with automatic Drive
checkpointing, zero-loss resume after disconnects, and local CPU smoke testing.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .energy_model import (
    DEFAULT_PROFILES,
    compute_training_j_per_token,
    interpolate_tokens_to_loss,
)
from .models import ModelConfig, UnifiedOpticalLM
from .optical_physics import OpticalPhysicsConfig, Parseval2DFFT, compute_crest_factor, apply_optical_enob


@dataclass
class TrainPreset:
    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    holo_n_layers: int
    n_heads: int
    ffn_dim: int
    holo_ffn_dim: int
    tile_size: int
    boundary_rank: int
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    max_steps: int
    eval_interval: int
    eval_batches: int
    ckpt_interval: int
    lr: float
    min_lr: float
    warmup_steps: int
    sleep_wake_interval: int
    reversible_chunk_k: int
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def total_tokens(self) -> int:
        return self.tokens_per_step * self.max_steps

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tokens_per_step"] = self.tokens_per_step
        d["total_tokens"] = self.total_tokens
        return d


PRESETS: Dict[str, TrainPreset] = {
    # Runs in ~45-60 seconds on 2-core CPU to verify zero bugs across all 9 runs
    "SMOKE_CPU": TrainPreset(
        name="SMOKE_CPU",
        vocab_size=256,
        d_model=128,
        n_layers=4,
        holo_n_layers=4,
        n_heads=4,
        ffn_dim=256,
        holo_ffn_dim=128,
        tile_size=32,
        boundary_rank=16,
        seq_len=64,
        micro_batch_size=8,
        grad_accum_steps=1,
        max_steps=30,
        eval_interval=10,
        eval_batches=4,
        ckpt_interval=15,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=5,
        sleep_wake_interval=10,
        reversible_chunk_k=2,
    ),
    # ~60-65M matched params, ~150M tokens/run -> ~40-55 CU total on Colab L4 (or ~25 CU on A100)
    "L4_50M": TrainPreset(
        name="L4_50M",
        vocab_size=50257,
        d_model=512,
        n_layers=12,
        holo_n_layers=16,        # Reversible TE/TM allows deeper optical stack at O(1) chunk VRAM!
        n_heads=8,
        ffn_dim=1408,
        holo_ffn_dim=2048,       # 16 blocks of N_tile=128 per stream -> ~62M matched total params!
        tile_size=128,           # Inside Paper §6.4 sweet spot N in [100, 300]
        boundary_rank=32,
        seq_len=512,
        micro_batch_size=16,
        grad_accum_steps=4,      # 32,768 tokens / step
        max_steps=4500,          # ~147M tokens / run
        eval_interval=250,
        eval_batches=32,
        ckpt_interval=500,
        lr=6e-4,
        min_lr=6e-5,
        warmup_steps=200,
        sleep_wake_interval=250, # 18 holographic exposures across full pretraining!
        reversible_chunk_k=4,
    ),
    # ~100-124M GPT-2 Small matched scale, ~300M tokens/run -> ~90-130 CU total on Colab A100 (safely < 200 CU!)
    "A100_124M": TrainPreset(
        name="A100_124M",
        vocab_size=50257,
        d_model=768,
        n_layers=12,
        holo_n_layers=24,        # 24 reversible optical layers (6 chunks of K=4) matching GPT-2 Small capacity!
        n_heads=12,
        ffn_dim=2048,
        holo_ffn_dim=3072,       # 16 blocks of N_tile=192 per TE/TM stream -> ~98M matched total params!
        tile_size=192,           # Dead center of Paper §6.4 sweet spot N in [100, 300]!
        boundary_rank=48,
        seq_len=512,
        micro_batch_size=32,
        grad_accum_steps=4,      # 65,536 tokens / step
        max_steps=4600,          # ~301M tokens / run
        eval_interval=250,
        eval_batches=40,
        ckpt_interval=500,
        lr=5e-4,
        min_lr=5e-5,
        warmup_steps=250,
        sleep_wake_interval=250, # 18 exposures -> R = 16.4M tokens / write!
        reversible_chunk_k=4,
    ),
}


def build_experiment_suite(preset: TrainPreset) -> List[Tuple[str, str, ModelConfig]]:
    """
    Constructs the complete 8-run controlled training suite (R0-R7) directly mapped
    to paper-zh.docx hypotheses. (R8 is the post-training physical stress sweep.)
    """
    base_opt = OpticalPhysicsConfig(
        enable_optical_noise=False,
        enob_bits=16.0,
        block_fp_size=64,
        include_poisson_shot=True,
        fwd_bwd_drift=0.0,
        use_2d_fft_parseval=True,
        tile_size=preset.tile_size,
        unitary_reg_weight=0.0,
        sleep_wake_mode=False,
        frozen_bulk_only=False,
        boundary_rank=preset.boundary_rank,
        pcm_write_bits=6.0,
        pcm_write_asymmetry=0.15,
        pcm_write_noise=0.015,
        reversible_chunk_size=preset.reversible_chunk_k,
        reversible_noisy_inv=False,
    )

    def make_cfg(arch: str, **opt_overrides) -> ModelConfig:
        opt = copy.deepcopy(base_opt)
        for k, v in opt_overrides.items():
            setattr(opt, k, v)
        return ModelConfig(
            arch=arch,
            vocab_size=preset.vocab_size,
            max_seq_len=preset.seq_len,
            d_model=preset.d_model,
            n_layers=preset.n_layers if arch == "transformer" else preset.holo_n_layers,
            n_heads=preset.n_heads,
            ffn_dim=preset.ffn_dim,
            holo_ffn_dim=preset.holo_ffn_dim,
            hybrid_attn_every=4,
            optical=opt,
        )

    return [
        (
            "R0_Transformer_Baseline",
            "Standard Causal Transformer (Digital BF16 GPU Reference)",
            make_cfg("transformer"),
        ),
        (
            "R1_HoloFormer3D_Ideal",
            "Pure 3D-Optical HoloFormer-3D (4f Wave + 2D-FFT + N=128 Tiles + Rev-TE/TM, Ideal)",
            make_cfg("holoformer3d"),
        ),
        (
            "R2_HoloFormer3D_Hybrid3to1",
            "Hybrid 3:1 HoloFormer-3D (75% Optical 4f Wave + 25% Digital Attention, Ideal)",
            make_cfg("holoformer3d_hybrid"),
        ),
        (
            "R3_HoloFormer3D_ENOB6_BFP",
            "HoloFormer-3D Physical (6-bit ENOB Shot Noise + 2D-FFT + BFP + 2% Drift)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                reversible_noisy_inv=True,
            ),
        ),
        (
            "R4_HoloFormer3D_ENOB4_BFP",
            "HoloFormer-3D Physical (4-bit ENOB Shot Noise + 2D-FFT + BFP)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=4.0,
                block_fp_size=64,
                fwd_bwd_drift=0.0,
                use_2d_fft_parseval=True,
                reversible_noisy_inv=True,
            ),
        ),
        (
            "R5_HoloFormer3D_ENOB4_NoFFT",
            "Ablation: 4-bit ENOB WITHOUT 2D-FFT Parseval & Block-FP (Naive Optical Fixed-Point)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=4.0,
                block_fp_size=0,           # Naive per-tensor fixed point without block scaling!
                fwd_bwd_drift=0.0,
                use_2d_fft_parseval=False, # Disable 2D-FFT Parseval outlier spreading!
                reversible_noisy_inv=True,
            ),
        ),
        (
            "R6_HoloFormer3D_SleepWake",
            "Core Algorithm: Dual-Timescale Sleep-Wake Holographic Consolidation (6-bit PCM, ~18 writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=True,
            ),
        ),
        (
            "R7_HoloFormer3D_FrozenBulk",
            "Lower-Bound Ablation: 100% Frozen 3D Optical Reservoir + Boundary Adapters (0 writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=False,
                frozen_bulk_only=True,
                reversible_noisy_inv=True,
            ),
        ),
        # --- HoloFormer-3D v2 Breakthrough Suite (R9-R12) ---
        (
            "R9_WDM_Selective4f_Ideal",
            "v2 Architecture: WDM Input-Selective 4f ('Optical Mamba', 4 passive wavelengths, Ideal)",
            make_cfg(
                "holoformer3d",
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
            ),
        ),
        (
            "R10_SleepWake_PAT_6bit",
            "v2 Algorithm: Asymmetric PAT-Sleep-Wake (6-bit Noisy+2% Drift Optical Fwd + Clean PAT Bwd, 17 PCM Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
            ),
        ),
        (
            "R11_WDM_Selective4f_PAT_6bit",
            "v2 Flagship: WDM-Selective 4f + 2D-FFT + Asymmetric PAT-Sleep-Wake (6-bit ENOB + 2% Drift, 17 PCM Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
            ),
        ),
        (
            "R12_WDM_Selective4f_PAT_4bit",
            "v2 Extreme 4-bit Sweet-Spot: WDM-Selective 4f + 2D-FFT + Asymmetric PAT-Sleep-Wake (4-bit ENOB + 2% Drift, 17 Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=4.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
            ),
        ),
        (
            "R13_WDM_Selective4f_EFPAT_4bit",
            "v3 Error-Feedback 4-bit Sweet-Spot: WDM-Selective 4f + 2D-FFT + EF-PAT-Sleep-Wake (4-bit ENOB + 4-bit PCM + 2% Drift, 17 Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=4.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=4.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
                sleep_wake_error_feedback=True,
                sleep_wake_ef_damping=1.0,
            ),
        ),
        (
            "R14_SOI_GSST_RealPhysics",
            "v3 Real 220nm SOI Device Co-Sim (Lossy GSST k_c=0.35, 5.43dB Loss + 2K MRR Xtalk -17.7dB, 17 Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
                soi_pcm_material="gsst",
                soi_pcm_write_jitter=0.008,
                soi_pcm_pat_lut=True,
                soi_wdm_crosstalk_temp_k=2.0,
            ),
        ),
        (
            "R15_SOI_Sb2Se3_RealPhysics",
            "v3 Real 220nm SOI Device Co-Sim (Low-Loss Sb2Se3 k_c=1e-4, 0.0036dB Loss + 2K MRR Xtalk -17.7dB, 17 Writes)",
            make_cfg(
                "holoformer3d",
                enable_optical_noise=True,
                enob_bits=6.0,
                block_fp_size=64,
                fwd_bwd_drift=0.02,
                use_2d_fft_parseval=True,
                sleep_wake_mode=True,
                frozen_bulk_only=False,
                pcm_write_bits=6.0,
                pcm_write_asymmetry=0.15,
                pcm_write_noise=0.015,
                reversible_noisy_inv=False,
                pat_asymmetric_backward=True,
                use_wdm_selective_4f=True,
                wdm_wavelengths=4,
                wdm_routing_groups=8,
                wdm_static_kernels=True,
                soi_pcm_material="sb2se3",
                soi_pcm_write_jitter=0.008,
                soi_pcm_pat_lut=True,
                soi_wdm_crosstalk_temp_k=2.0,
            ),
        ),
    ]


class MemmapTokenDataset:
    """Fast zero-overhead uint16 memory-mapped token dataset for Colab & local training."""

    def __init__(self, bin_path: str, seq_len: int):
        self.bin_path = str(bin_path)
        self.seq_len = seq_len
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        assert self.n_tokens > seq_len + 2, f"Dataset too small: {self.n_tokens}"

    def sample_batch(self, batch_size: int, device: torch.device, rng: np.random.Generator):
        ix = rng.integers(0, self.n_tokens - self.seq_len - 1, size=(batch_size,))
        x = np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix], axis=0)
        y = np.stack([self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64) for i in ix], axis=0)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


def generate_synthetic_corpus(out_dir: str, vocab_size: int = 256, n_train: int = 200_000, n_val: int = 20_000):
    """
    Generates a non-trivial structured synthetic sequence corpus (combining
    hierarchical copy/induction patterns + Markov transitions + long-range brackets)
    for fast CPU smoke testing with meaningful learnable loss drop!
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    def make_split(n: int) -> np.ndarray:
        arr = np.zeros(n, dtype=np.uint16)
        # Transition table for bigram/trigram + periodic associative recall motifs
        trans = rng.integers(0, vocab_size, size=(vocab_size, 4), dtype=np.uint16)
        cur = 1
        i = 0
        while i < n:
            if i + 16 < n and rng.random() < 0.25:
                # Associative key-value motif with distance 8 (tests sequence mixing!)
                k = int(rng.integers(10, vocab_size - 10))
                v = (k * 7 + 13) % vocab_size
                motif = [2, k, v, 3, (k + 1) % vocab_size, (k + 2) % vocab_size, 4, k, v, 5]
                end = min(n, i + len(motif))
                arr[i:end] = motif[: end - i]
                cur = int(arr[end - 1])
                i = end
            else:
                nxt = int(trans[cur, rng.integers(0, 4)])
                arr[i] = nxt
                cur = nxt
                i += 1
        return arr

    train_path = os.path.join(out_dir, "train.bin")
    val_path = os.path.join(out_dir, "val.bin")
    make_split(n_train).tofile(train_path)
    make_split(n_val).tofile(val_path)
    return train_path, val_path


def get_cosine_lr(step: int, preset: TrainPreset, steps_since_sleep: int = 9999) -> float:
    if step < preset.warmup_steps:
        base_lr = preset.lr * float(step + 1) / float(max(1, preset.warmup_steps))
    else:
        progress = float(step - preset.warmup_steps) / float(max(1, preset.max_steps - preset.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        base_lr = preset.min_lr + 0.5 * (preset.lr - preset.min_lr) * (1.0 + math.cos(math.pi * progress))

    # Gentle warm re-entry right after Sleep-Wake consolidation to prevent shock
    post_ramp = min(15, max(2, preset.sleep_wake_interval // 10))
    if steps_since_sleep < post_ramp:
        ramp = 0.25 + 0.75 * (float(steps_since_sleep + 1) / float(post_ramp))
        base_lr *= ramp
    return base_lr


@torch.no_grad()
def evaluate_model(
    model: UnifiedOpticalLM,
    val_ds: MemmapTokenDataset,
    preset: TrainPreset,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    model.set_telemetry_tracking(True)
    rng = np.random.default_rng(12345)  # Deterministic eval batches across all models!
    losses = []
    for _ in range(preset.eval_batches):
        x, y = val_ds.sample_batch(preset.micro_batch_size, device, rng)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    tel = model.collect_telemetry()
    model.set_telemetry_tracking(False)
    model.train()
    mean_loss = float(np.mean(losses))
    return {
        "val_loss": mean_loss,
        "val_ppl": float(math.exp(min(mean_loss, 20.0))),
        **tel,
    }


def train_single_run(
    run_id: str,
    description: str,
    model_cfg: ModelConfig,
    preset: TrainPreset,
    train_ds: MemmapTokenDataset,
    val_ds: MemmapTokenDataset,
    out_dir: str,
    device: Optional[torch.device] = None,
    seed: int = 1337,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    """
    Runs (or resumes!) a single controlled training experiment and saves full
    metrics, energy accounting, and latest checkpoint to `out_dir/run_id/`.
    """
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    ckpt_path = run_dir / "ckpt_latest.pt"

    if result_path.exists():
        with open(result_path, "r") as f:
            existing = json.load(f)
        if existing.get("completed", False):
            if progress_cb:
                progress_cb(f"[{run_id}] Already completed (val_loss={existing['final_val_loss']:.4f}), skipping.")
            return existing

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = UnifiedOpticalLM(model_cfg).to(device)
    arch_stats = model.get_architecture_stats(seq_len=preset.seq_len)

    # AdamW with decoupled weight decay (no decay on 1D norms/biases/resonator params)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": preset.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=preset.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    start_step = 0
    eval_history: List[Dict[str, float]] = []
    train_history: List[Dict[str, float]] = []
    consolidation_events: List[Dict[str, float]] = []
    elapsed_sec = 0.0
    steps_since_sleep = 9999

    # Auto-resume from checkpoint if present
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        eval_history = ckpt.get("eval_history", [])
        train_history = ckpt.get("train_history", [])
        consolidation_events = ckpt.get("consolidation_events", [])
        elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        steps_since_sleep = int(ckpt.get("steps_since_sleep", 9999))
        # Advance RNG deterministically
        rng = np.random.default_rng(seed + start_step)
        if progress_cb:
            progress_cb(f"[{run_id}] Resumed from step {start_step}/{preset.max_steps}")

    # Step 0 initial eval if starting fresh
    if start_step == 0:
        ev0 = evaluate_model(model, val_ds, preset, device, use_amp)
        ev0["step"] = 0
        ev0["tokens"] = 0
        eval_history.append(ev0)
        if progress_cb:
            progress_cb(
                f"[{run_id}] Start | params={arch_stats['total_params']/1e6:.2f}M "
                f"(train={arch_stats['trainable_params']/1e6:.2f}M, optMAC={arch_stats['optical_mac_fraction']*100:.1f}%) "
                f"| init_val_loss={ev0['val_loss']:.4f}"
            )

    model.train()
    t0 = time.time()

    for step in range(start_step + 1, preset.max_steps + 1):
        steps_since_sleep += 1
        lr = get_cosine_lr(step - 1, preset, steps_since_sleep=steps_since_sleep)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        # Enable reversible inversion SNR measurement right before eval steps
        measure_rev = (step % preset.eval_interval == 0) or (step == preset.max_steps)
        if measure_rev:
            model.set_telemetry_tracking(True)

        for _ in range(preset.grad_accum_steps):
            x, y = train_ds.sample_batch(preset.micro_batch_size, device, rng)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
                reg = model.unitary_reg_loss()
                total_loss = (loss + reg) / float(preset.grad_accum_steps)
            total_loss.backward()
            step_loss += float(loss.item()) / float(preset.grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip).item())
        optimizer.step()

        rev_snr_this_step = 99.0
        if measure_rev:
            rev_snr_this_step = model.collect_telemetry()["rev_inv_snr_db"]
            model.set_telemetry_tracking(False)

        tokens_seen = step * preset.tokens_per_step

        # Trigger Dual-Timescale Sleep-Wake Holographic Consolidation every R steps!
        if (
            model_cfg.optical.sleep_wake_mode
            and not model_cfg.optical.frozen_bulk_only
            and (step % preset.sleep_wake_interval == 0)
            and (step < preset.max_steps)
        ):
            ev_before = evaluate_model(model, val_ds, preset, device, use_amp)
            cons = model.consolidate_all_optical_volumes(optimizer=optimizer)
            ev_after = evaluate_model(model, val_ds, preset, device, use_amp)
            steps_since_sleep = 0
            consolidation_events.append(
                {
                    "step": step,
                    "tokens": tokens_seen,
                    "write_cycle": cons["write_cycles"],
                    "mean_rel_delta": cons["mean_rel_delta"],
                    "val_loss_before": ev_before["val_loss"],
                    "val_loss_after": ev_after["val_loss"],
                    "loss_shock": ev_after["val_loss"] - ev_before["val_loss"],
                }
            )
            if progress_cb:
                progress_cb(
                    f"[{run_id}] SLEEP-WAKE Exposure #{cons['write_cycles']} @ step {step}: "
                    f"rel_delta={cons['mean_rel_delta']:.3f}, "
                    f"val_loss {ev_before['val_loss']:.4f} -> {ev_after['val_loss']:.4f}"
                )

        if step % max(1, preset.eval_interval // 2) == 0 or step == preset.max_steps:
            train_history.append(
                {
                    "step": step,
                    "tokens": tokens_seen,
                    "train_loss": step_loss,
                    "lr": lr,
                    "grad_norm": grad_norm,
                }
            )

        if step % preset.eval_interval == 0 or step == preset.max_steps:
            ev = evaluate_model(model, val_ds, preset, device, use_amp)
            ev["step"] = step
            ev["tokens"] = tokens_seen
            ev["train_loss"] = step_loss
            ev["rev_inv_snr_db"] = rev_snr_this_step
            eval_history.append(ev)
            dt = elapsed_sec + (time.time() - t0)
            tok_s = (step - start_step) * preset.tokens_per_step / max(1e-3, time.time() - t0)
            if progress_cb:
                progress_cb(
                    f"[{run_id}] step {step:5d}/{preset.max_steps} | tok={tokens_seen/1e6:6.2f}M | "
                    f"train={step_loss:.4f} val={ev['val_loss']:.4f} ppl={ev['val_ppl']:.2f} | "
                    f"crest={ev['crest_before']:.2f}->{ev['crest_after']:.2f} | "
                    f"revSNR={rev_snr_this_step:.1f}dB | {tok_s/1e3:.1f}k tok/s ({dt/60:.1f}m)"
                )

        if step % preset.ckpt_interval == 0 or step == preset.max_steps:
            cur_elapsed = elapsed_sec + (time.time() - t0)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "eval_history": eval_history,
                    "train_history": train_history,
                    "consolidation_events": consolidation_events,
                    "elapsed_sec": cur_elapsed,
                    "steps_since_sleep": steps_since_sleep,
                },
                ckpt_path,
            )

    total_elapsed = elapsed_sec + (time.time() - t0)
    final_eval = eval_history[-1]
    best_val_loss = min(e["val_loss"] for e in eval_history)

    # Determine empirical write cycles
    if model_cfg.arch == "transformer":
        emp_writes = preset.max_steps
    elif model_cfg.optical.frozen_bulk_only:
        emp_writes = 0
    elif model_cfg.optical.sleep_wake_mode:
        emp_writes = max(1, len(consolidation_events))
    else:
        # Non-Sleep-Wake optical model updates optical bulk weights every step!
        emp_writes = preset.max_steps

    # Compute coupled Paper Eq. (2) end-to-end J/Token across all hardware profiles!
    enob_for_energy = model_cfg.optical.enob_bits if model_cfg.optical.enable_optical_noise else 6.0
    energy_profiles = {}
    for pname, prof in DEFAULT_PROFILES.items():
        energy_profiles[pname] = compute_training_j_per_token(
            arch_stats=arch_stats,
            profile=prof,
            n_tile=model_cfg.optical.tile_size,
            enob_bits=enob_for_energy,
            total_train_tokens=preset.total_tokens,
            write_cycles=emp_writes,
            d_model=preset.d_model,
            n_layers=model_cfg.n_layers,
            sleep_wake_mode=model_cfg.optical.sleep_wake_mode,
            is_digital_baseline=(model_cfg.arch == "transformer"),
        )

    result = {
        "run_id": run_id,
        "description": description,
        "completed": True,
        "preset": preset.to_dict(),
        "model_config": model_cfg.to_dict(),
        "arch_stats": arch_stats,
        "final_val_loss": final_eval["val_loss"],
        "final_val_ppl": final_eval["val_ppl"],
        "best_val_loss": best_val_loss,
        "empirical_write_cycles": emp_writes,
        "total_tokens": preset.total_tokens,
        "elapsed_sec": total_elapsed,
        "eval_history": eval_history,
        "train_history": train_history,
        "consolidation_events": consolidation_events,
        "energy_profiles": energy_profiles,
    }

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


def run_physical_stress_sweep(
    base_model_cfg: ModelConfig,
    ckpt_path: Optional[str],
    val_ds: MemmapTokenDataset,
    preset: TrainPreset,
    out_dir: str,
    device: Optional[torch.device] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    """
    R8 Physical Boundary Stress Sweep (Paper §4.4, §5.1-§5.3):
      1. Reversible Depth K x ENOB b Phase-Transition Matrix (Reconstruction SNR & Grad Cosine)
      2. Forward/Backward Thermal Drift delta Tolerance Curve (Grad Cosine & 25-step Loss Divergence)
      3. Parseval 2D-FFT Heavy-Tailed Outlier Crushing Curve (Crest Factor & 4-bit Quantization MSE)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stress_path = Path(out_dir) / "R8_Physical_Stress_Sweep.json"
    if stress_path.exists():
        with open(stress_path, "r") as f:
            return json.load(f)

    rng = np.random.default_rng(777)
    x_probe, y_probe = val_ds.sample_batch(min(8, preset.micro_batch_size), device, rng)

    # Load base state dict if provided
    base_state = None
    base_k = int(base_model_cfg.optical.reversible_chunk_size)
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        base_state = ckpt["model"]

    def _remap_chunk_state(sd: Dict[str, torch.Tensor], k_old: int, k_new: int) -> Dict[str, torch.Tensor]:
        """Remap chunks.{c}.blocks.{j}.* keys cleanly when changing reversible chunk depth K."""
        if sd is None or k_old == k_new:
            return sd
        remapped = {}
        for key, val in sd.items():
            if key.startswith("chunks."):
                parts = key.split(".")
                # chunks.<c>.blocks.<j>.<rest...>
                if len(parts) >= 5 and parts[2] == "blocks":
                    c_old = int(parts[1])
                    j_old = int(parts[3])
                    layer_idx = c_old * k_old + j_old
                    c_new = layer_idx // k_new
                    j_new = layer_idx % k_new
                    new_key = ".".join(["chunks", str(c_new), "blocks", str(j_new), *parts[4:]])
                    remapped[new_key] = val
                    continue
            remapped[key] = val
        return remapped

    # Helper to compute exact FP32 noiseless reference gradients on probe batch
    ref_cfg = copy.deepcopy(base_model_cfg)
    ref_cfg.optical.enable_optical_noise = False
    ref_cfg.optical.fwd_bwd_drift = 0.0
    ref_cfg.optical.reversible_chunk_size = 1
    ref_cfg.optical.reversible_noisy_inv = False
    ref_model = UnifiedOpticalLM(ref_cfg).to(device)
    if base_state is not None:
        ref_model.load_state_dict(_remap_chunk_state(base_state, base_k, 1), strict=True)
    ref_model.train()
    ref_model.zero_grad(set_to_none=True)
    _, ref_loss = ref_model(x_probe, y_probe)
    ref_loss.backward()
    # Map reference grads by canonical layer-indexed parameter name (chunk-K agnostic!)
    def _canonical_param_name(name: str, k_val: int) -> str:
        if name.startswith("chunks."):
            parts = name.split(".")
            if len(parts) >= 5 and parts[2] == "blocks":
                l_idx = int(parts[1]) * k_val + int(parts[3])
                return f"layer.{l_idx}." + ".".join(parts[4:])
        return name

    ref_grads = {
        _canonical_param_name(n, 1): p.grad.detach().float().clone()
        for n, p in ref_model.named_parameters()
        if p.grad is not None
    }

    def grad_cosine_vs_ref(model: UnifiedOpticalLM, k_val: int) -> float:
        dot, n1, n2 = 0.0, 0.0, 0.0
        for n, p in model.named_parameters():
            cn = _canonical_param_name(n, k_val)
            if p.grad is not None and cn in ref_grads:
                g1 = p.grad.detach().float()
                g2 = ref_grads[cn]
                dot += float((g1 * g2).sum().item())
                n1 += float((g1 * g1).sum().item())
                n2 += float((g2 * g2).sum().item())
        return dot / (math.sqrt(n1 * n2) + 1e-12)

    # --- Probe 1: Reversible Depth K x ENOB b Phase Transition ---
    nl = base_model_cfg.n_layers
    k_list = sorted(list(set([1, 2, min(4, nl), min(8, nl), nl])))
    enob_list = [3.0, 4.0, 5.0, 6.0, 8.0, 16.0]
    rev_matrix = []
    if progress_cb:
        progress_cb("[R8] Running Probe 1: Reversible Depth K x ENOB b Matrix...")
    for k in k_list:
        remapped_sd = _remap_chunk_state(base_state, base_k, k) if base_state is not None else None
        for b in enob_list:
            cfg = copy.deepcopy(ref_cfg)
            cfg.optical.reversible_chunk_size = k
            cfg.optical.enable_optical_noise = (b < 16.0)
            cfg.optical.enob_bits = b
            cfg.optical.reversible_noisy_inv = (b < 16.0)
            m = UnifiedOpticalLM(cfg).to(device)
            if remapped_sd is not None:
                m.load_state_dict(remapped_sd, strict=True)
            m.train()
            m.set_telemetry_tracking(True)
            m.zero_grad(set_to_none=True)
            torch.manual_seed(100)
            _, l_val = m(x_probe, y_probe)
            l_val.backward()
            tel = m.collect_telemetry()
            cos_sim = grad_cosine_vs_ref(m, k)
            rev_matrix.append(
                {
                    "k_depth": k,
                    "enob_bits": b,
                    "rev_inv_snr_db": tel["rev_inv_snr_db"],
                    "grad_cosine": cos_sim,
                    "probe_loss": float(l_val.item()),
                }
            )

    # --- Probe 2: Forward/Backward Thermal Drift delta Sweep (§5.3) ---
    drift_list = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40]
    drift_curve = []
    if progress_cb:
        progress_cb("[R8] Running Probe 2: Forward-Backward Drift W_bwd != W_fwd^T Sweep...")
    k_p2 = int(preset.reversible_chunk_k)
    remapped_p2 = _remap_chunk_state(base_state, base_k, k_p2) if base_state is not None else None
    for delta in drift_list:
        cfg = copy.deepcopy(ref_cfg)
        cfg.optical.enable_optical_noise = True
        cfg.optical.enob_bits = 6.0
        cfg.optical.fwd_bwd_drift = delta
        cfg.optical.reversible_chunk_size = k_p2
        m = UnifiedOpticalLM(cfg).to(device)
        if remapped_p2 is not None:
            m.load_state_dict(remapped_p2, strict=True)
        m.train()
        m.zero_grad(set_to_none=True)
        torch.manual_seed(200)
        _, l0 = m(x_probe, y_probe)
        l0.backward()
        cos_sim = grad_cosine_vs_ref(m, k_p2)

        # Run 20 adaptation steps to measure short-horizon training stability under persistent drift
        opt = torch.optim.AdamW(m.parameters(), lr=preset.lr * 0.5)
        l_end = float(l0.item())
        for s in range(20):
            xb, yb = val_ds.sample_batch(min(8, preset.micro_batch_size), device, rng)
            opt.zero_grad(set_to_none=True)
            _, ls = m(xb, yb)
            ls.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            l_end = float(ls.item())

        drift_curve.append(
            {
                "drift_delta": delta,
                "grad_cosine": cos_sim,
                "loss_start": float(l0.item()),
                "loss_after_20steps": l_end,
            }
        )

    # --- Probe 3: Parseval 2D-FFT Outlier Crushing & 4-bit ENOB MSE ---
    if progress_cb:
        progress_cb("[R8] Running Probe 3: Parseval 2D-FFT Outlier Crushing Stress Test...")
    parseval_curve = []
    p2d = Parseval2DFFT(preset.d_model // 2, tile_size=preset.tile_size).to(device)
    cfg_4bit = OpticalPhysicsConfig(enable_optical_noise=True, enob_bits=4.0, block_fp_size=0, include_poisson_shot=True)
    for spike_amp in [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]:
        torch.manual_seed(300)
        z = torch.randn(16, 64, preset.d_model // 2, device=device)
        # Inject realistic LLM channel outliers into 2% of channels
        n_out = max(1, (preset.d_model // 2) // 50)
        z[..., :n_out] *= spike_amp

        crest_raw = compute_crest_factor(z)
        z_fft = p2d(z, track_crest=False)
        crest_fft = compute_crest_factor(z_fft)

        # Quantize raw vs FFT-transformed field at naive 4-bit optical fixed-point, then invert FFT
        q_raw = apply_optical_enob(z, cfg_4bit, force_enable=True)
        mse_raw = float(F.mse_loss(q_raw, z).item())
        rel_err_raw = float((q_raw - z).norm().item() / (z.norm().item() + 1e-8))

        q_fft = apply_optical_enob(z_fft, cfg_4bit, force_enable=True)
        # DHT2D is self-inverse!
        q_fft_inv = p2d(q_fft, track_crest=False)
        mse_fft = float(F.mse_loss(q_fft_inv, z).item())
        rel_err_fft = float((q_fft_inv - z).norm().item() / (z.norm().item() + 1e-8))

        parseval_curve.append(
            {
                "outlier_spike_amp": spike_amp,
                "crest_raw": crest_raw,
                "crest_after_2d_fft": crest_fft,
                "crest_reduction_x": crest_raw / max(1e-6, crest_fft),
                "rel_l2_err_raw_4bit": rel_err_raw,
                "rel_l2_err_fft_4bit": rel_err_fft,
                "error_reduction_x": rel_err_raw / max(1e-6, rel_err_fft),
            }
        )

    out = {
        "rev_depth_enob_matrix": rev_matrix,
        "fwd_bwd_drift_curve": drift_curve,
        "parseval_outlier_curve": parseval_curve,
    }
    with open(stress_path, "w") as f:
        json.dump(out, f, indent=2)
    return out
