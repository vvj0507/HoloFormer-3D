"""
End-to-End Optical/Electronic Energy Amortization Model (Paper Eq. 2 & Appendix A Table 2).

Faithfully reproduces the exact analytical formulas and parameter ranges from:
"从 GPU 矩阵乘加到光/全息张量计算：大模型训练的端到端边界分析" (paper-zh.docx)

Couples theoretical device physics (Eq. 2) with EMPIRICAL training telemetry from
HoloFormer-3D vs Transformer experiments:
  - Actual optical vs electronic MAC split per token
  - Actual tile dimension N_tile & cascade loss eta_opt(N_tile)
  - Actual ENOB b (Walden FoM * 2^b & shot noise 2^(2b))
  - Actual empirical Sleep-Wake write reuse R = total_tokens / write_cycles
  - Actual reversible chunk factor K reducing §6.5 O-E-O HBM activation round-trip tax
  - Actual empirical tokens T(L*) to reach Iso-Loss target L* (§8.1 Mandatory Reporting Protocol)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class HardwareProfile:
    """Device parameters directly matching Paper Appendix A Table 2."""

    name: str
    arch_type: str               # "digital_h100", "digital_3nm_asic", "mzi_thermal", "mzi_pcm_unitary", "mzi_pcm_svd", "non_cascaded_wdm_3d"
    eta_wpe: float = 0.15        # Laser wall-plug efficiency (0.10-0.25)
    eta_pd: float = 0.80         # Photodetector quantum efficiency (0.70-0.90)
    h_omega_j: float = 1.28e-19  # Photon energy at 1550 nm (J)
    cascade_db_per_stage: float = 0.1  # 0.1 dB/stage unitary MZI; 0.2 dB SVD; 0.0 for constant-loss 3D/WDM
    const_loss_db: float = 0.0   # 10.0 dB for non-cascaded WDM / 3D free-space constant loss
    adc_fom_w_fj: float = 20.0   # ADC Walden FoM (fJ/conv-step): 10-50 (1-10 GS/s), 30-100 (50 GS/s)
    tia_overhead_pj: float = 0.3 # TIA + driver per conversion (pJ)
    e_mod_pj: float = 1.0        # Modulator + DAC energy per symbol (pJ): 0.2-1 (mod) + DAC -> 1-4 pJ
    p_bias_mw: float = 0.0       # Static bias per phase shifter (5 mW thermo-optic; 0 mW PCM/MEMS/3D hologram)
    bias_shifters_per_mac: float = 1.0  # 1 for unitary MZI, 2 for SVD
    f_clk_ghz: float = 50.0      # Clock rate (10-50 GS/s)
    e_write_pj: float = 500.0    # On-chip PCM / hologram write energy per element (10 pJ - 10 nJ)
    e_dig_arith_fj: float = 25.0 # 3nm digital FP8/INT8 arithmetic MAC (10-50 fJ)
    e_dig_sys_pj: float = 0.70   # Digital system-level MAC incl. HBM/interconnect (H100 ~ 0.7 pJ/MAC)
    e_oeo_hbm_pj_per_elem: float = 12.0  # O->E->ADC->HBM->DAC->E->O round-trip cost per stored activation element


DEFAULT_PROFILES: Dict[str, HardwareProfile] = {
    "H100_Digital_Sys": HardwareProfile(
        name="H100 Digital (System 0.7 pJ/MAC)",
        arch_type="digital_h100",
        e_dig_sys_pj=0.70,
    ),
    "3nm_ASIC_Sys": HardwareProfile(
        name="3nm Digital ASIC (System 0.35 pJ/MAC)",
        arch_type="digital_3nm_asic",
        e_dig_sys_pj=0.35,
    ),
    "MZI_Thermal_SVD": HardwareProfile(
        name="Thermo-Optic MZI SVD (5 mW bias, 0.2 dB/stage)",
        arch_type="mzi_thermal",
        cascade_db_per_stage=0.2,
        p_bias_mw=5.0,
        bias_shifters_per_mac=2.0,
        adc_fom_w_fj=20.0,
        e_mod_pj=1.0,
    ),
    "MZI_PCM_Unitary_Opt": HardwareProfile(
        name="Non-Volatile PCM Unitary MZI (0.1 dB/stage, Optimistic)",
        arch_type="mzi_pcm_unitary",
        cascade_db_per_stage=0.1,
        p_bias_mw=0.0,
        adc_fom_w_fj=15.0,
        tia_overhead_pj=0.2,
        e_mod_pj=0.5,
        e_write_pj=200.0,
    ),
    "MZI_PCM_Unitary_Real": HardwareProfile(
        name="Non-Volatile PCM Unitary MZI (0.1 dB/stage, Realistic)",
        arch_type="mzi_pcm_unitary",
        cascade_db_per_stage=0.1,
        p_bias_mw=0.0,
        adc_fom_w_fj=40.0,
        tia_overhead_pj=0.5,
        e_mod_pj=2.0,
        e_write_pj=500.0,
    ),
    "NonCascaded_3D_WDM_PCM": HardwareProfile(
        name="3D Non-Cascaded WDM/Holo PCM (10 dB const loss, Realistic)",
        arch_type="non_cascaded_wdm_3d",
        cascade_db_per_stage=0.0,
        const_loss_db=10.0,
        p_bias_mw=0.0,
        adc_fom_w_fj=30.0,
        tia_overhead_pj=0.4,
        e_mod_pj=1.5,
        e_write_pj=500.0,
    ),
}


def optical_energy_per_mac_fj(
    profile: HardwareProfile,
    n_tile: int,
    enob_bits: float,
    reuse_r: float,
) -> Dict[str, float]:
    """
    Exact Paper Eq. (2) per-MAC energy decomposition (in femtojoules, fJ/MAC):
      [1] Laser + cascade/const optical loss
      [2] Conversion (ADC Walden FoM * 2^b + TIA) / N
      [3] Input modulation (DAC + EOM) / N
      [4] Static thermo-optic bias P_bias * t_step (independent of N, R)
      [5] Non-volatile weight write E_write / R
    """
    n = max(1.0, float(n_tile))
    b = float(enob_bits)
    r = max(1.0, float(reuse_r))

    # [1] Laser + insertion loss (Eq. 2 & Eq. 3)
    if profile.cascade_db_per_stage > 0.0:
        loss_db = profile.cascade_db_per_stage * n
    else:
        loss_db = profile.const_loss_db
    # Clamp extreme overflow for huge N (e.g. N=768 at 0.2 dB -> 153 dB!)
    loss_db_clamped = min(loss_db, 120.0)
    eta_opt = 10.0 ** (-loss_db_clamped / 10.0)
    m_out = 1.5 * (2.0 ** (2.0 * b))
    e_laser_j = (m_out * profile.h_omega_j) / (profile.eta_wpe * eta_opt * profile.eta_pd * n)
    e_laser_fj = e_laser_j * 1e15

    # [2] ADC + TIA conversion amortized by N
    e_adc_fj = profile.adc_fom_w_fj * (2.0 ** b)
    e_conv_fj = (e_adc_fj + profile.tia_overhead_pj * 1e3) / n

    # [3] Modulation + DAC amortized by N
    e_mod_fj = (profile.e_mod_pj * 1e3) / n

    # [4] Static thermo-optic bias (P_bias in mW = 1e-3 W; t_step = 1/(f_clk * 1e9) s -> fJ = 1e3 * mW / GHz)
    e_bias_fj = (profile.p_bias_mw * profile.bias_shifters_per_mac * 1e3) / profile.f_clk_ghz

    # [5] Weight write energy amortized by reuse factor R
    e_write_fj = (profile.e_write_pj * 1e3) / r

    total_fj = e_laser_fj + e_conv_fj + e_mod_fj + e_bias_fj + e_write_fj
    return {
        "e_laser_fj": e_laser_fj,
        "e_conv_fj": e_conv_fj,
        "e_mod_fj": e_mod_fj,
        "e_bias_fj": e_bias_fj,
        "e_write_fj": e_write_fj,
        "total_opt_fj_per_mac": total_fj,
        "loss_db": loss_db,
    }


def compute_training_j_per_token(
    arch_stats: Dict[str, float],
    profile: HardwareProfile,
    n_tile: int,
    enob_bits: float,
    total_train_tokens: float,
    write_cycles: int,
    d_model: int,
    n_layers: int,
    sleep_wake_mode: bool = False,
    is_digital_baseline: bool = False,
    use_electronic_sys_level: bool = True,
) -> Dict[str, float]:
    """
    Computes end-to-end training energy per token (J/Token) combining:
      1. Optical forward + reciprocal backward (+ reversible recompute if K > 1)
      2. Electronic co-processor MACs (boundary adapters, attention, norms, LM head, AdamW)
      3. §6.5 O-E-O HBM activation round-trip tax (slashed by reversible chunk factor K!)
      4. §6.4 Empirical weight-write amortization R = total_train_tokens / max(1, write_cycles)
    """
    opt_macs_fwd = arch_stats["opt_macs_per_tok_fwd"]
    elec_macs_fwd = arch_stats["elec_macs_per_tok_fwd"]
    rev_k = max(1.0, arch_stats.get("reversible_chunk_k", 1.0))

    # Electronic MAC energy (system-level 0.7 pJ for H100 or 0.35 pJ for 3nm ASIC)
    e_elec_j_per_mac = (profile.e_dig_sys_pj * 1e-12) if use_electronic_sys_level else (profile.e_dig_arith_fj * 1e-15)

    if is_digital_baseline or profile.arch_type.startswith("digital_"):
        # Standard Transformer training: Fwd (1x) + Bwd dX (1x) + Bwd dW (1x) = 3x MACs
        total_macs_train = 3.0 * (opt_macs_fwd + elec_macs_fwd)
        e_tok_j = total_macs_train * e_elec_j_per_mac
        return {
            "j_per_token": e_tok_j,
            "opt_compute_j": 0.0,
            "elec_compute_j": e_tok_j,
            "oeo_hbm_j": 0.0,
            "reuse_r": 0.0,
            "opt_fj_per_mac": 0.0,
        }

    # Empirical reuse R (tokens processed per weight write to optical medium)
    if write_cycles <= 0:
        # Frozen optical bulk: infinite reuse (zero write energy during training)
        reuse_r = 1e12
    else:
        reuse_r = max(1.0, float(total_train_tokens) / float(write_cycles))

    opt_breakdown = optical_energy_per_mac_fj(profile, n_tile=n_tile, enob_bits=enob_bits, reuse_r=reuse_r)
    e_opt_j_per_mac = opt_breakdown["total_opt_fj_per_mac"] * 1e-15

    # Optical passes per training step:
    # - Sleep-Wake / Frozen mode: Fwd (1x) + Reciprocal Bwd dX (1x) + Reversible recompute (1x if K>1 else 0)
    #   ZERO bulk optical dW pass (bulk weights are static during Wake!).
    # - Standard per-step optical training: Fwd (1x) + Bwd dX (1x) + Bwd dW (1x) + Recompute (1x if K>1)
    recomp_mult = 1.0 if rev_k > 1.0 else 0.0
    if sleep_wake_mode or write_cycles == 0:
        opt_pass_mult = 2.0 + recomp_mult
    else:
        opt_pass_mult = 3.0 + recomp_mult

    # Electronic passes: 3x (Fwd + dX + dW) + recompute on electronic sub-ops inside reversible chunks
    elec_pass_mult = 3.0 + 0.5 * recomp_mult

    opt_compute_j = opt_pass_mult * opt_macs_fwd * e_opt_j_per_mac
    elec_compute_j = elec_pass_mult * elec_macs_fwd * e_elec_j_per_mac

    # §6.5 O-E-O HBM Activation Round-Trip Tax:
    # Non-reversible optical Transformer stores ~6 sub-op activations per layer -> 6 * n_layers * d_model elements.
    # HoloFormer-3D reversible chunk of depth K only checkpoints chunk boundary states -> (n_layers / K) * d_model!
    # (Plus 1x per hybrid digital attention layer if present, small overhead).
    if rev_k > 1.0:
        stored_elems_per_tok = (float(n_layers) / rev_k) * float(d_model)
    else:
        stored_elems_per_tok = 6.0 * float(n_layers) * float(d_model)
    oeo_hbm_j = stored_elems_per_tok * (profile.e_oeo_hbm_pj_per_elem * 1e-12)

    total_j = opt_compute_j + elec_compute_j + oeo_hbm_j
    return {
        "j_per_token": total_j,
        "opt_compute_j": opt_compute_j,
        "elec_compute_j": elec_compute_j,
        "oeo_hbm_j": oeo_hbm_j,
        "reuse_r": reuse_r,
        "opt_fj_per_mac": opt_breakdown["total_opt_fj_per_mac"],
        **opt_breakdown,
    }


def interpolate_tokens_to_loss(
    eval_history: List[Dict[str, float]],
    target_loss: float,
) -> Optional[float]:
    """
    Linearly interpolates the exact number of training tokens T(L*) required to
    first reach validation loss <= target_loss. Returns None if target not reached.
    """
    pts = [(float(e["tokens"]), float(e["val_loss"])) for e in eval_history if "tokens" in e and "val_loss" in e]
    pts.sort(key=lambda x: x[0])
    for i, (tok, loss) in enumerate(pts):
        if loss <= target_loss:
            if i == 0:
                return tok
            t0, l0 = pts[i - 1]
            if l0 <= target_loss or abs(l0 - loss) < 1e-12:
                return tok
            frac = (l0 - target_loss) / (l0 - loss)
            return t0 + frac * (tok - t0)
    return None
