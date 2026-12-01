"""
HoloFormer-3D Publication-Grade Figure & Summary Table Generator.

Generates 5 figures (300 DPI PNG) directly aligned with paper-zh.docx Figures 6-10:
  - fig6_convergence_comparison.png: Validation Loss vs Tokens across all architectures & algorithms
  - fig7_enob_parseval_ablation.png: Parseval 2D-FFT Outlier Crushing & 4/6-bit ENOB Convergence
  - fig8_sleep_wake_dynamics.png: Dual-Timescale Sleep-Wake Consolidation vs Frozen Bulk & Write Cycles
  - fig9_physical_phase_boundaries.png: Reversible Depth K x ENOB b Heatmap & Fwd/Bwd Drift Tolerance
  - fig10_isoloss_j_per_token_pareto.png: Coupled Empirical Iso-Loss End-to-End J/Token Pareto Frontier (§8.1)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .energy_model import interpolate_tokens_to_loss


PALETTE = {
    "R0_Transformer_Baseline": "#1f2937",
    "R1_HoloFormer3D_Ideal": "#2563eb",
    "R2_HoloFormer3D_Hybrid3to1": "#0891b2",
    "R3_HoloFormer3D_ENOB6_BFP": "#16a34a",
    "R4_HoloFormer3D_ENOB4_BFP": "#d97706",
    "R5_HoloFormer3D_ENOB4_NoFFT": "#dc2626",
    "R6_HoloFormer3D_SleepWake": "#7c3aed",
    "R7_HoloFormer3D_FrozenBulk": "#6b7280",
    "R9_WDM_Selective4f_Ideal": "#0d9488",
    "R10_SleepWake_PAT_6bit": "#9333ea",
    "R11_WDM_Selective4f_PAT_6bit": "#e11d48",
    "R12_WDM_Selective4f_PAT_4bit": "#ea580c",
}

SHORT_LABELS = {
    "R0_Transformer_Baseline": "R0: Transformer (Digital BF16)",
    "R1_HoloFormer3D_Ideal": "R1: HoloFormer-3D (Ideal)",
    "R2_HoloFormer3D_Hybrid3to1": "R2: HoloFormer-3D Hybrid (3:1)",
    "R3_HoloFormer3D_ENOB6_BFP": "R3: Holo-3D (6b ENOB + 2D-FFT + 2% Drift)",
    "R4_HoloFormer3D_ENOB4_BFP": "R4: Holo-3D (4b ENOB + 2D-FFT + BFP)",
    "R5_HoloFormer3D_ENOB4_NoFFT": "R5: Holo-3D (4b Naive Fixed-Pt, No FFT)",
    "R6_HoloFormer3D_SleepWake": "R6: Holo-3D Sleep-Wake (6b PCM, ~18 Writes)",
    "R7_HoloFormer3D_FrozenBulk": "R7: Holo-3D Frozen Bulk (0 Writes)",
    "R9_WDM_Selective4f_Ideal": "R9: WDM-Selective 4f ('Optical Mamba', Ideal)",
    "R10_SleepWake_PAT_6bit": "R10: PAT-Sleep-Wake (6b + 2% Drift, 17 Writes)",
    "R11_WDM_Selective4f_PAT_6bit": "R11: WDM-Sel4f + PAT-Sleep-Wake (6b, 17 Writes)",
    "R12_WDM_Selective4f_PAT_4bit": "R12: WDM-Sel4f + PAT-Sleep-Wake (4b, 17 Writes)",
}


def _setup_style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def generate_all_figures(
    results: Dict[str, Dict],
    stress: Optional[Dict],
    out_dir: str,
) -> List[str]:
    _setup_style()
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # ------------------------------------------------------------------
    # Fig 6: Overall Validation Loss Convergence & Final Perplexity
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for rid, res in results.items():
        hist = res.get("eval_history", [])
        if not hist:
            continue
        toks_m = [e["tokens"] / 1e6 for e in hist]
        losses = [e["val_loss"] for e in hist]
        ls = "--" if rid in ("R0_Transformer_Baseline", "R5_HoloFormer3D_ENOB4_NoFFT", "R7_HoloFormer3D_FrozenBulk") else "-"
        lw = 2.4 if rid in ("R0_Transformer_Baseline", "R1_HoloFormer3D_Ideal", "R6_HoloFormer3D_SleepWake") else 1.8
        ax1.plot(toks_m, losses, label=SHORT_LABELS.get(rid, rid), color=PALETTE.get(rid, "#333"), linestyle=ls, linewidth=lw)

    ax1.set_xlabel("Training Tokens (Millions)")
    ax1.set_ylabel("Validation Cross-Entropy Loss (nats)")
    ax1.set_title("(a) Validation Loss Convergence Curves")
    ax1.legend(loc="upper right", framealpha=0.92)

    rids = list(results.keys())
    final_losses = [results[r]["final_val_loss"] for r in rids]
    colors = [PALETTE.get(r, "#333") for r in rids]
    y_pos = np.arange(len(rids))
    bars = ax2.barh(y_pos, final_losses, color=colors, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r.replace("HoloFormer3D_", "Holo3D_") for r in rids], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Final Validation Loss (lower is better)")
    ax2.set_title("(b) Final Validation Loss Comparison")
    for bar, val in zip(bars, final_losses):
        ax2.text(val + 0.01 * max(final_losses), bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    p6 = str(fig_dir / "fig6_convergence_comparison.png")
    plt.savefig(p6, bbox_inches="tight")
    plt.close()
    saved.append(p6)

    # ------------------------------------------------------------------
    # Fig 7: Parseval 2D-FFT Outlier Crushing & 4/6-bit ENOB Ablation
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    enob_ids = [
        "R1_HoloFormer3D_Ideal",
        "R3_HoloFormer3D_ENOB6_BFP",
        "R4_HoloFormer3D_ENOB4_BFP",
        "R5_HoloFormer3D_ENOB4_NoFFT",
    ]
    for rid in enob_ids:
        if rid in results:
            hist = results[rid]["eval_history"]
            ax1.plot(
                [e["tokens"] / 1e6 for e in hist],
                [e["val_loss"] for e in hist],
                label=SHORT_LABELS.get(rid, rid),
                color=PALETTE.get(rid, "#333"),
                linewidth=2.2,
            )
    ax1.set_xlabel("Training Tokens (Millions)")
    ax1.set_ylabel("Validation Loss (nats)")
    ax1.set_title("(a) ENOB Sweet-Spot & 2D-FFT Parseval Ablation")
    ax1.legend(loc="upper right", framealpha=0.92)

    if stress and stress.get("parseval_outlier_curve"):
        pc = stress["parseval_outlier_curve"]
        amps = [d["outlier_spike_amp"] for d in pc]
        err_raw = [d["rel_l2_err_raw_4bit"] for d in pc]
        err_fft = [d["rel_l2_err_fft_4bit"] for d in pc]
        crest_red = [d["crest_reduction_x"] for d in pc]

        ax2.plot(amps, err_raw, "o-", color="#dc2626", linewidth=2.2, label="4-bit Fixed-Point (No 2D-FFT)")
        ax2.plot(amps, err_fft, "s-", color="#16a34a", linewidth=2.2, label="4-bit + Parseval 2D-FFT (Ours)")
        ax2.set_xscale("log")
        ax2.set_xlabel("Channel Outlier Spike Amplitude (sigma)")
        ax2.set_ylabel("Relative L2 Quantization Error (4-bit ENOB)")
        ax2.set_title("(b) Parseval 2D-FFT Outlier Crushing under 4-bit Optics")
        ax2.legend(loc="upper left")

        ax2b = ax2.twinx()
        ax2b.plot(amps, crest_red, "^--", color="#2563eb", alpha=0.75, label="Crest Factor Reduction (x)")
        ax2b.set_ylabel("Crest Factor Reduction Ratio (x)", color="#2563eb")
        ax2b.spines["right"].set_visible(True)
    else:
        ax2.text(0.5, 0.5, "Run R8 Stress Sweep for Outlier Curve", ha="center", va="center")

    plt.tight_layout()
    p7 = str(fig_dir / "fig7_enob_parseval_ablation.png")
    plt.savefig(p7, bbox_inches="tight")
    plt.close()
    saved.append(p7)

    # ------------------------------------------------------------------
    # Fig 8: Dual-Timescale Sleep-Wake Consolidation Dynamics
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    sw_ids = ["R3_HoloFormer3D_ENOB6_BFP", "R6_HoloFormer3D_SleepWake", "R7_HoloFormer3D_FrozenBulk"]
    for rid in sw_ids:
        if rid in results:
            hist = results[rid]["eval_history"]
            ax1.plot(
                [e["tokens"] / 1e6 for e in hist],
                [e["val_loss"] for e in hist],
                label=SHORT_LABELS.get(rid, rid),
                color=PALETTE.get(rid, "#333"),
                linewidth=2.2,
            )
    if "R6_HoloFormer3D_SleepWake" in results:
        events = results["R6_HoloFormer3D_SleepWake"].get("consolidation_events", [])
        for idx, ev in enumerate(events):
            lbl = "Holographic Exposure (Sleep Write)" if idx == 0 else None
            ax1.axvline(ev["tokens"] / 1e6, color="#7c3aed", linestyle=":", alpha=0.45, label=lbl)
    ax1.set_xlabel("Training Tokens (Millions)")
    ax1.set_ylabel("Validation Loss (nats)")
    ax1.set_title("(a) Sleep-Wake Full-Rank Pretraining vs Frozen Reservoir")
    ax1.legend(loc="upper right", framealpha=0.92)

    if "R6_HoloFormer3D_SleepWake" in results and results["R6_HoloFormer3D_SleepWake"].get("consolidation_events"):
        events = results["R6_HoloFormer3D_SleepWake"]["consolidation_events"]
        cycles = [e["write_cycle"] for e in events]
        shocks = [e["loss_shock"] for e in events]
        deltas = [e["mean_rel_delta"] for e in events]
        ax2.bar(cycles, shocks, color="#7c3aed", alpha=0.7, label="Post-Exposure Loss Shock (delta nats)")
        ax2.axhline(0.0, color="#111", linewidth=0.8)
        ax2.set_xlabel("Holographic Exposure Cycle #")
        ax2.set_ylabel("Immediate Loss Shock (nats)")
        ax2.set_title("(b) 6-bit Asymmetric PCM Consolidation Stability")
        ax2b = ax2.twinx()
        ax2b.plot(cycles, deltas, "o-", color="#d97706", linewidth=2.0, label="Mean ||BA|| / ||W_vol||")
        ax2b.set_ylabel("Relative Consolidated Weight Delta", color="#d97706")
        ax2b.spines["right"].set_visible(True)
    else:
        ax2.text(0.5, 0.5, "No Sleep-Wake consolidation events logged", ha="center", va="center")

    plt.tight_layout()
    p8 = str(fig_dir / "fig8_sleep_wake_dynamics.png")
    plt.savefig(p8, bbox_inches="tight")
    plt.close()
    saved.append(p8)

    # ------------------------------------------------------------------
    # Fig 9: Physical Phase-Transition Boundaries (R8)
    # ------------------------------------------------------------------
    if stress:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
        mat = stress.get("rev_depth_enob_matrix", [])
        if mat:
            ks = sorted(list(set(d["k_depth"] for d in mat)))
            bs = sorted(list(set(d["enob_bits"] for d in mat)))
            grid = np.zeros((len(ks), len(bs)))
            for d in mat:
                i = ks.index(d["k_depth"])
                j = bs.index(d["enob_bits"])
                grid[i, j] = min(60.0, max(-10.0, d["rev_inv_snr_db"]))
            im = ax1.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
            ax1.set_xticks(range(len(bs)))
            ax1.set_xticklabels([f"{int(b)}b" if b < 16 else "FP32" for b in bs])
            ax1.set_yticks(range(len(ks)))
            ax1.set_yticklabels([f"K={k}" for k in ks])
            ax1.set_xlabel("Optical ENOB (bits)")
            ax1.set_ylabel("Reversible Chunk Depth K (layers)")
            ax1.set_title("(a) Reversible Optical Inversion SNR (dB)")
            for i in range(len(ks)):
                for j in range(len(bs)):
                    ax1.text(j, i, f"{grid[i,j]:.1f}", ha="center", va="center", color="white" if grid[i, j] < 35 else "black", fontsize=8)
            plt.colorbar(im, ax=ax1, label="Reconstruction SNR (dB)")

        dc = stress.get("fwd_bwd_drift_curve", [])
        if dc:
            drifts = [d["drift_delta"] * 100.0 for d in dc]
            cosines = [d["grad_cosine"] for d in dc]
            l_end = [d["loss_after_20steps"] for d in dc]
            ax2.plot(drifts, cosines, "o-", color="#2563eb", linewidth=2.2, label="Gradient Cosine Sim vs Exact BP")
            ax2.set_xlabel("Fwd/Bwd Thermal Drift |W_bwd - W_fwd^T| / |W| (%)")
            ax2.set_ylabel("Gradient Cosine Similarity", color="#2563eb")
            ax2.set_ylim(-0.1, 1.08)
            ax2.set_title("(b) Forward/Backward Non-Reciprocity Tolerance (§5.3)")
            ax2b = ax2.twinx()
            ax2b.plot(drifts, l_end, "s--", color="#dc2626", linewidth=2.0, label="Loss after 20 Steps")
            ax2b.set_ylabel("Short-Horizon Loss (nats)", color="#dc2626")
            ax2b.spines["right"].set_visible(True)

        plt.tight_layout()
        p9 = str(fig_dir / "fig9_physical_phase_boundaries.png")
        plt.savefig(p9, bbox_inches="tight")
        plt.close()
        saved.append(p9)

    # ------------------------------------------------------------------
    # Fig 10: Coupled Empirical Iso-Loss End-to-End J/Token Pareto (§8.1)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    # Compare per-token training energy across hardware profiles for key runs
    key_comparisons = [
        ("R0_Transformer_Baseline", "H100_Digital_Sys", "Transformer\n(H100 Digital)"),
        ("R0_Transformer_Baseline", "3nm_ASIC_Sys", "Transformer\n(3nm ASIC)"),
        ("R3_HoloFormer3D_ENOB6_BFP", "MZI_Thermal_SVD", "Holo3D Per-Step\n(Thermal MZI)"),
        ("R3_HoloFormer3D_ENOB6_BFP", "MZI_PCM_Unitary_Real", "Holo3D Per-Step\n(PCM MZI 6b)"),
        ("R6_HoloFormer3D_SleepWake", "MZI_PCM_Unitary_Real", "Holo3D Sleep-Wake\n(PCM MZI 6b)"),
        ("R6_HoloFormer3D_SleepWake", "NonCascaded_3D_WDM_PCM", "Holo3D Sleep-Wake\n(3D WDM PCM 6b)"),
        ("R4_HoloFormer3D_ENOB4_BFP", "NonCascaded_3D_WDM_PCM", "Holo3D 4b ENOB\n(3D WDM PCM)"),
    ]
    labels, opt_e, elec_e, oeo_e = [], [], [], []
    for rid, pname, lbl in key_comparisons:
        if rid in results and pname in results[rid].get("energy_profiles", {}):
            ep = results[rid]["energy_profiles"][pname]
            labels.append(lbl)
            opt_e.append(ep["opt_compute_j"] * 1e6)   # microjoules/token (uJ/tok)
            elec_e.append(ep["elec_compute_j"] * 1e6)
            oeo_e.append(ep["oeo_hbm_j"] * 1e6)

    if labels:
        x = np.arange(len(labels))
        ax1.bar(x, opt_e, label="Optical Compute (Eq. 2)", color="#7c3aed")
        ax1.bar(x, elec_e, bottom=opt_e, label="Electronic Compute & Adapters", color="#2563eb")
        bottom2 = [a + b for a, b in zip(opt_e, elec_e)]
        ax1.bar(x, oeo_e, bottom=bottom2, label="O-E-O HBM Tax (§6.5, Rev-K Reduced)", color="#d97706")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=7.8, rotation=18, ha="right")
        ax1.set_ylabel("End-to-End Training Energy (uJ / Token)")
        ax1.set_yscale("log")
        ax1.set_title("(a) End-to-End Training Energy Breakdown (Paper Eq. 2)")
        ax1.legend(loc="upper right", fontsize=8)

    # Panel (b): Pareto Frontier — Final Val Loss vs End-to-End uJ/Token (3D WDM PCM & H100)
    for rid, res in results.items():
        loss = res["final_val_loss"]
        if rid == "R0_Transformer_Baseline":
            e_uj = res["energy_profiles"]["H100_Digital_Sys"]["j_per_token"] * 1e6
            ax2.scatter([e_uj], [loss], s=130, marker="*", color="#1f2937", zorder=5, label="Transformer (H100)")
            e_3nm = res["energy_profiles"]["3nm_ASIC_Sys"]["j_per_token"] * 1e6
            ax2.scatter([e_3nm], [loss], s=110, marker="D", color="#4b5563", zorder=5, label="Transformer (3nm ASIC)")
        else:
            e_uj = res["energy_profiles"]["NonCascaded_3D_WDM_PCM"]["j_per_token"] * 1e6
            ax2.scatter([e_uj], [loss], s=95, color=PALETTE.get(rid, "#333"), zorder=5, label=rid.replace("HoloFormer3D_", "Holo3D_"))

    ax2.set_xscale("log")
    ax2.set_xlabel("End-to-End Training Energy per Token (uJ / Token, log scale)")
    ax2.set_ylabel("Final Validation Loss (nats, lower is better)")
    ax2.set_title("(b) Empirical Quality-Energy Pareto Frontier (§8.1)")
    ax2.legend(loc="best", fontsize=7.5, framealpha=0.9)

    plt.tight_layout()
    p10 = str(fig_dir / "fig10_isoloss_j_per_token_pareto.png")
    plt.savefig(p10, bbox_inches="tight")
    plt.close()
    saved.append(p10)

    return saved


def build_markdown_summary(results: Dict[str, Dict], stress: Optional[Dict]) -> str:
    """Builds a clean Markdown report ready to paste or inject into paper-zh.docx."""
    lines = [
        "# HoloFormer-3D Empirical Verification Summary",
        "",
        "| Run ID | Total Params (M) | Optical MAC % | Write Cycles | Final Val Loss | Final PPL | Crest Reduction | Rev Inv SNR (dB) | E_train (uJ/tok, 3D-WDM-PCM) | E_train (uJ/tok, MZI-PCM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, res in results.items():
        st = res["arch_stats"]
        last_ev = res["eval_history"][-1]
        ep = res["energy_profiles"]
        if rid == "R0_Transformer_Baseline":
            e_wdm = ep["H100_Digital_Sys"]["j_per_token"] * 1e6
            e_mzi = ep["3nm_ASIC_Sys"]["j_per_token"] * 1e6
            e_wdm_str = f"{e_wdm:.1f} (H100)"
            e_mzi_str = f"{e_mzi:.1f} (3nm)"
        else:
            e_wdm_str = f"{ep['NonCascaded_3D_WDM_PCM']['j_per_token'] * 1e6:.1f}"
            e_mzi_str = f"{ep['MZI_PCM_Unitary_Real']['j_per_token'] * 1e6:.1f}"
        lines.append(
            f"| {rid} | {st['total_params']/1e6:.2f} | {st['optical_mac_fraction']*100:.1f}% | "
            f"{res['empirical_write_cycles']} | {res['final_val_loss']:.4f} | {res['final_val_ppl']:.2f} | "
            f"{last_ev.get('crest_reduction_ratio', 1.0):.2f}x | {last_ev.get('rev_inv_snr_db', 99.0):.1f} | "
            f"{e_wdm_str} | {e_mzi_str} |"
        )
    return "\n".join(lines)
