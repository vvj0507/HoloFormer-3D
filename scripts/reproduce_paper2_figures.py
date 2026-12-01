"""
Generates 5 publication-grade 300-DPI English figures for Paper 2 from
results/all_results_merged.json into:
  assets/paper2/
    - p2_fig1_architecture.png
    - p2_fig2_breakthrough_convergence.png
    - p2_fig3_gradient_and_selectivity.png
    - p2_fig4_pcm_sleep_wake_shocks.png
    - p2_fig5_energy_and_pareto.png
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MERGED_JSON = ROOT / "results" / "all_results_merged.json"
FIG_DIR = ROOT / "assets" / "paper2"


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def merge_results():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return json.loads(MERGED_JSON.read_text(encoding="utf-8"))


def build_p2_fig1():
    """Fig 1: Clean architectural diagram of WDM Input-Selective 4f + Asymmetric PAT-Sleep-Wake."""
    fig, ax = plt.subplots(figsize=(12.6, 5.1))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, lw=1.3, title_c="#0f172a"):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.10", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.4, color="#334155", linespacing=1.28)

    def arrow(x1, y1, x2, y2, c="#334155", lw=1.4, style="-|>", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=c, lw=lw, linestyle=ls))

    ax.text(6.3, 4.92, "HoloFormer-3D v2: WDM Input-Selective 4f ('Optical Mamba') + Asymmetric PAT-Sleep-Wake",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a")

    # Top Panel: WDM Input-Selective 4f Mixer
    p_top = mpatches.FancyBboxPatch((0.2, 2.55), 12.2, 2.12, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor="#f8fafc", edgecolor="#0f766e", linewidth=1.3)
    ax.add_patch(p_top)
    ax.text(0.4, 4.52, "(a) WDM Input-Selective 4f Optical Wave Mixer (Breaks Shift-Invariance at O(1) Depth, 0 Mask Writes)",
            fontsize=8.8, fontweight="bold", color="#0f766e")

    box(0.45, 2.85, 1.85, 1.40, "Input Token x_t", "Optical Projection\n(v, g_out) +\n4-Tap Delay Line", "#e0f2fe", "#0284c7")
    box(2.75, 3.60, 2.15, 0.72, "EOM Wavelength Router", "alpha_t = sigmoid(W_a x_t)\nbeta_t = W_b x_t (<0.5% params)", "#fef3c7", "#d97706")
    box(2.75, 2.75, 2.15, 0.72, "WDM Injection (EOM)", "u^(m) = alpha_{t,m} * v\n(Bounded in (0, 1))", "#dcfce7", "#16a34a")
    box(5.35, 2.78, 3.10, 1.54, "4 Parallel Passive WDM 4f Banks",
        "lambda_1: local (tau ~ 2 tok)\nlambda_2: mid-short (tau ~ 12)\nlambda_3: mid-long (tau ~ 70)\nlambda_4: global (tau ~ 400+)\nSTATIC L1-Norm = 1 (0 Writes!)",
        "#ccfbf1", "#0d9488", lw=1.6, title_c="#115e59")
    box(8.90, 2.85, 1.65, 1.40, "Balanced PD\nReadout", "y = sum_m beta_{t,m} z^(m)\n+ D * v_short\n(Content-Selective!)", "#dcfce7", "#16a34a")
    box(10.85, 2.85, 1.35, 1.40, "EOM Gate\n& Out Tile", "y * SiLU(g_out)\n-> N=128 Tile\n(6-bit ENOB)", "#e0f2fe", "#0284c7")

    arrow(2.35, 3.92, 2.70, 3.95, "#b45309")
    arrow(2.35, 3.15, 2.70, 3.12, "#0284c7")
    arrow(3.82, 3.57, 3.82, 3.49, "#b45309")
    arrow(4.95, 3.15, 5.30, 3.45, "#0d9488", lw=1.7)
    arrow(8.50, 3.55, 8.85, 3.55, "#0d9488", lw=1.7)
    ax.annotate("", xy=(9.72, 4.28), xytext=(4.95, 4.26),
                arrowprops=dict(arrowstyle="-|>", color="#b45309", lw=1.2, linestyle="--", connectionstyle="arc3,rad=-0.10"))
    ax.text(7.3, 4.44, "beta_t (readout weights)", ha="center", va="bottom", fontsize=7.0, color="#b45309", style="italic")
    arrow(10.60, 3.55, 10.80, 3.55, "#0284c7")

    # Bottom Panel: Asymmetric PAT-Sleep-Wake
    p_bot = mpatches.FancyBboxPatch((0.2, 0.20), 12.2, 2.12, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor="#faf5ff", edgecolor="#7c3aed", linewidth=1.3)
    ax.add_patch(p_bot)
    ax.text(0.4, 2.15, "(b) Asymmetric PAT-Sleep-Wake Consolidation (Breaks 6-bit Backward Explosion: 6.89 -> 4.98 nats, 265x Fewer Writes)",
            fontsize=8.8, fontweight="bold", color="#6d28d9")

    box(0.45, 0.42, 2.55, 1.50, "1. Real Noisy 6-bit Forward",
        "2D-FFT Parseval (Crest -> ~3.3)\n+ 6-bit Poisson Shot Noise\n+ 2% Forward Thermal Drift\n+ Static 3D Bulk W_vol (16.3M)",
        "#ede9fe", "#7c3aed", lw=1.5)
    box(3.45, 0.42, 2.65, 1.50, "2. Clean Digital PAT Backward",
        "dX = dY @ W_shadow (Exact Adjoint)\nZERO 6-bit Bwd Quantization\nZERO 16-Layer Drift Cascade\n-> Peak grad_norm: 25.8 -> 0.48!",
        "#dcfce7", "#15803d", lw=1.6, title_c="#14532d")
    box(6.55, 0.42, 2.55, 1.50, "3. Wake Phase (R = 250 Steps)",
        "W_vol 100% Static (0 Writes!)\nOnly 2D Low-Rank Adapters (B*A,\nrank=32, 4.3M) update via AdamW\n(8.19M tokens / exposure)",
        "#fef3c7", "#d97706")
    box(9.55, 0.42, 2.65, 1.50, "4. Sleep Exposure (17 Writes)",
        "Fold B*A -> W_vol via 6-bit PCM\n(15% SET/RESET Asym + 1.5% Noise)\nZero B, Re-init A, Reset AdamW\nMedian Shock: +0.031 nats",
        "#fee2e2", "#dc2626")

    arrow(3.05, 1.17, 3.40, 1.17, "#7c3aed", lw=1.6)
    arrow(6.15, 1.17, 6.50, 1.17, "#15803d", lw=1.6)
    arrow(9.15, 1.17, 9.50, 1.17, "#d97706", lw=1.6)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "p2_fig1_architecture.png", bbox_inches="tight")
    plt.close()


def build_p2_fig2(runs):
    """Fig 2: Full 6-run 147.46M-token convergence breakthrough (7.21 -> 6.89 -> 5.04 -> 4.98)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.38, 1.0]})

    specs = [
        ("R0_Transformer_Baseline", "R0: Transformer (Digital BF16, 4,500 writes)", "#1e293b", "--", 2.1),
        ("R1_HoloFormer3D_Ideal", "R1: HoloFormer v1 Ideal (Noiseless, 4,500 writes)", "#2563eb", "-.", 2.0),
        ("R3_HoloFormer3D_ENOB6_BFP", "R3: v1 Per-Step 6b+Drift (4,500 writes, Collapsed)", "#dc2626", ":", 2.0),
        ("R6_HoloFormer3D_SleepWake", "R6: v1 Sleep-Wake 6b Noisy Bwd (17 writes, Stalled)", "#9333ea", "--", 2.0),
        ("R10_SleepWake_PAT_6bit", "R10 (Ours): v2 PAT-Sleep-Wake 6b+Drift (17 writes)", "#d97706", "-", 2.3),
        ("R11_WDM_Selective4f_PAT_6bit", "R11 (Ours): WDM-Selective 4f + PAT 6b (17 writes)", "#0d9488", "-", 2.7),
    ]

    for rid, lbl, col, ls, lw in specs:
        eh = runs[rid]["eval_history"]
        tx = [e["tokens"] / 1e6 for e in eh]
        ly = [e["val_loss"] for e in eh]
        ax1.plot(tx, ly, label=lbl, color=col, linestyle=ls, linewidth=lw)

    # Highlight the massive -1.91 nat breakthrough drop
    ax1.annotate(
        "-1.91 nats (-85% PPL)\nvs v1 R6 (Same 17 Writes!)",
        xy=(147.5, 4.982), xytext=(86, 5.85),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.7),
        fontsize=8.3, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#0d9488", lw=1.0),
    )
    ax1.set_xlabel("Training Tokens (Millions, FineWeb-Edu)")
    ax1.set_ylabel("Validation Cross-Entropy Loss (nats)")
    ax1.set_title("(a) 147.46M-Token Controlled Pretraining Trajectories")
    ax1.set_ylim(3.75, 8.2)
    ax1.set_xlim(0, 152)
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.95)

    # (b) Bar chart of final val loss & PPL
    order = [
        ("R3_HoloFormer3D_ENOB6_BFP", "R3: v1 Per-Step 6b\n(4,500 Writes)", "#dc2626"),
        ("R6_HoloFormer3D_SleepWake", "R6: v1 Sleep-Wake 6b\n(Noisy Bwd, 17 Writes)", "#9333ea"),
        ("R10_SleepWake_PAT_6bit", "R10: v2 PAT-Sleep-Wake\n(6b+Drift, 17 Writes)", "#d97706"),
        ("R11_WDM_Selective4f_PAT_6bit", "R11: WDM-Sel4f + PAT\n(6b+Drift, 17 Writes)", "#0d9488"),
        ("R1_HoloFormer3D_Ideal", "R1: v1 Ideal Optical\n(Noiseless, 4,500 Writes)", "#2563eb"),
        ("R0_Transformer_Baseline", "R0: Digital Transformer\n(BF16 Reference)", "#1e293b"),
    ]
    y = np.arange(len(order))
    vals = [runs[r[0]]["final_val_loss"] for r in order]
    ppls = [math.exp(v) for v in vals]
    cols = [r[2] for r in order]
    bars = ax2.barh(y, vals, color=cols, alpha=0.90, height=0.62)
    ax2.axvline(5.0, color="#0f766e", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.text(5.03, 5.45, "5.00 nats", fontsize=7.3, color="#0f766e", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[1] for r in order], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 9.5)
    ax2.set_xlabel("Final Validation Loss (nats, lower is better)")
    ax2.set_title("(b) Final Quality: Breaking the 5.00 Barrier")
    for bar, v, p in zip(bars, vals, ppls):
        ax2.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"{v:.3f} (PPL {p:.1f})",
                 va="center", fontsize=7.7, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "p2_fig2_breakthrough_convergence.png", bbox_inches="tight")
    plt.close()


def build_p2_fig3(runs):
    """Fig 3: (a) Pre-clip gradient norm (54x reduction!) & (b) Zoomed R11 vs R10 checkpoint-by-checkpoint dominance."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4))

    # (a) Gradient norm comparison (log scale)
    gn_specs = [
        ("R3_HoloFormer3D_ENOB6_BFP", "R3: v1 Per-Step 6b Bwd (Peak 25.8!)", "#dc2626", "-", 1.6),
        ("R6_HoloFormer3D_SleepWake", "R6: v1 Sleep-Wake 6b Bwd (Peak 15.0!)", "#9333ea", "--", 1.6),
        ("R10_SleepWake_PAT_6bit", "R10: v2 PAT-Sleep-Wake (Med 0.64, Max 1.90)", "#d97706", "-", 2.0),
        ("R11_WDM_Selective4f_PAT_6bit", "R11: WDM-Sel4f + PAT (Med 0.42, Max 0.48!)", "#0d9488", "-", 2.4),
        ("R1_HoloFormer3D_Ideal", "R1: Ideal Optical Reference (Noiseless)", "#2563eb", ":", 1.6),
    ]
    for rid, lbl, col, ls, lw in gn_specs:
        th = runs[rid].get("train_history", [])
        pts = [(e["tokens"] / 1e6, e["grad_norm"]) for e in th if "grad_norm" in e and e["grad_norm"] > 0]
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, linestyle=ls, linewidth=lw, alpha=0.9)

    ax1.axhline(1.0, color="#334155", linestyle=":", linewidth=1.2, label="Gradient Clipping Threshold (1.0)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 45)
    ax1.set_xlabel("Training Tokens (Millions)")
    ax1.set_ylabel("Pre-Clip Global Gradient L2 Norm (log scale)")
    ax1.set_title("(a) 54x Peak Gradient Stabilization via PAT + Bounded WDM")
    ax1.legend(loc="upper right", fontsize=7.0, framealpha=0.95)

    # (b) Zoomed head-to-head R11 vs R10 across all 18 eval checkpoints (step 250..4500)
    eh10 = [e for e in runs["R10_SleepWake_PAT_6bit"]["eval_history"] if e["step"] >= 250]
    eh11 = [e for e in runs["R11_WDM_Selective4f_PAT_6bit"]["eval_history"] if e["step"] >= 250]
    tx = [e["tokens"] / 1e6 for e in eh10]
    l10 = [e["val_loss"] for e in eh10]
    l11 = [e["val_loss"] for e in eh11]
    gap = [a - b for a, b in zip(l10, l11)]  # positive = R11 better

    ax2.plot(tx, l10, color="#d97706", marker="s", markersize=4.2, linewidth=2.1, label="R10: Static 4f + PAT (46.81M)")
    ax2.plot(tx, l11, color="#0d9488", marker="o", markersize=4.5, linewidth=2.4, label="R11: WDM-Selective 4f + PAT (46.35M)")
    ax2.fill_between(tx, l11, l10, color="#14b8a6", alpha=0.18, label="R11 Advantage (Wins 18/18 Checkpoints!)")
    ax2.axhline(5.0, color="#0f766e", linestyle=":", linewidth=1.1)

    ax2_r = ax2.twinx()
    ax2_r.bar(tx, gap, width=4.2, color="#0d9488", alpha=0.25, label="Loss Gain (R10 - R11)")
    ax2_r.set_ylabel("R11 Improvement over R10 (nats)", color="#0f766e")
    ax2_r.set_ylim(0, 0.35)
    ax2_r.spines["top"].set_visible(False)

    ax2.text(
        68, 6.18,
        "R11 Live Telemetry @ Step 4500:\n"
        "- WDM alpha_std = 0.219, beta_std = 1.937\n"
        "- 2D-FFT Crest: 5.94 -> 3.32 (1.79x)\n"
        "- 4f Spectral Masks: 0 Writes (100% Static)",
        fontsize=7.6, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#0d9488", lw=0.9),
    )
    ax2.set_xlabel("Training Tokens (Millions)")
    ax2.set_ylabel("Validation Loss (nats)")
    ax2.set_ylim(4.85, 6.65)
    ax2.set_title("(b) Optical Mamba (R11) Beats Static 4f (R10) 18/18 Steps")
    ax2.legend(loc="center right", fontsize=7.3, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "p2_fig3_gradient_and_selectivity.png", bbox_inches="tight")
    plt.close()


def build_p2_fig4(runs):
    """Fig 4: 17 sequential 6-bit asymmetric PCM consolidation shocks & smoothly decaying relative weight deltas."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3))

    ev10 = runs["R10_SleepWake_PAT_6bit"]["consolidation_events"]
    ev11 = runs["R11_WDM_Selective4f_PAT_6bit"]["consolidation_events"]
    cycles = np.arange(1, len(ev10) + 1)
    s10 = [e["val_loss_after"] - e["val_loss_before"] for e in ev10]
    s11 = [e["val_loss_after"] - e["val_loss_before"] for e in ev11]
    d10 = [e["mean_rel_delta"] for e in ev10]
    d11 = [e["mean_rel_delta"] for e in ev11]

    w = 0.38
    ax1.bar(cycles - w / 2, s10, width=w, color="#d97706", alpha=0.85, label=f"R10 Shock (Med +{statistics.median(s10):.3f} nats)")
    ax1.bar(cycles + w / 2, s11, width=w, color="#0d9488", alpha=0.88, label=f"R11 Shock (Med +{statistics.median(s11):.3f} nats)")
    ax1.axhline(0.05, color="#dc2626", linestyle="--", linewidth=1.1, label="0.05-nat Benign Stability Band")
    ax1.set_xticks(cycles)
    ax1.set_xlabel("Sequential 6-bit Asymmetric PCM Exposure Cycle # (1 to 17)")
    ax1.set_ylabel("Immediate Post-Exposure Loss Shock (nats)")
    ax1.set_title("(a) Benign 6-bit PCM Exposure Shocks (15% Asymmetry)")
    ax1.legend(loc="upper right", fontsize=7.7, framealpha=0.95)

    ax2.plot(cycles, d10, color="#d97706", marker="s", markersize=4.8, linewidth=2.1, label="R10 ||BA|| / ||W_vol|| (0.107 -> 0.0045)")
    ax2.plot(cycles, d11, color="#0d9488", marker="o", markersize=4.8, linewidth=2.3, label="R11 ||BA|| / ||W_vol|| (0.104 -> 0.0043)")
    ax2.set_yscale("log")
    ax2.set_xticks(cycles)
    ax2.set_xlabel("Sequential Exposure Cycle # (Every 8.19M Tokens)")
    ax2.set_ylabel("Mean Relative Consolidated Weight Delta (log)")
    ax2.set_title("(b) Smooth Full-Rank 3D Bulk Convergence Over 17 Writes")
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "p2_fig4_pcm_sleep_wake_shocks.png", bbox_inches="tight")
    plt.close()


def build_p2_fig5(runs):
    """Fig 5: (a) Pareto frontier (Val Loss vs Optical Write Cycles) & (b) Honest Training-PAT vs Inference Energy Scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5))

    # (a) Pareto Frontier: Final Val Loss vs Optical Write Cycles (log x)
    pts = [
        ("R3: v1 Per-Step 6b", 4500, runs["R3_HoloFormer3D_ENOB6_BFP"]["final_val_loss"], "#dc2626", "X", 110, (-95, -18)),
        ("R6: v1 Sleep-Wake 6b\n(Noisy Bwd)", 17, runs["R6_HoloFormer3D_SleepWake"]["final_val_loss"], "#9333ea", "s", 95, (12, -8)),
        ("R10: v2 PAT-Sleep-Wake\n(6b+Drift)", 17, runs["R10_SleepWake_PAT_6bit"]["final_val_loss"], "#d97706", "^", 120, (14, 10)),
        ("R11: WDM-Sel4f + PAT\n(6b+Drift, Ours!)", 17, runs["R11_WDM_Selective4f_PAT_6bit"]["final_val_loss"], "#0d9488", "*", 230, (14, -26)),
        ("R1: v1 Ideal Optical\n(Noiseless)", 4500, runs["R1_HoloFormer3D_Ideal"]["final_val_loss"], "#2563eb", "D", 90, (-108, 16)),
        ("R0: Digital BF16\n(Reference)", 4500, runs["R0_Transformer_Baseline"]["final_val_loss"], "#1e293b", "o", 90, (-105, -22)),
    ]
    for lbl, wr, vl, col, mk, sz, (dx, dy) in pts:
        ax1.scatter([wr], [vl], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidth=0.7)
        ax1.annotate(lbl, xy=(wr, vl), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.6, fontweight="bold" if "R11" in lbl or "R10" in lbl else "normal", color=col)

    # Draw Pareto frontier connecting R11 -> R1 -> R0
    ax1.plot([17, 4500], [runs["R11_WDM_Selective4f_PAT_6bit"]["final_val_loss"], runs["R1_HoloFormer3D_Ideal"]["final_val_loss"]],
             color="#0d9488", linestyle="--", linewidth=1.3, alpha=0.65, label="Optical Write-Quality Pareto Frontier")
    ax1.annotate("", xy=(17, 5.05), xytext=(17, 6.80),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=2.0))
    ax1.text(22, 5.95, "-1.91 nats\n(PAT Breakthrough)", fontsize=7.8, fontweight="bold", color="#0f766e")

    ax1.set_xscale("log")
    ax1.set_xlim(8, 12000)
    ax1.set_ylim(3.6, 7.6)
    ax1.set_xlabel("3D Optical Medium Write Cycles (log scale, lower = better endurance)")
    ax1.set_ylabel("Final Validation Loss (nats, lower = better)")
    ax1.set_title("(a) Optical Write-Endurance vs. Language Modeling Pareto")
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.95)

    # (b) Honest Amdahl Scale Extrapolation: PAT Training vs Native 6-bit Optical Inference (50M -> 70B)
    scales_lbl = ["50M", "125M", "350M", "1B", "7B", "70B"]
    lm_head_frac = np.array([0.60, 0.38, 0.18, 0.08, 0.025, 0.008])
    x = np.arange(len(scales_lbl))

    # System baselines (fJ / MAC equivalent)
    h100_sys = np.full_like(lm_head_frac, 700.0)
    asic_3nm = np.full_like(lm_head_frac, 350.0)
    e_opt_6b_wdm = 22.0  # Realistic 6-bit non-cascaded 3D-WDM PCM (Table 2, N=192, R=8.7M)

    # 1) Native 6-bit Optical Inference (100% forward pass offloaded to trained R11 optical bulk, zero PTQ drop!)
    # Backbone = 80% optical bulk (22 fJ/MAC) + 20% electronic WDM/gates/adapters (350 fJ/MAC) -> ~88 fJ/MAC
    # At scale, adapter is folded into W_vol after final Sleep exposure -> 95% optical backbone (~38 fJ/MAC)!
    e_backbone_infer = 0.95 * e_opt_6b_wdm + 0.05 * 350.0  # ~38.4 fJ/MAC
    e_infer_total = lm_head_frac * 350.0 + (1.0 - lm_head_frac) * e_backbone_infer

    # 2) Honest Asymmetric PAT-Sleep-Wake Training (with activation checkpointing: 50% fwd optical, 50% bwd electronic 3nm)
    e_backbone_pat_train = 0.50 * (0.80 * e_opt_6b_wdm + 0.20 * 350.0) + 0.50 * 350.0  # ~218.8 fJ/MAC
    e_pat_train_total = lm_head_frac * 350.0 + (1.0 - lm_head_frac) * e_backbone_pat_train

    ax2.plot(x, h100_sys, "--", color="#1e293b", linewidth=1.8, label="H100 Digital System (700 fJ/MAC)")
    ax2.plot(x, asic_3nm, ":", color="#475569", linewidth=1.9, label="3nm Digital ASIC System (350 fJ/MAC)")
    ax2.plot(x, e_pat_train_total, "-s", color="#d97706", linewidth=2.2, markersize=5.5,
             label="R11 Asymmetric PAT-Sleep-Wake Training (50% Fwd Optical)")
    ax2.plot(x, e_infer_total, "-o", color="#0d9488", linewidth=2.5, markersize=6.0,
             label="R11 Native 6-bit Optical Inference (Folded Bulk, 0 PTQ Loss!)")

    ax2.annotate("1.6x vs 3nm\n3.2x vs H100", xy=(5, e_pat_train_total[-1]), xytext=(3.65, 165),
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.2), fontsize=7.5, fontweight="bold", color="#b45309")
    ax2.annotate("8.6x vs 3nm\n17.2x vs H100!", xy=(5, e_infer_total[-1]), xytext=(3.45, 58),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.3), fontsize=7.6, fontweight="bold", color="#0f766e")

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales_lbl)
    ax2.set_ylim(25, 1100)
    ax2.set_xlabel("Model Parameter Scale (log scale)")
    ax2.set_ylabel("Effective End-to-End Energy (fJ / MAC)")
    ax2.set_title("(b) Honest PAT Training vs. Native 6-bit Optical Inference")
    ax2.legend(loc="lower left", fontsize=7.1, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "p2_fig5_energy_and_pareto.png", bbox_inches="tight")
    plt.close()


def main():
    setup_style()
    merged = merge_results()
    runs = merged["runs"]
    build_p2_fig1()
    build_p2_fig2(runs)
    build_p2_fig3(runs)
    build_p2_fig4(runs)
    build_p2_fig5(runs)
    print(f"Generated all 5 Paper 2 figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("p2_fig*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
