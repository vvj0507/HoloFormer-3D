<div align="center">

# HoloFormer-3D

**End-to-End Physical Boundaries, WDM Input-Selective 4f Mixing ("Optical Mamba"), and Asymmetric Physics-Aware Sleep-Wake Consolidation for 3D Optical LLM Pretraining**

[![Paper 1 DOI](https://img.shields.io/badge/Paper%201%20(Zenodo)-10.5281%2Fzenodo.24689934-0077b6?style=for-the-badge&logo=zenodo)](https://doi.org/10.5281/zenodo.24689934)
[![Paper 2 DOI](https://img.shields.io/badge/Paper%202%20(Zenodo)-10.5281%2Fzenodo.24703646-0f766e?style=for-the-badge&logo=zenodo)](https://doi.org/10.5281/zenodo.24703646)
[![IEEE/Optica JLT](https://img.shields.io/badge/IEEE%2FOptica%20JLT-Under%20Review-1d4ed8?style=for-the-badge)](#220-nm-soi-silicon-photonic-circuit-verification-jlt-co-design)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg?style=for-the-badge)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c?style=for-the-badge&logo=pytorch)](https://pytorch.org/)

*Author: **Yijia Jiang** (Nanchang Hangkong University · [ORCID: 0009-0005-3596-1068](https://orcid.org/0009-0005-3596-1068))*

[Paper 1 PDF (Zenodo)](https://doi.org/10.5281/zenodo.24689934) · [Paper 2 PDF (Zenodo)](https://doi.org/10.5281/zenodo.24703646) · [SOI Photonic Circuit Sim](holoformer3d/photonic_circuit_sim.py) · [Empirical Logs (`results/`)](results/all_results_merged.json) · [Next-Stage R&D Roadmap](docs/ROADMAP_NEXT.md)

</div>

---

## Headline Result (147.46M Real FineWeb-Edu Tokens)

Can a 3D optical/holographic language model be **pretrained under harsh 6-bit optical ENOB + 2% phase drift while writing to non-volatile photonic memory (PCM) only 17 times**—instead of 4,500 times?

In **Paper 1** ([10.5281/zenodo.24689934](https://doi.org/10.5281/zenodo.24689934)), we established an end-to-end physical energy model (`E_eff/MAC` including laser WPE, ADC `FoM·2^b`, PCM write amortization, and O-E-O HBM activation round-trips) and showed that naive 6-bit optical training collapses (`val_loss = 7.21`, `PPL = 1350.6`), while Sleep-Wake consolidation reduces 3D medium writes **265×** (`4,500 → 17`) yet still plateaus at `val_loss = 6.89` (`PPL = 981.0`) due to two structural walls:
1. **The Backward Precision Wall** (6-bit forward/backward mismatch causes gradient norms to explode to `15–26`);
2. **The 4f Shift-Invariance Wall** (static 4f Fourier filters cannot perform input-dependent content routing like Attention or Mamba).

In **Paper 2** ([10.5281/zenodo.24703646](https://doi.org/10.5281/zenodo.24703646)), we break **both** walls with two hardware-native co-designs—**Asymmetric Physics-Aware Sleep-Wake Consolidation (`PAT-Sleep-Wake`)** and **WDM Input-Selective 4f Optical Wave Mixing ("Optical Mamba")**—slashing 6-bit drifted optical pretraining perplexity by **85.1% (`981.0 → 145.8`)** with **0 mask writes** and **54× lower peak gradient norm** (`25.79 → 0.477`):

<p align="center">
  <img src="assets/paper2/p2_fig2_breakthrough_convergence.png" alt="HoloFormer-3D v2 Convergence Breakthrough on 147.46M FineWeb-Edu Tokens" width="96%"/>
</p>

---

## Core Architecture: WDM Input-Selective 4f ("Optical Mamba") + PAT-Sleep-Wake

Instead of rewriting a 3D hologram per token (physically impossible at nanosecond latency), `WDMSelective4fWaveMixer` routes each token in **O(1) optical depth** across `M = 4` **passive, zero-write static wavelength filter banks** (multi-scale decay & oscillatory spatial masks etched once into the 4f Fourier plane) using bounded Mach-Zehnder electro-optic injection (`α_t = σ(W_α x_t) ∈ (0, 1)`) and balanced photodetector readout (`β_t = W_β x_t`).

<p align="center">
  <img src="assets/paper2/p2_fig1_architecture.png" alt="WDM Input-Selective 4f and Asymmetric PAT-Sleep-Wake Architecture" width="96%"/>
</p>

### Key Verified Properties
- **Strict Causality**: Verified future-token leakage `< 2.1 × 10^-7` (FP32 machine epsilon) via padded causal 4f FFT.
- **Zero Static Mask Writes**: 0 trainable parameters in the 4f spectral filter banks; energy-conserving L1-normalized passive optical kernels.
- **True Content-Dependent Routing**: Input-dependent Jacobian sensitivity `2.96` (`α_std = 0.219`, `β_std = 1.937`), consistently beating non-selective `R10` at **18 / 18 validation checkpoints**.
- **Parseval 2D-FFT Outlier Crushing**: Reduces activation crest factor `5.94 → 3.32` (`1.79×`) prior to 6-bit optical quantization, and `>10×` under synthetic `100×` LLM channel spikes.
- **54× Lower Peak Gradient Norm**: `R11` maintains `grad_norm ∈ [0.289, 0.477]` throughout 147.46M tokens (vs. `25.79` in `R3` and `14.97` in `R6`), with median PCM Sleep-Wake consolidation shock of only `+0.031` nats.

---

## Verified 147.46M-Token FineWeb-Edu Benchmarks (`L4_50M` Protocol)

All runs share **byte-identical MD5-verified FineWeb-Edu splits** (`train` 169.59M tokens MD5 `572bce89`, `val` 3.00M tokens MD5 `6d005dae`; 4,500 optimizer steps × 32,768 tokens/step = **147.46M tokens**). Full logs and hardware provenance are in [`results/all_results_merged.json`](results/all_results_merged.json) and [`results/EXPERIMENT_ENV_RECORD.md`](results/EXPERIMENT_ENV_RECORD.md).

| Run | Regime | Params | Optical PCM Writes | Final Val Loss | Final Val PPL | Peak Grad Norm | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `R0` *(Paper 1)* | Digital Transformer (BF16 Baseline) | 64.28M | 4,500 (Digital) | `4.0022` | `54.72` | ~0.8 | 28.3 min *(4080S)* |
| `R1` *(Paper 1)* | HoloFormer-3D v1 Ideal (Noiseless) | 42.62M | 4,500 | `4.5833` | `97.84` | ~0.8 | 84.9 min *(4080S)* |
| `R3` *(Paper 1)* | v1 Per-Step 6-bit ENOB + 2% Drift | 42.62M | 4,500 | `7.2083` | `1350.61` | `25.79` | 63.3 min *(5090)* |
| `R6` *(Paper 1)* | v1 Sleep-Wake 6-bit PCM *(Noisy Bwd)* | 42.62M | **17** | `6.8886` | `981.01` | `14.97` | 61.8 min *(6000D)* |
| **`R10` *(Paper 2)*** | **v2 PAT-Sleep-Wake (6-bit + 2% Drift)** | 42.62M | **17** | **`5.0381`** | **`154.18`** *(−84.3% vs R6)* | **`1.901`** | 62.4 min *(5090)* |
| **`R11` *(Paper 2)*** | **v2 WDM-Selective 4f + PAT-Sleep-Wake** | 46.35M | **17** *(0 mask)* | **`4.9820`** | **`145.76`** *(−85.1% vs R6)* | **`0.477`** | 64.3 min *(5090)* |

<p align="center">
  <img src="assets/paper2/p2_fig3_gradient_and_selectivity.png" alt="Gradient Stability and WDM Selectivity" width="96%"/>
</p>

<details>
<summary><b>Click to view PCM Sleep-Wake Shock Dynamics & End-to-End Energy Pareto (Paper 2 Figs. 4–5)</b></summary>
<p align="center">
  <img src="assets/paper2/p2_fig4_pcm_sleep_wake_shocks.png" alt="PCM Sleep-Wake Consolidation Shocks" width="94%"/>
  <br/><br/>
  <img src="assets/paper2/p2_fig5_energy_and_pareto.png" alt="End-to-End Optical Energy and Pareto Frontier" width="94%"/>
</p>
</details>

> **Scope Transparency**: All experiments combine physics-faithful GPU simulations (`PyTorch 2.8.0+cu128`, `RTX 4080 SUPER / RTX 5090 / RTX 6000D Blackwell`) with 220 nm SOI coupled-mode S-parameter, complex-index PCM, and foundry Monte Carlo circuit modeling (`holoformer3d/photonic_circuit_sim.py`). Physical photonic hardware-in-the-loop (HIL) validation on fabricated silicon-photonic / photonic NPU testbeds is our top priority in the [Next-Stage Roadmap](docs/ROADMAP_NEXT.md).

---

## 220 nm SOI Silicon-Photonic Circuit Verification (JLT Co-Design)

To bridge system-level optical pretraining with realistic **220 nm × 500 nm C-band SOI** foundry physics (part of our manuscript currently under review at *IEEE/Optica Journal of Lightwave Technology*), [`holoformer3d/photonic_circuit_sim.py`](holoformer3d/photonic_circuit_sim.py) performs coupled-mode S-parameter modeling, complex-index PCM comparison ($\mathrm{GSST}$ vs. $\mathrm{Sb}_2\mathrm{Se}_3$), 1,000-die DUV foundry + thermal Monte Carlo, link-budget / die-area accounting, and Error-Feedback Sleep-Wake (`EF-PAT`) verification—running end-to-end in **~5 seconds on a standard CPU**:

<p align="center">
  <img src="assets/fig_photonic_circuit_verification.png" alt="220 nm SOI Silicon-Photonic Circuit Verification: WDM MRR Bank, GSST vs Sb2Se3 Phasor Collapse, Foundry Contour, Link Budget and EF-PAT" width="98%"/>
</p>

### Key Silicon-Photonic Findings ([`results/photonic_circuit_sim_results.json`](results/photonic_circuit_sim_results.json))
- **4-WDM SOI MRR Filter Bank** ($\Delta\lambda = 2.0\text{ nm}$ at `1547/1549/1551/1553 nm`, $R \approx 10\ \mu\text{m}$, $r=0.94$): `FSR = 9.141 nm`, `Q = 4,303`, drop insertion loss **`0.101 dB`**, worst adjacent crosstalk **`−20.25 dB`**. Plugging the exact coupled-mode crosstalk matrix directly into PyTorch `WDMSelective4fWaveMixer` induces only **`1.07%` relative L2 error (`39.4 dB` SNR, >6.2-bit fidelity)**.
- **Complex-Index PCM Material Wall ($\mathrm{GSST}$ vs. $\mathrm{Sb}_2\mathrm{Se}_3$)**:
  - **Lossy $\mathrm{GSST}$** ($n_c = 5.08 + 0.35i$, $L_\pi = 10.01\ \mu\text{m}$): **`5.43 dB`** crystalline arm absorption collapses the MZI phasor inward ($|\tau| \to 0.535$), crushing 6-bit weight ENOB to **`1.65` naive / `2.02` bits with LUT**.
  - **Ultra-low-loss $\mathrm{Sb}_2\mathrm{Se}_3$** ($n_c = 4.05 + 10^{-4}i$, $L_\pi = 23.02\ \mu\text{m}$): **`0.00036 → 0.0036 dB`** loss across a full $\pi$ phase shift preserves the unit circle, sustaining `4.32` bits open-loop under `0.8%` pulse jitter (>5.5 bits with closed-loop verify-write) and cutting single-hop tile excess link loss from `9.92 dB` to **`7.20 dB`**.
- **1,000-Die Foundry & Thermal Monte Carlo** ($\sigma_w = 5\text{ nm}, \sigma_h = 2\text{ nm}$): Raw fabrication spread $\sigma_{\Delta\lambda} = 4.86\text{ nm}$ requires one-time static trim; post-trim within $\Delta T \le 2\text{ K}$, 95th-percentile crosstalk stays `< −15 dB` (median `−19.28 dB` at 1 K, `−17.74 dB` at 2 K).
- **Die Area**: An $N = 128$ $\mathrm{Sb}_2\mathrm{Se}_3$ optical tile occupies **`20.5 mm²`**, while the entire 4-WDM 4f selective filter bank adds only **`0.072 mm²` (`0.35%`)**.
- **Error-Feedback Sleep-Wake (`EF-PAT`, `R13`)**: Retaining the top-$r$ truncated SVD of unwritten PCM quantization residuals reduces post-init Sleep-Wake output L2 shock by **`1.38×`** at 6-bit PCM (`4.08% → 2.96%`) and **`1.09×`** at 4-bit PCM (`10.62% → 9.73%`), revealing a $\sim\sqrt{r/N}$ rank bottleneck against full-rank quantization noise.

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
git clone https://github.com/vvj0507/HoloFormer-3D.git
cd HoloFormer-3D
pip install -r requirements.txt
```

### 2. Run 220 nm SOI Silicon-Photonic Circuit Verification (~5 seconds on CPU)
Reproduces [`results/photonic_circuit_sim_results.json`](results/photonic_circuit_sim_results.json) and the 4-panel figure [`assets/fig_photonic_circuit_verification.png`](assets/fig_photonic_circuit_verification.png):
```bash
python3 holoformer3d/photonic_circuit_sim.py
```

### 3. Run Fast CPU Physics & Unit Verification Suite (< 15 seconds)
Verifies strict causal 4f zero-leakage (`< 2.1e-7`), WDM content-dependent Jacobian sensitivity, zero mask trainable parameters, asymmetric PAT backward gradients, and v1 backward compatibility:
```bash
python3 holoformer3d/verify_v2_breakthrough.py
python3 holoformer3d/verify_optimization.py
```

### 4. Reproduce Paper 2 Figures Directly from Verified Logs
```bash
python3 scripts/reproduce_paper2_figures.py
```

### 5. Re-Run Full 147.46M-Token Pretraining on a Single GPU
Runs `R10` and `R11` on FineWeb-Edu (~62–64 min/run on a single RTX 5090 / RTX 6000D / A100):
```bash
HOLO_NO_RECOMPUTE=1 python3 run_holoformer3d.py \
  --preset L4_50M \
  --dataset fineweb_edu \
  --micro_batch 16 \
  --runs R10_SleepWake_PAT_6bit R11_WDM_Selective4f_PAT_6bit \
  --skip_r8
```

*(For 4-bit ultra-low-precision stress tests, pass `--runs R12_WDM_Selective4f_PAT_4bit` or `--runs R13_WDM_Selective4f_EFPAT_4bit`.)*

---

## Repository Structure

```text
HoloFormer-3D/
├── holoformer3d/
│   ├── optical_physics.py         # Parseval2DFFT, Causal4f, WDMSelective4fWaveMixer, PAT-Sleep-Wake, EF-PAT, PCM/ENOB/Drift physics
│   ├── photonic_circuit_sim.py    # 220 nm SOI coupled-mode S-param, GSST vs Sb2Se3 PCM, 1000-die MC, link budget & EF-PAT (~5s CPU)
│   ├── models.py                  # HoloFormer3D (v1 & v2), ReversibleOpticalChunk, Digital Transformer baseline
│   ├── energy_model.py            # End-to-end optical energy model (laser WPE, ADC, PCM write amortization, O-E-O HBM)
│   ├── trainer.py                 # Full R0–R13 experiment suite, FineWeb-Edu streaming, Sleep-Wake consolidation loop
│   ├── plotting.py                # Publication plotting utilities
│   ├── verify_v2_breakthrough.py  # Fast unit & physics verification for WDM-4f + PAT-Sleep-Wake
│   ├── verify_optimization.py     # Numerical equivalence tests for tiled optical matmul & Parseval 2D-FFT
│   └── smoke_test.py              # End-to-end CPU smoke test
├── run_holoformer3d.py            # Standalone single-GPU runner with auto-resume & VRAM-safe batching
├── scripts/
│   └── reproduce_paper2_figures.py # Reproduces all 5 Paper 2 figures from results/all_results_merged.json
├── results/
│   ├── all_results_merged.json    # Complete verified trajectories for R0, R1, R3, R6, R10, R11 + stress tests
│   ├── photonic_circuit_sim_results.json # Verified 220 nm SOI S-param, PCM, Monte Carlo, link budget & EF-PAT JSON
│   └── EXPERIMENT_ENV_RECORD.md   # Exact GPU, CUDA, PyTorch, and dataset MD5 provenance
├── assets/
│   ├── fig_photonic_circuit_verification.png # 300-DPI 4-panel 220 nm SOI circuit verification figure
│   ├── paper1/                    # Key English figures from Paper 1
│   └── paper2/                    # All 5 high-DPI English figures from Paper 2
├── docs/
│   └── ROADMAP_NEXT.md            # Open research tracks (4-bit R12/R13, looped optical weights, optical DFA, HIL)
├── CITATION.cff                   # GitHub native citation metadata
├── requirements.txt
└── LICENSE                        # MIT License
```

---

## Companion Preprints & Citation

Both open-access preprints (English PDF + Chinese DOCX + archived data bundles) are permanently archived on Zenodo:

1. **Paper 1 (Physical Boundaries & HoloFormer-3D v1)**:
   Yijia Jiang (2026). *From GPU Matrix Multiply-Accumulate to 3D Optical & Holographic Tensor Computing: End-to-End Physical Boundaries and the HoloFormer-3D Co-Design*. Zenodo. **DOI**: [10.5281/zenodo.24689934](https://doi.org/10.5281/zenodo.24689934)
2. **Paper 2 (WDM Input-Selective 4f + Asymmetric PAT-Sleep-Wake)**:
   Yijia Jiang (2026). *Breaking the Backward Precision and Shift-Invariance Walls of 3D Optical LLM Pretraining: WDM Input-Selective 4f Mixing and Asymmetric Physics-Aware Sleep-Wake Consolidation*. Zenodo. **DOI**: [10.5281/zenodo.24703646](https://doi.org/10.5281/zenodo.24703646)

```bibtex
@article{jiang2026holoformer3d_v2,
  title   = {Breaking the Backward Precision and Shift-Invariance Walls of 3D Optical LLM Pretraining: WDM Input-Selective 4f Mixing and Asymmetric Physics-Aware Sleep-Wake Consolidation},
  author  = {Jiang, Yijia},
  year    = {2026},
  month   = {nov},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.24703646},
  url     = {https://doi.org/10.5281/zenodo.24703646}
}

@article{jiang2026holoformer3d_v1,
  title   = {From GPU Matrix Multiply-Accumulate to 3D Optical \& Holographic Tensor Computing: End-to-End Physical Boundaries and the HoloFormer-3D Co-Design},
  author  = {Jiang, Yijia},
  year    = {2026},
  month   = {nov},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.24689934},
  url     = {https://doi.org/10.5281/zenodo.24689934}
}
```

---

## License & Collaboration

- Code is released under the **MIT License** ([LICENSE](LICENSE)).
- Preprint PDFs and figures on Zenodo are released under **CC-BY-4.0**.
- Interested in photonic hardware-in-the-loop (HIL) validation, 4-bit optical quantization (`R12`), or silicon-photonics co-simulation (`SAX` / `gdsfactory` / `Meep`)? Open an Issue or check out [`docs/ROADMAP_NEXT.md`](docs/ROADMAP_NEXT.md)!
