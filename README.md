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

## Verified 147.46M-Token FineWeb-Edu Benchmarks (`L4_50M` Protocol — Complete 10-Run Clean Suite)

All 10 runs share **byte-identical MD5-verified FineWeb-Edu splits** (`train` 169.59M tokens MD5 `572bce89`, `val` 3.00M tokens MD5 `6d005dae`; 4,500 optimizer steps × 32,768 tokens/step = **147.46M tokens**). Full logs and hardware provenance are in [`results/all_results_merged.json`](results/all_results_merged.json) and [`results/EXPERIMENT_ENV_RECORD.md`](results/EXPERIMENT_ENV_RECORD.md).

| Run | Regime & Physical Configuration | Params | Optical PCM Writes | Final Val Loss | Final Val PPL | Peak Grad Norm | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `R0` *(Paper 1)* | Digital Transformer (BF16 Baseline) | 64.28M | 4,500 (Digital) | `4.0022` | `54.72` | `0.574` | 28.3 min *(4080S)* |
| `R1` *(Paper 1)* | HoloFormer-3D v1 Ideal (Trainable 4f Mask) | 42.62M | 4,500 | `4.5833` | `97.84` | `0.711` | 85.0 min *(4080S)* |
| **`R9` *(v2.3)*** | **v2 Passive 0-Write 4-WDM 4f (Noiseless Ideal)** | **42.29M** | **4,500 *(0 mask)*** | **`4.5871`** | **`98.21`** | **`0.500`** | 50.2 min *(A100)* |
| `R3` *(Paper 1)* | v1 Per-Step 6-bit ENOB + 2% Drift | 42.62M | 4,500 | `7.2083` | `1350.61` | `25.793` | 63.3 min *(5090)* |
| `R6` *(Paper 1)* | v1 Sleep-Wake 6-bit PCM *(Noisy Bwd)* | 46.81M | **17** | `6.8886` | `981.01` | `31.133` | 61.8 min *(6000D)* |
| **`R10` *(Paper 2)*** | **v2 PAT-Sleep-Wake (6-bit + 2% Drift)** | 46.81M | **17** | **`5.0381`** | **`154.18`** *(−84.3% vs R6)* | **`1.901`** | 62.4 min *(5090)* |
| **`R11` *(Paper 2)*** | **v2 Flagship: WDM-4f + PAT (6-bit Abstract)** | **46.35M** | **17** *(0 mask)* | **`4.9820`** | **`145.76`** *(−85.1% vs R6)* | **`0.477`** | 64.3 min *(5090)* |
| **`R15` *(v2.3 SOI)*** | **v3 Real 220 nm SOI $\mathrm{Sb}_2\mathrm{Se}_3$ + 2 K MRR Xtalk (`−17.7 dB`)** | **46.35M** | **17** *(0 mask)* | **`5.0031`** | **`148.87`** *(+0.021 vs R11)* | **`0.475`** | 89.5 min *(A100)* |
| **`R14` *(v2.3 SOI)*** | **v3 Real 220 nm SOI GSST\* (`5.43 dB` loss) + 2 K MRR Xtalk** | **46.35M** | **17** *(0 mask)* | **`4.9767*`** | **`145.00*`** *(+2.72 dB laser)* | **`0.495`** | 65.1 min *(AutoDL)* |
| **`R12` *(v2.3 4-bit)*** | **v2 Extreme 4-Bit: WDM-4f + PAT (4-bit + 2% Drift)** | **46.35M** | **17** *(0 mask)* | **`5.4649`** | **`236.26`** *(−75.9% vs R6)* | **`0.430`** *(Lowest!)* | 86.6 min *(A100)* |

> \*`R14` (GSST) is co-simulated at equalized 6-bit receiver ENOB, which physically requires **`+2.72 dB` (`1.87×` per hop / `3.50×` across 2-stage Monarch tiles)** higher laser power than ultra-low-loss $\mathrm{Sb}_2\mathrm{Se}_3$ (`R15`) to offset GSST's `5.43 dB` crystalline arm absorption.

<p align="center">
  <img src="assets/fig_r14_r15_real_soi_cosim.png" alt="220 nm SOI Real-Device Co-Simulation: R14 GSST vs R15 Sb2Se3 + 2K MRR Crosstalk" width="98%"/>
</p>

<details>
<summary><b>Click to view R9 (Ideal 0-Write) & R12 (4-Bit Boundary) Ablation Supplement + Paper 2 Figs. 3–5</b></summary>
<p align="center">
  <img src="assets/fig_r9_r12_ablation_supplement.png" alt="R9 Ideal Passive WDM and R12 Extreme 4-Bit Optical Pretraining Supplement" width="96%"/>
  <br/><br/>
  <img src="assets/paper2/p2_fig3_gradient_and_selectivity.png" alt="Gradient Stability and WDM Selectivity" width="94%"/>
  <br/><br/>
  <img src="assets/paper2/p2_fig4_pcm_sleep_wake_shocks.png" alt="PCM Sleep-Wake Consolidation Shocks" width="94%"/>
  <br/><br/>
  <img src="assets/paper2/p2_fig5_energy_and_pareto.png" alt="End-to-End Optical Energy and Pareto Frontier" width="94%"/>
</p>
</details>

> **Scope & Numerical Reproducibility Transparency**: All experiments combine physics-faithful GPU simulations (`RTX 4080 SUPER / RTX 5090 / RTX 6000D / A100-SXM4-40GB`) with exact 220 nm SOI coupled-mode S-parameter, Lorentz–Lorenz complex-index PCM, and 1,000-die foundry Monte Carlo modeling (`holoformer3d/photonic_circuit_sim.py`, `holoformer3d/optical_physics.py`). Note that [`run_holoformer3d.py`](run_holoformer3d.py) explicitly sets `allow_tf32 = False` to prevent silent FP32/TF32 numerical corruption observed in upstream `PyTorch 2.14.1+cu130` on A100 (training uses native BF16 Tensor Cores with zero speed penalty). Physical photonic hardware-in-the-loop (HIL) validation on fabricated silicon-photonic / photonic NPU testbeds is our top priority in the [Next-Stage Roadmap](docs/ROADMAP_NEXT.md).

---

## 220 nm SOI Silicon-Photonic Circuit Verification & End-to-End Co-Simulation (JLT Co-Design)

To bridge system-level optical pretraining with realistic **220 nm × 500 nm C-band SOI** foundry physics (manuscript currently under review at *IEEE/Optica Journal of Lightwave Technology*), [`holoformer3d/photonic_circuit_sim.py`](holoformer3d/photonic_circuit_sim.py) performs coupled-mode S-parameter modeling, complex-index PCM comparison ($\mathrm{GSST}$ vs. $\mathrm{Sb}_2\mathrm{Se}_3$), 1,000-die DUV foundry + thermal Monte Carlo, link-budget / die-area accounting, and Error-Feedback Sleep-Wake (`EF-PAT`) verification—running end-to-end in **~5 seconds on a standard CPU**:

<p align="center">
  <img src="assets/fig_photonic_circuit_verification.png" alt="220 nm SOI Silicon-Photonic Circuit Verification: WDM MRR Bank, GSST vs Sb2Se3 Phasor Collapse, Foundry Contour, Link Budget and EF-PAT" width="98%"/>
</p>

### Key Silicon-Photonic & End-to-End Co-Simulation Findings ([`results/photonic_circuit_sim_results.json`](results/photonic_circuit_sim_results.json))
- **4-WDM SOI MRR Filter Bank** ($\Delta\lambda = 2.0\text{ nm}$ at `1547/1549/1551/1553 nm`, $R \approx 10\ \mu\text{m}$, $r=0.94$): `FSR = 9.141 nm`, `Q = 4,303`, drop insertion loss **`0.101 dB`**, worst adjacent crosstalk **`−20.25 dB`** (`−17.68 dB` at $\Delta T = 2\text{ K}$). Plugging this exact $4\times 4$ matrix into end-to-end 147.46M-token training (`R15`) yields `PPL = 148.87` (`+0.021` nats vs. abstract `R11`).
- **Complex-Index PCM Material Wall ($\mathrm{GSST}$ vs. $\mathrm{Sb}_2\mathrm{Se}_3$)**:
  - **Single-Cell Uniform Benchmark**: Lossy $\mathrm{GSST}$ ($n_c = 5.08 + 0.35i$, `5.43 dB` crystalline arm loss) spirals inward to $|\tau| = 0.535$, clipping uniform weights below `−0.5588` and capping 6-bit LUT ENOB at **`2.02` bits**; ultra-low-loss $\mathrm{Sb}_2\mathrm{Se}_3$ (`0.0036 dB` loss) preserves the unit circle and sustains **`4.32` bits** open-loop under `0.8%` pulse jitter (`>5.5` bits with closed-loop verify-write), cutting single-hop tile excess link loss from `9.92 dB` to **`7.20 dB`**.
  - **End-to-End LLM Co-Simulation (`R14` vs. `R15`)**: Because real Gaussian LLM tile weights place `93.98%` of entries above GSST's `−0.5588` clip floor—where GSST's absorption-flattened MZI slope cuts open-loop `0.8%` core jitter error by `20.4%` (`8.45%` vs. `10.61%`)—**PAT-Sleep-Wake rescues GSST algorithmically at equalized 6-bit receiver SNR (`PPL = 145.00`, median shock `+0.0202` vs. `+0.0327` nats after a `5.2×` worse Exposure #1 shock)**. However, holding receiver SNR constant forces GSST to burn **`+2.72 dB` (`1.87×`/hop, `3.50×` 2-stage)** extra laser power; under a fixed chip laser budget, GSST degrades toward the 4-bit `R12` regime (`PPL = 236.26`). Thus, $\mathrm{Sb}_2\mathrm{Se}_3$'s decisive system advantage in PAT-trained LLMs is **optical link-budget and laser-power efficiency**.
- **Extreme 4-Bit Pretraining (`R12`) & Passive Zero-Write Equivalence (`R9`)**: `R9` (`PPL = 98.21`) matches trainable 4f `R1` (`97.84`) within `+0.0038` nats using 0 mask writes, cleanly decomposing `R0 → R11` into `+0.585` nats architectural + `+0.395` nats 6-bit physical cost. `R12` converges monotonically at **4-bit ENOB + 2% drift + 17 PCM writes** (`PPL = 236.26`, `PeakGN = 0.430` — lowest of all 10 runs, `18.68 fJ/MAC` optical MAC energy, even as reversible inversion SNR drops to `−20.29 dB`).
- **1,000-Die Foundry & Thermal Monte Carlo** ($\sigma_w = 5\text{ nm}, \sigma_h = 2\text{ nm}$): Raw fabrication spread $\sigma_{\Delta\lambda} = 4.86\text{ nm}$ requires one-time static trim; post-trim within $\Delta T \le 2\text{ K}$, 95th-percentile crosstalk stays `< −15 dB`. Die area: **`20.5 mm²`** for an $N=128$ $\mathrm{Sb}_2\mathrm{Se}_3$ tile vs. **`0.072 mm²` (`0.35%`)** for the entire 4-WDM 4f bank.
- **Error-Feedback Sleep-Wake (`EF-PAT`, `R13`)**: Retains top-$r$ truncated SVD of unwritten PCM residuals, reducing post-init output L2 shock by **`1.38×`** (6-bit) and **`1.09×`** (4-bit), exposing a $\sim\sqrt{r/N}$ rank bottleneck.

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

*(For 4-bit stress tests or real 220 nm SOI device co-simulation, pass `--runs R9_WDM_Selective4f_Ideal R12_WDM_Selective4f_PAT_4bit R15_SOI_Sb2Se3_RealPhysics R14_SOI_GSST_RealPhysics`.)*

---

## Repository Structure

```text
HoloFormer-3D/
├── holoformer3d/
│   ├── optical_physics.py         # Parseval2DFFT, Causal4f, WDMSelective4fWaveMixer, PAT-Sleep-Wake, EF-PAT, 220nm SOI PCM/MRR ops
│   ├── photonic_circuit_sim.py    # 220 nm SOI coupled-mode S-param, GSST vs Sb2Se3 PCM, 1000-die MC, link budget & EF-PAT (~5s CPU)
│   ├── models.py                  # HoloFormer3D (v1 & v2), ReversibleOpticalChunk, Digital Transformer baseline
│   ├── energy_model.py            # End-to-end optical energy model (laser WPE, ADC, PCM write amortization, O-E-O HBM)
│   ├── trainer.py                 # Full R0–R15 experiment suite, FineWeb-Edu streaming, Sleep-Wake consolidation loop
│   ├── plotting.py                # Publication plotting utilities
│   ├── verify_v2_breakthrough.py  # Fast unit & physics verification for WDM-4f + PAT-Sleep-Wake
│   ├── verify_optimization.py     # Numerical equivalence tests for tiled optical matmul & Parseval 2D-FFT
│   └── smoke_test.py              # End-to-end CPU smoke test
├── run_holoformer3d.py            # Standalone single-GPU runner with allow_tf32=False, auto-resume & VRAM-safe batching
├── scripts/
│   └── reproduce_paper2_figures.py # Reproduces all 5 Paper 2 figures from results/all_results_merged.json
├── results/
│   ├── all_results_merged.json    # Complete verified 10-run trajectories (R0, R1, R3, R6, R9, R10, R11, R12, R14, R15)
│   ├── photonic_circuit_sim_results.json # Verified 220 nm SOI S-param, PCM, Monte Carlo, link budget & EF-PAT JSON
│   └── EXPERIMENT_ENV_RECORD.md   # Exact GPU, CUDA, PyTorch, and dataset MD5 provenance
├── assets/
│   ├── fig_photonic_circuit_verification.png # 300-DPI 4-panel 220 nm SOI circuit verification figure
│   ├── fig_r14_r15_real_soi_cosim.png        # 300-DPI 3-panel Real 220 nm SOI co-simulation figure (R14 GSST vs R15 Sb2Se3)
│   ├── fig_r9_r12_ablation_supplement.png    # 300-DPI 3-panel R9 (Ideal 0-Write) & R12 (Extreme 4-Bit) supplement figure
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
