<div align="center">

# HoloFormer-3D

**End-to-End Physical Boundaries, WDM Input-Selective 4f Mixing ("Optical Mamba"), and Asymmetric Physics-Aware Sleep-Wake Consolidation for 3D Optical LLM Pretraining**

[![Paper 1 DOI](https://img.shields.io/badge/Paper%201%20(Zenodo)-10.5281%2Fzenodo.24689934-0077b6?style=for-the-badge&logo=zenodo)](https://doi.org/10.5281/zenodo.24689934)
[![Paper 2 DOI](https://img.shields.io/badge/Paper%202%20(Zenodo)-10.5281%2Fzenodo.24703646-0f766e?style=for-the-badge&logo=zenodo)](https://doi.org/10.5281/zenodo.24703646)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg?style=for-the-badge)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c?style=for-the-badge&logo=pytorch)](https://pytorch.org/)

*Author: **Yijia Jiang** (Independent Researcher)*

[Paper 1 PDF (Zenodo)](https://doi.org/10.5281/zenodo.24689934) · [Paper 2 PDF (Zenodo)](https://doi.org/10.5281/zenodo.24703646) · [Empirical Logs (`results/`)](results/all_results_merged.json) · [Next-Stage R&D Roadmap](docs/ROADMAP_NEXT.md)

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

> **Scope Transparency**: All experiments are physics-faithful GPU simulations (`PyTorch 2.8.0+cu128`, `RTX 4080 SUPER / RTX 5090 / RTX 6000D Blackwell`) modeling 6-bit ENOB quantization, Poisson shot noise, 2% forward/backward optical phase drift, and asymmetric 6-bit PCM Sleep-Wake write shocks. Physical photonic hardware-in-the-loop (HIL) validation (e.g., on photonic NPU / silicon-photonics testbeds) is our top priority in the [Next-Stage Roadmap](docs/ROADMAP_NEXT.md).

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
git clone https://github.com/<your-username>/HoloFormer-3D.git
cd HoloFormer-3D
pip install -r requirements.txt
```

### 2. Run Fast CPU Verification Suite (< 15 seconds)
Verifies strict causal 4f zero-leakage (`< 2.1e-7`), WDM content-dependent Jacobian sensitivity, zero mask trainable parameters, asymmetric PAT backward gradients, and v1 backward compatibility:
```bash
python3 holoformer3d/verify_v2_breakthrough.py
python3 holoformer3d/verify_optimization.py
```

### 3. Reproduce Paper 2 Figures Directly from Verified Logs
```bash
python3 scripts/reproduce_paper2_figures.py
```

### 4. Re-Run Full 147.46M-Token Pretraining on a Single GPU
Runs `R10` and `R11` on FineWeb-Edu (~62–64 min/run on a single RTX 5090 / RTX 6000D / A100):
```bash
HOLO_NO_RECOMPUTE=1 python3 run_holoformer3d.py \
  --preset L4_50M \
  --dataset fineweb_edu \
  --micro_batch 16 \
  --runs R10_SleepWake_PAT_6bit R11_WDM_Selective4f_PAT_6bit \
  --skip_r8
```

*(For 4-bit ultra-low-precision stress tests, pass `--runs R12_WDM_Selective4f_PAT_4bit`.)*

---

## Repository Structure

```text
HoloFormer-3D/
├── holoformer3d/
│   ├── optical_physics.py         # Parseval2DFFT, Causal4f, WDMSelective4fWaveMixer, PAT-Sleep-Wake, PCM/ENOB/Drift physics
│   ├── models.py                  # HoloFormer3D (v1 & v2), ReversibleOpticalChunk, Digital Transformer baseline
│   ├── energy_model.py            # End-to-end Eq. (2) optical energy model (laser, ADC, PCM write amortization, O-E-O HBM)
│   ├── trainer.py                 # Full R0–R12 experiment suite, FineWeb-Edu streaming, Sleep-Wake consolidation loop
│   ├── plotting.py                # Publication plotting utilities
│   ├── verify_v2_breakthrough.py  # Fast unit & physics verification for WDM-4f + PAT-Sleep-Wake
│   ├── verify_optimization.py     # Numerical equivalence tests for tiled optical matmul & Parseval 2D-FFT
│   └── smoke_test.py              # End-to-end CPU smoke test
├── run_holoformer3d.py            # Standalone single-GPU runner with auto-resume & VRAM-safe batching
├── scripts/
│   └── reproduce_paper2_figures.py # Reproduces all 5 Paper 2 figures from results/all_results_merged.json
├── results/
│   ├── all_results_merged.json    # Complete verified trajectories for R0, R1, R3, R6, R10, R11 + stress tests
│   └── EXPERIMENT_ENV_RECORD.md   # Exact GPU, CUDA, PyTorch, and dataset MD5 provenance
├── assets/
│   ├── paper1/                    # Key English figures from Paper 1
│   └── paper2/                    # All 5 high-DPI English figures from Paper 2
├── docs/
│   └── ROADMAP_NEXT.md            # 4 open research tracks (4-bit R12, looped optical weights, optical DFA, SAX/Meep HIL)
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
