# HoloFormer-3D Experimental Environment & Reproducibility Audit Record

**Date**: 2026-11-30  
**Task**: Controlled 147.46M-token FineWeb-Edu pretraining (`R0` / `R1` / `R3` / `R6`) + `R8` physical stress sweep  
**Preset**: `L4_50M` (identical across all runs)

---

## 1. Hardware Instances

| ID | Platform | GPU Spec | Runs Executed |
|---|---|---|---|
| **A** | AutoDL On-Demand | NVIDIA RTX 4080 SUPER 32 GB (Driver 595.71.05) | `R0` (28.3 min), `R1` (85 min) |
| **B** | AutoDL On-Demand | NVIDIA RTX 5090 32 GB | `R3` (63 min, 38.7–41.4k tok/s), `R8` |
| **C** | AutoDL On-Demand | NVIDIA RTX 6000D 84 GB (Blackwell `sm_120`) | `R6` (~40.0k tok/s, resumed across 2 checkpoints to step 4,500) |

### Unified Software Stack (Identical Across All 3 Instances)
- **OS**: Ubuntu 22.04.5 LTS
- **Python**: 3.12.3
- **PyTorch**: 2.8.0+cu128 (CUDA 12.8 with Blackwell `sm_120` support)
- **Key Packages**: `tiktoken`, `datasets`, `transformers`, `scipy`, `matplotlib`

---

## 2. Code Optimization Versions & Equivalence Verification

| Version | `optical_physics.py` MD5 | Key Implementation Details |
|---|---|---|
| **v1** | `679909d54c99c41e4a4ae9be238a9b45` | Initial reference: per-tile Python loop + reversible recomputation |
| **v2** | `cc82f043777a7fa040bbaf4a8532525b` | Batched `bmm` tile execution, BF16 autocast in backward, precomputed 2D-DHT matrix, zero-copy shuffle |
| **v3** | `477c7b2fb2ab66277bf5e62c083cd094` | All of v2 + TorchInductor 2D fused quantization (`torch.compile(dynamic=True, fullgraph=True)`), `HOLO_NO_RECOMPUTE=1` for training (exact reversible inversion retained during eval & `R8`), `--micro_batch` override |

- **Per-Run Mapping**: `R0` (v1), `R1` (v1 → v2 at step 1,000), `R3` (v3), `R6` (v3, 2 checkpoint resumes), `R8` (v3 + `HOLO_DISABLE_COMPILE=1` eager mode to avoid dynamo recompile cap).
- **Equivalence Note**: Deterministic forward/backward mathematical equivalence across v1–v3 was verified via `holoformer3d/verify_optimization.py` (zero deterministic error). Stochastic noisy paths have minor RNG-ordering differences across versions.

---

## 3. Dataset Integrity (MD5-Verified Identical Across All 3 GPUs)

- **Corpus**: `HuggingFaceFW/fineweb-edu` (`sample-10BT`), GPT-2 BPE (`tiktoken`, `uint16`)
- **`fineweb_edu_L4_50M_train.bin`**: `339,180,554` bytes (`169.59M` tokens), MD5 `572bce8926dfdc45c8a76f8063fb7389`
- **`fineweb_edu_L4_50M_val.bin`**: `6,001,280` bytes (`3.00M` tokens), MD5 `6d005dae4dbf15a69c7832f41b8a2fed`

---

## 4. Training Hyperparameters (`L4_50M`, Unified)

- `d_model = 512`, `seq_len = 512`, `V = 50,257`
- Layers: `R0` = 12 Transformer layers; `R1`/`R3`/`R6` = 16 reversible optical layers (`K = 4` chunks, `N_tile = 128`)
- Batching: `micro_batch = 16 × grad_accum = 4` = `32,768` tokens/step × `4,500` steps = **`147.46M` tokens/run**
- Optimizer: `AdamW`, peak `lr = 6e-4` (cosine decay), `200`-step warmup, `weight_decay = 0.1`
- Sleep-Wake (`R6`): boundary low-rank adapter `rank = 32`, consolidation every `250` steps (17 logged exposures at steps `250, 500, ..., 4250`)

---

## 5. Final Completed Results

| Run | GPU | Final Val Loss | Final PPL | Best Val Loss | Notes |
|---|---|---|---|---|---|
| `R0` (Digital Transformer BF16) | RTX 4080 SUPER | `4.0022` | `54.72` | `4.0022` | 28.3 min |
| `R1` (HoloFormer-3D Ideal) | RTX 4080 SUPER | `4.5833` | `97.84` | `4.5833` | 85 min, revSNR ~50.5 dB |
| `R3` (6-bit ENOB + 2% Drift, Per-Step) | RTX 5090 | `7.2083` | `1350.61` | `6.6802` | 63 min, high late-stage variance |
| `R6` (Sleep-Wake 6-bit PCM, 17 Writes) | RTX 6000D (Blackwell) | `6.8886` | `981.01` | `6.8477` | 40.0k tok/s, beats `R3` by −0.32 nats (−27.4% PPL) |
| `R8` (Parseval 4-bit Outlier Sweep) | RTX 5090 | — | — | — | At 100σ spike: Crest `11.70 → 2.84` (4.12×), L2 error `0.8215 → 0.2429` (3.38×). Note: `R8` Probe 2 (`grad_cosine`) from the pre-fix run was excluded from publication figures due to a checkpoint key-remapping bug subsequently fixed in `trainer.py`. |
| `R10` (Paper 2: PAT-Sleep-Wake 6-bit + 2% Drift, 17 Writes) | RTX 5090 | `5.0381` | `154.18` | `5.0381` | 62.4 min, −84.3% PPL vs `R6`, grad_norm max `1.901` |
| `R11` (Paper 2: WDM-Selective 4f + PAT-Sleep-Wake, 17 Writes, 0 Mask Writes) | RTX 5090 | `4.9820` | `145.76` | `4.9820` | 64.3 min, −85.1% PPL vs `R6`, beats `R10` at 18/18 val checkpoints, grad_norm max `0.477` |
