"""
Comprehensive Local CPU Verification & Smoke-Test Suite for HoloFormer-3D.

Verifies:
  1. Strict Autoregressive Causality (zero future token leakage) across all architectures.
  2. Exact Reversible TE/TM Gradient Equivalence vs standard PyTorch autograd.
  3. Parseval 2D-FFT Outlier Crushing & 4-bit ENOB Error Reduction.
  4. Dual-Timescale Sleep-Wake Consolidation & Selective AdamW Momentum Reset.
  5. Complete End-to-End 9-Run Suite (R0-R8) + Checkpoint Auto-Resume + Energy Model + Figs 6-10.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from holoformer3d.models import ModelConfig, UnifiedOpticalLM
from holoformer3d.optical_physics import (
    OpticalPhysicsConfig,
    Parseval2DFFT,
    apply_optical_enob,
    compute_crest_factor,
)
from holoformer3d.plotting import build_markdown_summary, generate_all_figures
from holoformer3d.trainer import (
    MemmapTokenDataset,
    PRESETS,
    build_experiment_suite,
    generate_synthetic_corpus,
    run_physical_stress_sweep,
    train_single_run,
)


def test_strict_causality():
    print("\n=== [TEST 1/5] Strict Autoregressive Causality Test ===")
    torch.manual_seed(0)
    for arch in ("transformer", "holoformer3d", "holoformer3d_hybrid"):
        cfg = ModelConfig(
            arch=arch,
            vocab_size=64,
            max_seq_len=32,
            d_model=64,
            n_layers=4,
            n_heads=4,
            ffn_dim=128,
            holo_ffn_dim=64,
            optical=OpticalPhysicsConfig(tile_size=16, reversible_chunk_size=2),
        )
        model = UnifiedOpticalLM(cfg).eval()
        x1 = torch.randint(0, 64, (2, 24))
        x2 = x1.clone()
        t_cut = 12
        # Perturb all tokens strictly AFTER t_cut
        x2[:, t_cut + 1 :] = (x2[:, t_cut + 1 :] + 17) % 64
        with torch.no_grad():
            y1, _ = model(x1)
            y2, _ = model(x2)
        max_diff = float((y1[:, : t_cut + 1] - y2[:, : t_cut + 1]).abs().max().item())
        future_diff = float((y1[:, t_cut + 1 :] - y2[:, t_cut + 1 :]).abs().max().item())
        print(f"  arch={arch:22s} | prefix_diff(<=t)={max_diff:.2e} | suffix_diff(>t)={future_diff:.2e}")
        assert max_diff < 1e-5, f"CAUSALITY VIOLATION in {arch}: {max_diff}"
        assert future_diff > 1e-3, f"Model {arch} output did not respond to perturbed tokens!"
    print("  [PASS] All 3 architectures are 100% strictly causal!")


def test_reversible_gradient_equivalence():
    print("\n=== [TEST 2/5] True Reversible TE/TM Autograd Equivalence Test ===")
    torch.manual_seed(42)
    cfg = ModelConfig(
        arch="holoformer3d",
        vocab_size=64,
        max_seq_len=16,
        d_model=64,
        n_layers=4,
        n_heads=4,
        holo_ffn_dim=64,
        optical=OpticalPhysicsConfig(
            tile_size=16,
            enable_optical_noise=False,
            reversible_chunk_size=4,  # All 4 layers in 1 reversible chunk!
        ),
    )
    m_rev = UnifiedOpticalLM(cfg).train()
    m_std = copy.deepcopy(m_rev).train()

    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    # Reversible custom backward
    m_rev.set_telemetry_tracking(True)
    _, loss_rev = m_rev(x, y)
    loss_rev.backward()
    inv_snr = m_rev.collect_telemetry()["rev_inv_snr_db"]

    # Standard PyTorch autograd (unrolled explicitly without custom Function)
    h = m_std.carrier_norm(m_std.tok_emb(x))
    e1, e2 = h.chunk(2, dim=-1)
    for ch in m_std.chunks:
        for blk in ch.blocks:
            e1 = e1 + blk.f_branch(e2)
            e2 = e2 + blk.g_branch(e1)
    logits_std = m_std.lm_head(m_std.final_norm(torch.cat((e1, e2), dim=-1)))
    loss_std = F.cross_entropy(logits_std.reshape(-1, logits_std.shape[-1]), y.reshape(-1))
    loss_std.backward()

    loss_diff = abs(float(loss_rev.item() - loss_std.item()))
    max_rel_grad_err = 0.0
    for (n1, p1), (n2, p2) in zip(m_rev.named_parameters(), m_std.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
        rel_err = float((p1.grad - p2.grad).norm().item() / (p2.grad.norm().item() + 1e-8))
        max_rel_grad_err = max(max_rel_grad_err, rel_err)

    print(f"  loss_diff={loss_diff:.2e} | max_rel_grad_err={max_rel_grad_err:.2e} | exact_inv_SNR={inv_snr:.1f} dB")
    assert loss_diff < 1e-5, f"Reversible forward mismatch: {loss_diff}"
    assert max_rel_grad_err < 5e-4, f"Reversible backward grad mismatch: {max_rel_grad_err}"
    assert inv_snr > 70.0, f"Exact reversible inversion SNR too low: {inv_snr}"
    print("  [PASS] Custom memory-saving ReversibleOpticalChunk matches PyTorch autograd exactly!")


def test_parseval_outlier_crushing():
    print("\n=== [TEST 3/5] Parseval 2D-FFT Outlier Crushing Test ===")
    torch.manual_seed(7)
    p2d = Parseval2DFFT(dim=256, tile_size=128)
    z = torch.randn(8, 32, 256)
    z[..., :4] *= 50.0  # Inject 50-sigma LLM channel outliers

    z_fft = p2d(z, track_crest=True)
    # Parseval norm conservation check
    norm_diff = float((z.norm() - z_fft.norm()).abs().item() / z.norm().item())
    # Self-inverse check
    z_inv = p2d(z_fft, track_crest=False)
    inv_err = float((z - z_inv).norm().item() / z.norm().item())

    # 4-bit optical fixed-point quantization error comparison
    cfg4 = OpticalPhysicsConfig(enable_optical_noise=True, enob_bits=4.0, block_fp_size=0, include_poisson_shot=True)
    q_raw = apply_optical_enob(z, cfg4, force_enable=True)
    q_fft = p2d(apply_optical_enob(z_fft, cfg4, force_enable=True))
    err_raw = float((q_raw - z).norm().item() / z.norm().item())
    err_fft = float((q_fft - z).norm().item() / z.norm().item())

    print(
        f"  Parseval norm_diff={norm_diff:.2e} | inv_err={inv_err:.2e} | "
        f"crest={p2d.last_crest_before:.2f}->{p2d.last_crest_after:.2f} "
        f"({p2d.last_crest_before/p2d.last_crest_after:.2f}x) | "
        f"4-bit L2 err: {err_raw:.4f} -> {err_fft:.4f} ({err_raw/err_fft:.2f}x better)"
    )
    assert norm_diff < 1e-5
    assert inv_err < 1e-5
    assert p2d.last_crest_before / p2d.last_crest_after > 2.5
    assert err_fft < err_raw * 0.5
    print("  [PASS] 2D-FFT Parseval preserves exact L2 norm & crushes outliers >2.5x!")


def test_sleep_wake_consolidation():
    print("\n=== [TEST 4/5] Dual-Timescale Sleep-Wake Consolidation Test ===")
    torch.manual_seed(99)
    cfg = ModelConfig(
        arch="holoformer3d",
        vocab_size=64,
        max_seq_len=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        holo_ffn_dim=64,
        optical=OpticalPhysicsConfig(
            tile_size=16,
            enable_optical_noise=True,
            enob_bits=6.0,
            sleep_wake_mode=True,
            boundary_rank=8,
            reversible_chunk_size=2,
        ),
    )
    m = UnifiedOpticalLM(cfg).train()
    stats = m.get_architecture_stats()
    assert stats["static_optical_bulk_params"] > 0, "Bulk optical weights should be static buffers in Sleep-Wake mode!"
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)

    # Run 5 Wake steps
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    w1_before = m.optical_linear_modules()[0].w1.clone()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        opt.step()
    # Verify bulk W1 did NOT change during Wake phase!
    assert torch.equal(w1_before, m.optical_linear_modules()[0].w1), "Bulk optical weight changed during Wake!"

    # Trigger Sleep exposure
    cons = m.consolidate_all_optical_volumes(optimizer=opt)
    w1_after = m.optical_linear_modules()[0].w1.clone()
    delta_norm = float((w1_after - w1_before).norm().item())
    # Verify s1_b was reset to zero & AdamW state cleared
    first_mod = m.optical_linear_modules()[0]
    assert float(first_mod.s1_b.abs().max().item()) == 0.0
    assert float(opt.state[first_mod.s1_b]["exp_avg"].abs().max().item()) == 0.0
    print(
        f"  Static bulk params={stats['static_optical_bulk_params']:.0f} | "
        f"consolidated layers={cons['num_layers']} | write_cycles={cons['write_cycles']} | "
        f"||W_vol_after - W_vol_before||={delta_norm:.4f}"
    )
    assert cons["write_cycles"] == 1 and delta_norm > 0.0
    print("  [PASS] Sleep-Wake keeps 3D bulk 100% static during Wake & folds cleanly during Sleep!")


def test_full_end_to_end_pipeline():
    print("\n=== [TEST 5/5] Full End-to-End 9-Run CPU Smoke Test (R0-R8 + Resume + Plots) ===")
    t_start = time.time()
    work_dir = Path("./holoformer3d_smoke_out")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    preset = PRESETS["SMOKE_CPU"]
    train_bin, val_bin = generate_synthetic_corpus(str(work_dir / "data"), vocab_size=preset.vocab_size)
    train_ds = MemmapTokenDataset(train_bin, preset.seq_len)
    val_ds = MemmapTokenDataset(val_bin, preset.seq_len)

    suite = build_experiment_suite(preset)
    all_results = {}
    for run_id, desc, mcfg in suite:
        res = train_single_run(
            run_id=run_id,
            description=desc,
            model_cfg=mcfg,
            preset=preset,
            train_ds=train_ds,
            val_ds=val_ds,
            out_dir=str(work_dir / "runs"),
            progress_cb=lambda msg: print(" ", msg),
        )
        all_results[run_id] = res
        # Verify loss actually decreased from step 0!
        init_l = res["eval_history"][0]["val_loss"]
        final_l = res["final_val_loss"]
        assert math.isfinite(final_l), f"Non-finite loss in {run_id}"
        assert final_l < init_l, f"Loss did not decrease in {run_id}: {init_l:.3f} -> {final_l:.3f}"

    # Verify auto-skip / resume works cleanly on already completed run
    r0_again = train_single_run(
        run_id=suite[0][0],
        description=suite[0][1],
        model_cfg=suite[0][2],
        preset=preset,
        train_ds=train_ds,
        val_ds=val_ds,
        out_dir=str(work_dir / "runs"),
        progress_cb=lambda msg: print(" ", msg),
    )
    assert r0_again["final_val_loss"] == all_results[suite[0][0]]["final_val_loss"]

    # Run R8 Physical Boundary Stress Sweep on trained R3 checkpoint
    r3_cfg = suite[3][2]
    r3_ckpt = str(work_dir / "runs" / "R3_HoloFormer3D_ENOB6_BFP" / "ckpt_latest.pt")
    stress = run_physical_stress_sweep(
        base_model_cfg=r3_cfg,
        ckpt_path=r3_ckpt,
        val_ds=val_ds,
        preset=preset,
        out_dir=str(work_dir / "runs"),
        progress_cb=lambda msg: print(" ", msg),
    )

    # Generate all 5 publication figures + Markdown summary
    figs = generate_all_figures(all_results, stress, str(work_dir))
    md_summary = build_markdown_summary(all_results, stress)
    with open(work_dir / "summary.md", "w") as f:
        f.write(md_summary)
    with open(work_dir / "all_results.json", "w") as f:
        json.dump({"runs": all_results, "stress": stress}, f, indent=2)

    print("\n" + md_summary)
    print(f"\nGenerated {len(figs)} figures:")
    for fp in figs:
        assert os.path.exists(fp) and os.path.getsize(fp) > 10_000, f"Invalid figure: {fp}"
        print(f"  - {fp} ({os.path.getsize(fp)/1024:.1f} KB)")
    print(f"\n[PASS] Full 9-run CPU smoke test completed in {time.time() - t_start:.1f}s with ZERO errors!")


if __name__ == "__main__":
    test_strict_causality()
    test_reversible_gradient_equivalence()
    test_parseval_outlier_crushing()
    test_sleep_wake_consolidation()
    test_full_end_to_end_pipeline()
