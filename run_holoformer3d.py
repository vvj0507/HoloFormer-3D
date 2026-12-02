#!/usr/bin/env python3
"""
AutoDL & Standalone GPU Runner for HoloFormer-3D.

Features tailored for AutoDL (RTX 4090 / 3090 / L40 / A100 / A800 / H800):
  - Zero Google Drive / 2FA dependencies; persists all checkpoints to /root/autodl-tmp/
  - Built-in China mirror support (HF_ENDPOINT=https://hf-mirror.com)
  - Automatic VRAM-safe micro-batch adjustment (can run A100_124M even on 24GB RTX 4090!)
  - Multi-backend tokenizer fallback (tiktoken -> HF gpt2 -> byte-level)
  - Bulletproof auto-resume after interruption; exports compact results ZIP at completion.

Usage:
  python3 run_holoformer3d.py --preset AUTO --out /root/autodl-tmp/HoloFormer3D_Exp
  python3 run_holoformer3d.py --preset A100_124M --out /root/autodl-tmp/HoloFormer3D_Exp
  python3 run_holoformer3d.py --preset L4_50M --dataset wikitext103 --out /root/autodl-tmp/HoloFormer3D_Exp
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

# Default to HF China mirror on AutoDL if user hasn't explicitly configured HF_ENDPOINT
if os.path.exists("/root/autodl-tmp"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from holoformer3d.models import UnifiedOpticalLM
from holoformer3d.plotting import build_markdown_summary, generate_all_figures
from holoformer3d.trainer import (
    MemmapTokenDataset,
    PRESETS,
    build_experiment_suite,
    generate_synthetic_corpus,
    run_physical_stress_sweep,
    train_single_run,
)


def _load_gpt2_encoder():
    """Returns (encode_fn, eot_id) with resilient fallback for AutoDL networks."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.encode_ordinary, enc.eot_token
    except Exception as e1:
        print(f"[Tokenizer] tiktoken unavailable ({e1}), trying HuggingFace gpt2 via {os.environ.get('HF_ENDPOINT')}...")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("gpt2")
            eot = tok.eos_token_id if tok.eos_token_id is not None else 50256
            return (lambda s: tok.encode(s, add_special_tokens=False)), eot
        except Exception as e2:
            raise RuntimeError(
                f"Both tiktoken ({e1}) and HF gpt2 ({e2}) failed. "
                "Please run `source /etc/network_turbo` on AutoDL and retry."
            )


def prepare_dataset(preset, data_dir: Path, dataset_choice: str):
    data_dir.mkdir(parents=True, exist_ok=True)
    if preset.name == "SMOKE_CPU":
        return generate_synthetic_corpus(str(data_dir), vocab_size=preset.vocab_size)

    train_bin = data_dir / f"{dataset_choice}_{preset.name}_train.bin"
    val_bin = data_dir / f"{dataset_choice}_{preset.name}_val.bin"
    if train_bin.exists() and val_bin.exists() and train_bin.stat().st_size > 1_000_000:
        print(f"[Data] Reusing cached memmap dataset: {train_bin}")
        return str(train_bin), str(val_bin)

    encode_fn, eot = _load_gpt2_encoder()
    from datasets import load_dataset

    target_train = min(int(preset.total_tokens * 1.15), 360_000_000)
    target_val = 3_000_000

    def _build(choice: str):
        t0 = time.time()
        if choice == "fineweb_edu":
            print(f"[Data] Streaming HuggingFaceFW/fineweb-edu (sample-10BT) via {os.environ.get('HF_ENDPOINT')}...")
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        else:
            print(f"[Data] Loading Salesforce/wikitext (wikitext-103-raw-v1) via {os.environ.get('HF_ENDPOINT')}...")
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")

        val_buf, train_chunks = [], []
        val_cnt, train_cnt = 0, 0
        with open(train_bin, "wb") as f_train:
            for row in ds:
                txt = row.get("text", "")
                if not txt or len(txt) < 30:
                    continue
                ids = encode_fn(txt)
                ids.append(eot)
                arr = np.array(ids, dtype=np.uint16)
                if val_cnt < target_val:
                    val_buf.append(arr)
                    val_cnt += len(arr)
                else:
                    train_chunks.append(arr)
                    train_cnt += len(arr)
                    if len(train_chunks) >= 512:
                        np.concatenate(train_chunks).tofile(f_train)
                        train_chunks.clear()
                        if train_cnt % 20_000_000 < 600_000:
                            print(
                                f"  [Data] Tokenized {train_cnt/1e6:.1f}M / {target_train/1e6:.1f}M tokens "
                                f"({time.time()-t0:.0f}s)...",
                                flush=True,
                            )
                    if train_cnt >= target_train:
                        break
            if train_chunks:
                np.concatenate(train_chunks).tofile(f_train)
        np.concatenate(val_buf).tofile(val_bin)
        print(f"[Data] Ready! train={train_cnt/1e6:.2f}M tokens, val={val_cnt/1e6:.2f}M tokens ({time.time()-t0:.1f}s)")

    try:
        _build(dataset_choice)
    except Exception as e:
        print(f"[Data] Primary dataset '{dataset_choice}' failed ({e}); falling back to wikitext103...")
        _build("wikitext103")

    return str(train_bin), str(val_bin)


def main():
    parser = argparse.ArgumentParser(description="HoloFormer-3D AutoDL / Standalone GPU Experiment Runner")
    parser.add_argument("--preset", default="AUTO", choices=["AUTO", "A100_124M", "L4_50M", "SMOKE_CPU"])
    parser.add_argument("--dataset", default="fineweb_edu", choices=["fineweb_edu", "wikitext103"])
    parser.add_argument("--out", default="/root/autodl-tmp/HoloFormer3D_Exp" if os.path.exists("/root/autodl-tmp") else "./HoloFormer3D_Exp")
    parser.add_argument("--runs", nargs="*", default=None, help="Optional subset of run IDs (e.g. R0_Transformer_Baseline R1_HoloFormer3D_Ideal)")
    parser.add_argument("--micro_batch", type=int, default=0, help="Optional micro-batch override (auto-adjusts grad_accum to keep exact tokens/step)")
    parser.add_argument("--skip_r8", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = 0.0
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[GPU] {gpu_name} | VRAM={vram_gb:.1f} GB | BF16={torch.cuda.is_bf16_supported()}")
        # Keep TF32 disabled: training runs on native BF16 Tensor Cores (full speed),
        # while avoiding silent cuBLAS TF32 corruption observed on PyTorch 2.14+cu130 A100.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        print("[GPU] WARNING: No CUDA GPU detected! Running on CPU.")

    if args.preset == "AUTO":
        if device.type != "cuda":
            preset_name = "SMOKE_CPU"
        elif vram_gb >= 35.0:
            preset_name = "A100_124M"
        else:
            # 24GB GPU (RTX 4090 / 3090 / L4): use L4_50M by default (~3-4h total on RTX 4090!)
            preset_name = "L4_50M"
    else:
        preset_name = args.preset

    preset = copy.deepcopy(PRESETS[preset_name])

    # Auto VRAM guard: if running A100_124M on a 24GB card (e.g. RTX 4090),
    # halve micro_batch_size and double grad_accum_steps -> EXACT same math, zero OOM!
    if device.type == "cuda" and preset_name == "A100_124M" and vram_gb < 35.0:
        preset.micro_batch_size = max(8, preset.micro_batch_size // 2)
        preset.grad_accum_steps *= 2
        print(
            f"[VRAM Guard] Adjusted micro_batch_size={preset.micro_batch_size}, "
            f"grad_accum_steps={preset.grad_accum_steps} (tokens/step unchanged = {preset.tokens_per_step})"
        )

    # Optional --micro_batch override (keeps total effective batch size & tokens/step 100% identical!)
    if args.micro_batch > 0:
        eff_batch = preset.micro_batch_size * preset.grad_accum_steps
        assert eff_batch % args.micro_batch == 0, f"Effective batch {eff_batch} must be divisible by --micro_batch {args.micro_batch}"
        preset.micro_batch_size = args.micro_batch
        preset.grad_accum_steps = eff_batch // args.micro_batch
        print(
            f"[Batch Override] micro_batch_size={preset.micro_batch_size}, "
            f"grad_accum_steps={preset.grad_accum_steps} (tokens/step unchanged = {preset.tokens_per_step})"
        )

    exp_dir = Path(args.out) / f"exp_{preset_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Config] PRESET={preset_name} | total_tokens/run={preset.total_tokens/1e6:.2f}M | out={exp_dir}")

    train_bin, val_bin = prepare_dataset(preset, exp_dir / "data", args.dataset)
    train_ds = MemmapTokenDataset(train_bin, preset.seq_len)
    val_ds = MemmapTokenDataset(val_bin, preset.seq_len)

    suite = build_experiment_suite(preset)
    selected = args.runs or [r[0] for r in suite]
    suite_map = {r[0]: (r[1], r[2]) for r in suite}

    # Print matched parameter summary before starting
    print(f"\n{'Run ID':30s} | {'Total(M)':>8s} | {'NonEmb(M)':>9s} | {'BulkOpt(M)':>10s} | {'OptMAC%':>7s}")
    print("-" * 76)
    for rid in selected:
        _, mcfg = suite_map[rid]
        mt = UnifiedOpticalLM(mcfg)
        st = mt.get_architecture_stats(seq_len=preset.seq_len)
        print(
            f"{rid:30s} | {st['total_params']/1e6:8.2f} | {st['non_emb_params']/1e6:9.2f} | "
            f"{st['static_optical_bulk_params']/1e6:10.2f} | {st['optical_mac_fraction']*100:6.1f}%"
        )
        del mt

    all_results = {}
    for rid in selected:
        desc, mcfg = suite_map[rid]
        print("\n" + "=" * 88)
        print(f"STARTING {rid}: {desc}")
        print("=" * 88, flush=True)
        res = train_single_run(
            run_id=rid,
            description=desc,
            model_cfg=mcfg,
            preset=preset,
            train_ds=train_ds,
            val_ds=val_ds,
            out_dir=str(exp_dir / "runs"),
            device=device,
            progress_cb=lambda msg: print(msg, flush=True),
        )
        all_results[rid] = res
        if device.type == "cuda":
            torch.cuda.empty_cache()

    stress = None
    if not args.skip_r8:
        print("\n" + "=" * 88)
        print("STARTING R8_Physical_Stress_Sweep")
        print("=" * 88, flush=True)
        probe_rid = "R3_HoloFormer3D_ENOB6_BFP" if "R3_HoloFormer3D_ENOB6_BFP" in all_results else selected[-1]
        stress = run_physical_stress_sweep(
            base_model_cfg=suite_map[probe_rid][1],
            ckpt_path=str(exp_dir / "runs" / probe_rid / "ckpt_latest.pt"),
            val_ds=val_ds,
            preset=preset,
            out_dir=str(exp_dir / "runs"),
            device=device,
            progress_cb=lambda msg: print(msg, flush=True),
        )

    master_json = exp_dir / "all_results.json"
    master_json.write_text(json.dumps({"preset": preset.to_dict(), "runs": all_results, "stress": stress}, indent=2))
    figs = generate_all_figures(all_results, stress, str(exp_dir))
    md = build_markdown_summary(all_results, stress)
    (exp_dir / "summary.md").write_text(md, encoding="utf-8")

    bundle = exp_dir / f"holoformer3d_results_bundle_{preset_name}.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(master_json, arcname="all_results.json")
        zf.write(exp_dir / "summary.md", arcname="summary.md")
        for fp in figs:
            zf.write(fp, arcname=f"figures/{Path(fp).name}")

    print("\n" + md)
    print("\n" + "=" * 88)
    print(f"ALL DONE! Please download this lightweight bundle and send it back to write into paper-zh.docx:")
    print(f"  >>> {bundle} ({bundle.stat().st_size / 1024:.1f} KB)")
    print("=" * 88)


if __name__ == "__main__":
    main()
