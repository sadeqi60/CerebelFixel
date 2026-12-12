#!/usr/bin/env python3
"""
CerebelFocus-Rust — Official ONNX FP16 Export Pipeline for WebGPU Browser Inference
Exports:
  1. CerebNet (FastSurfer Cerebellum Sub-Segmentation) -> cerebel_focus_app/models/cerebnet_fp16.onnx
  2. uniGradICON (with Cerebellar Masking wrapper)     -> cerebel_focus_app/models/unigradicon_fp16.onnx
  3. ACAPULCO (Cerebellum Lobule Parcellation U-Net)   -> cerebel_focus_app/models/acapulco_fp16.onnx

Usage:
  pip install torch onnx onnxconverter-common unigradicon FastSurferCNN
  python tools/export_models_onnx.py --model all --grid 48 --fp16
"""

import argparse
from pathlib import Path
import sys


def convert_fp16(onnx_path: Path):
    try:
        import onnx
        from onnxconverter_common import float16
        model = onnx.load(str(onnx_path))
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(onnx_path))
        print(f"  [OK] Converted {onnx_path.name} to FP16 ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    except ImportError:
        print("  [INFO] onnxconverter-common not installed; keeping FP32 ONNX.")


def export_unigradicon(out_dir: Path, grid: int, fp16: bool):
    import torch
    import torch.nn as nn
    import unigradicon

    print(f"[uniGradICON] Exporting cerebellar-masked uniGradICON ({grid}^3) to ONNX...")
    net = unigradicon.get_unigradicon().eval()

    class MaskedUniGradIcon(nn.Module):
        def __init__(self, base_net):
            super().__init__()
            self.net = base_net

        def forward(self, moving_and_fixed_and_mask):
            # Input: [1, 3, N, N, N] -> ch0=moving, ch1=fixed, ch2=cerebellar_mask
            mov = moving_and_fixed_and_mask[:, 0:1] * moving_and_fixed_and_mask[:, 2:3]
            fix = moving_and_fixed_and_mask[:, 1:2] * moving_and_fixed_and_mask[:, 2:3]
            self.net(mov, fix)
            return self.net.phi_AB_vectorfield

    wrapper = MaskedUniGradIcon(net).eval()
    dummy = torch.randn(1, 3, grid, grid, grid, dtype=torch.float32)
    out_path = out_dir / "unigradicon_fp16.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["masked_pair"],
        output_names=["phi_ab"],
        opset_version=17,
        do_constant_folding=True,
    )
    if fp16:
        convert_fp16(out_path)
    print(f"[uniGradICON] Saved -> {out_path}")


def export_cerebnet(out_dir: Path, grid: int, fp16: bool):
    import torch

    print(f"[CerebNet] Exporting FastSurfer CerebNet ({grid}^3) to ONNX...")
    try:
        from CerebNet.models.networks import build_model
        from CerebNet.config.cerebnet_cfg import get_cfg_defaults
    except ImportError as exc:
        raise RuntimeError(
            "Install FastSurfer/CerebNet first: git clone https://github.com/Deep-MI/FastSurfer.git"
        ) from exc

    cfg = get_cfg_defaults()
    model = build_model(cfg).eval()
    dummy = torch.randn(1, 1, grid, grid, dtype=torch.float32)
    out_path = out_dir / "cerebnet_fp16.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["cerebellum_slice"],
        output_names=["lobule_logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    if fp16:
        convert_fp16(out_path)
    print(f"[CerebNet] Saved -> {out_path}")


def export_acapulco(out_dir: Path, grid: int, fp16: bool):
    import torch

    print(f"[ACAPULCO] Exporting ACAPULCO 28-lobule cerebellum U-Net ({grid}^3) to ONNX...")
    try:
        from cerebellum_parcellation.networks import ParcellationUNet3D
    except ImportError as exc:
        raise RuntimeError(
            "Install ACAPULCO first: pip install git+https://gitlab.com/shuohan/acapulco.git"
        ) from exc

    model = ParcellationUNet3D(in_channels=1, out_channels=29).eval()
    dummy = torch.randn(1, 1, grid, grid, grid, dtype=torch.float32)
    out_path = out_dir / "acapulco_fp16.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["cerebellum_roi"],
        output_names=["lobule_probs"],
        opset_version=17,
        do_constant_folding=True,
    )
    if fp16:
        convert_fp16(out_path)
    print(f"[ACAPULCO] Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Export CerebNet, uniGradICON, and ACAPULCO to WebGPU FP16 ONNX")
    parser.add_argument("--model", choices=["all", "cerebnet", "unigradicon", "acapulco"], default="all")
    parser.add_argument("--grid", type=int, default=48)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "cerebel_focus_app" / "models")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    targets = ["cerebnet", "unigradicon", "acapulco"] if args.model == "all" else [args.model]
    for t in targets:
        try:
            if t == "cerebnet":
                export_cerebnet(args.out_dir, args.grid, args.fp16)
            elif t == "unigradicon":
                export_unigradicon(args.out_dir, args.grid, args.fp16)
            elif t == "acapulco":
                export_acapulco(args.out_dir, args.grid, args.fp16)
        except Exception as e:
            print(f"[{t}] Skipped ({e})", file=sys.stderr)


if __name__ == "__main__":
    main()
