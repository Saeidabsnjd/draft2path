"""
glimpse: Quantitative Benchmark & Evaluation Suite
Evaluates trained neural rendering models against ground-truth path-traced references:
- Radiometric fidelity: PSNR (Peak Signal-to-Noise Ratio in dB)
- Structural fidelity:  SSIM (Structural Similarity Index)
- Error metrics:        MAE / L1 pixel difference
- Hardware latency:     Mean, p50, p95 frame time (ms) and throughput (FPS)
"""

import sys
import os
import math
import time
import json
import argparse
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.data.dataset import GlimpseDataset
from src.models.baseline_unet import BaselineGlimpseUNet
from src.models.relighting_unet import RelightingGlimpseUNet


def create_gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    """Creates a 2D Gaussian convolutional kernel for SSIM."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> float:
    """
    Computes Structural Similarity Index (SSIM) between two image tensors bounded in [0, 1].
    Shape: (1, 3, H, W)
    """
    channels = img1.size(1)
    window_size = window.size(2)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean().item()


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Computes Peak Signal-to-Noise Ratio (PSNR in dB) for images bounded in [0, 1]."""
    mse = F.mse_loss(img1, img2).item()
    if mse <= 1e-10:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def evaluate():
    parser = argparse.ArgumentParser(description="glimpse Quantitative Benchmark Suite")
    parser.add_argument("--data_dir", type=str, default="data/orbit48_gt512", help="Dataset directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/glimpse_baseline_latest.pt", help="Path to checkpoint .pt")
    parser.add_argument("--split", type=str, default="all", choices=["train", "val", "all"], help="Dataset split to evaluate")
    parser.add_argument("--base_channels", type=int, default=16, help="Model base channels")
    parser.add_argument("--output_dir", type=str, default="renders/evaluation", help="Directory to save evaluation strips")
    parser.add_argument("--max_saved_strips", type=int, default=10, help="Max number of comparison strips to save")
    args = parser.parse_args()

    print("=" * 70)
    print("glimpse: Quantitative Benchmark & Evaluation Suite")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Hardware : {device}")
    if device.type == "cuda":
        print(f"GPU Model       : {torch.cuda.get_device_name(0)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Dataset
    print(f"\nLoading dataset [{args.split}] from: {args.data_dir}")
    eval_dataset = GlimpseDataset(dataset_dir=args.data_dir, split=args.split, val_ratio=0.15)
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False)
    print(f"Total evaluation frames: {len(eval_dataset)}")

    # 2. Load Model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    base_channels = checkpoint.get("base_channels", args.base_channels)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    is_relighting = any("film_" in k for k in state_dict.keys())
    if is_relighting:
        model = RelightingGlimpseUNet(
            in_channels=7,
            out_channels=3,
            base_channels=base_channels,
            cond_dim=3,
            residual_learning=True
        ).to(device)
        print("Architecture: RelightingGlimpseUNet (FiLM Conditioning)")
    else:
        model = BaselineGlimpseUNet(
            in_channels=7,
            out_channels=3,
            base_channels=base_channels,
            residual_learning=True
        ).to(device)
        print("Architecture: BaselineGlimpseUNet")

    model.load_state_dict(state_dict)
    model.eval()

    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params/1e6:.2f}M | Base channels: {base_channels}")

    # 3. Setup Metrics & GPU Timing
    window = create_gaussian_window(11, 1.5, 3).to(device)

    draft_psnrs, pred_psnrs = [], []
    draft_ssims, pred_ssims = [], []
    draft_maes,  pred_maes  = [], []
    latencies = []

    # Warmup GPU
    dummy_input = torch.zeros(1, 7, 512, 512, device=device)
    dummy_light = torch.zeros(1, 3, device=device) if is_relighting else None
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input, dummy_light) if is_relighting else model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    print("\nRunning quantitative evaluation across frames...")
    print("-" * 70)

    with torch.no_grad():
        for idx, batch in enumerate(eval_loader):
            inputs = batch["input"].to(device)      # (1, 7, H, W)
            targets = batch["target"].to(device)    # (1, 3, H, W)
            draft_rgb = inputs[:, :3, :, :]         # (1, 3, H, W)
            light_cond = batch["light_dir_cam"].to(device) if is_relighting else None

            # Precise timing
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                pred_rgb = model(inputs, light_cond) if is_relighting else model(inputs)
                end_event.record()
                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
            else:
                t0 = time.perf_counter()
                pred_rgb = model(inputs, light_cond) if is_relighting else model(inputs)
                latency_ms = (time.perf_counter() - t0) * 1000.0

            latencies.append(latency_ms)

            # Metrics: Draft vs Target
            d_psnr = compute_psnr(draft_rgb, targets)
            d_ssim = compute_ssim(draft_rgb, targets, window)
            d_mae  = F.l1_loss(draft_rgb, targets).item()

            # Metrics: Prediction vs Target
            p_psnr = compute_psnr(pred_rgb, targets)
            p_ssim = compute_ssim(pred_rgb, targets, window)
            p_mae  = F.l1_loss(pred_rgb, targets).item()

            draft_psnrs.append(d_psnr)
            pred_psnrs.append(p_psnr)
            draft_ssims.append(d_ssim)
            pred_ssims.append(p_ssim)
            draft_maes.append(d_mae)
            pred_maes.append(p_mae)

            # Save comparison strip for subset of frames
            if idx < args.max_saved_strips:
                comparison = torch.cat([draft_rgb, pred_rgb, targets], dim=3)
                save_path = output_dir / f"eval_frame_{idx:03d}.png"
                save_image(comparison, str(save_path))

    # 4. Aggregate Metrics
    avg_d_psnr = float(np.mean(draft_psnrs))
    avg_p_psnr = float(np.mean(pred_psnrs))
    delta_psnr = avg_p_psnr - avg_d_psnr

    avg_d_ssim = float(np.mean(draft_ssims))
    avg_p_ssim = float(np.mean(pred_ssims))
    delta_ssim = avg_p_ssim - avg_d_ssim

    avg_d_mae  = float(np.mean(draft_maes))
    avg_p_mae  = float(np.mean(pred_maes))
    delta_mae  = avg_p_mae - avg_d_mae

    mean_latency = float(np.mean(latencies))
    p50_latency  = float(np.percentile(latencies, 50))
    p95_latency  = float(np.percentile(latencies, 95))
    fps          = 1000.0 / mean_latency if mean_latency > 0 else 0.0

    # 5. Formatted Academic Results Table
    print("\n" + "=" * 70)
    print("                    EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Metric':<20} | {'Draft Input (2 spp)':<20} | {'glimpse Prediction':<20} | {'Improvement':<12}")
    print("-" * 70)
    print(f"{'PSNR (dB)':<20} | {avg_d_psnr:>18.2f} dB | {avg_p_psnr:>18.2f} dB | {delta_psnr:>+10.2f} dB")
    print(f"{'SSIM (0 to 1)':<20} | {avg_d_ssim:>20.4f} | {avg_p_ssim:>20.4f} | {delta_ssim:>+12.4f}")
    print(f"{'MAE (L1 Error)':<20} | {avg_d_mae:>20.4f} | {avg_p_mae:>20.4f} | {delta_mae:>+12.4f}")
    print("-" * 70)
    print(f"Inference Latency   : {mean_latency:.2f} ms (p50: {p50_latency:.2f} ms, p95: {p95_latency:.2f} ms)")
    print(f"Throughput          : {fps:.1f} FPS (Target: >60 FPS | Sub-15 ms)")
    print(f"Status              : {'PASSED (Real-Time Compliant)' if mean_latency < 15.0 else 'EXCEEDED BUDGET'}")
    print("=" * 70)

    # 6. Save JSON Summary
    summary = {
        "dataset": args.data_dir,
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "frames_evaluated": len(eval_dataset),
        "metrics": {
            "draft_psnr_db": avg_d_psnr,
            "pred_psnr_db": avg_p_psnr,
            "delta_psnr_db": delta_psnr,
            "draft_ssim": avg_d_ssim,
            "pred_ssim": avg_p_ssim,
            "delta_ssim": delta_ssim,
            "draft_mae": avg_d_mae,
            "pred_mae": avg_p_mae,
            "delta_mae": delta_mae,
        },
        "latency_benchmark": {
            "mean_ms": mean_latency,
            "p50_ms": p50_latency,
            "p95_ms": p95_latency,
            "fps": fps,
            "meets_budget_sub_15ms": mean_latency < 15.0
        }
    }

    summary_file = output_dir / "metrics_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSaved evaluation summary to: {summary_file}")
    print(f"Saved visual evaluation strips to: {output_dir}")


if __name__ == "__main__":
    evaluate()
