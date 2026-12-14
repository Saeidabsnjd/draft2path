"""
glimpse: End-to-End Neural Rendering Training Engine
Trains the Baseline U-Net to synthesize photorealistic path-traced frames
from noisy 2-spp draft inputs and 32-bit G-buffers.
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.data.dataset import GlimpseDataset
from src.models.baseline_unet import BaselineGlimpseUNet
from src.losses.losses import GlimpseCompositeLoss


def train():
    parser = argparse.ArgumentParser(description="glimpse Real-Time Neural Rendering Trainer")
    parser.add_argument("--data_dir", type=str, default="data/test_ground_plane", help="Path to rendered dataset folder")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (AdamW)")
    parser.add_argument("--base_channels", type=int, default=16, help="U-Net base channel width (16 for <15ms)")
    parser.add_argument("--use_perceptual", action="store_true", help="Enable VGG perceptual loss for texture synthesis")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume training from")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save weights")
    parser.add_argument("--vis_dir", type=str, default="renders/training_vis", help="Directory to save visual comparison strips")
    args = parser.parse_args()

    print("=" * 65)
    print("glimpse: Neural Rendering Training Engine")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Hardware : {device}")
    if device.type == "cuda":
        print(f"GPU Model       : {torch.cuda.get_device_name(0)}")

    # Create directories
    save_dir = Path(args.save_dir)
    vis_dir = Path(args.vis_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset & DataLoader
    print(f"\nLoading dataset from: {args.data_dir}")
    train_dataset = GlimpseDataset(dataset_dir=args.data_dir, split="train")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Total training frames: {len(train_dataset)}")

    # 2. Model
    model = BaselineGlimpseUNet(
        in_channels=7,
        out_channels=3,
        base_channels=args.base_channels,
        residual_learning=True
    ).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Instantiated Baseline U-Net ({params/1e6:.2f}M parameters | base_channels={args.base_channels})")

    # 3. Loss & Optimizer
    criterion = GlimpseCompositeLoss(
        w_charbonnier=1.0,
        w_edge=0.5,
        w_perceptual=0.1,
        use_perceptual=args.use_perceptual
    ).to(device)
    if args.use_perceptual:
        print("[Loss Suite] VGG Perceptual Loss enabled (weight: 0.1)")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    
    start_epoch = 1
    total_epochs = args.epochs
    if args.resume and os.path.isfile(args.resume):
        print(f"Loading checkpoint from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception:
                print("Notice: Optimizer state not loaded, using clean optimizer state.")
        start_epoch = checkpoint.get("epoch", 0) + 1
        total_epochs = max(args.epochs, start_epoch + args.epochs - 1)
        print(f"Resuming training from epoch {start_epoch} up to {total_epochs}")

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)

    # 4. Training Loop
    print("\nStarting training loop...")
    print("-" * 65)

    model.train()
    for epoch in range(start_epoch, total_epochs + 1):
        running_loss = 0.0
        running_charb = 0.0
        running_edge = 0.0

        for batch_idx, batch in enumerate(train_loader):
            inputs = batch["input"].to(device)       # (B, 7, H, W)
            targets = batch["target"].to(device)     # (B, 3, H, W)

            optimizer.zero_grad()
            predictions = model(inputs)

            loss_dict = criterion(predictions, targets)
            total_loss = loss_dict["total"]

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_charb += loss_dict["charbonnier"].item()
            running_edge += loss_dict["edge"].item()

        scheduler.step()

        avg_loss = running_loss / len(train_loader)
        avg_charb = running_charb / len(train_loader)
        avg_edge = running_edge / len(train_loader)

        if epoch % 5 == 0 or epoch == start_epoch or epoch == total_epochs:
            print(f"Epoch [{epoch:03d}/{total_epochs:03d}] | Total Loss: {avg_loss:.4f} (Charb: {avg_charb:.4f}, Edge: {avg_edge:.4f}) | LR: {scheduler.get_last_lr()[0]:.2e}")

            # Save Visual Comparison: [Draft Noisy (3) | Prediction (3) | Ground Truth (3)]
            with torch.no_grad():
                model.eval()
                sample_in = inputs[0:1]
                sample_tgt = targets[0:1]
                sample_pred = model(sample_in)

                draft_rgb = sample_in[:, :3, :, :]
                comparison = torch.cat([draft_rgb, sample_pred, sample_tgt], dim=3)  # Horizontal strip
                vis_path = vis_dir / f"comparison_epoch_{epoch:03d}.png"
                save_image(comparison, str(vis_path))
                model.train()

    # 5. Save Final Checkpoint
    checkpoint_path = save_dir / "glimpse_baseline_latest.pt"
    torch.save({
        "epoch": total_epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "base_channels": args.base_channels,
        "loss": avg_loss
    }, str(checkpoint_path))

    print("-" * 65)
    print(f"[SUCCESS] Training complete!")
    print(f"Saved model weights to: {checkpoint_path}")
    print(f"Saved visual comparison strip to: {vis_path}")
    print("=" * 65)


if __name__ == "__main__":
    train()
