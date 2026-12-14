"""
glimpse: Baseline Conditional U-Net for Real-Time Neural Rendering
A lightweight, high-throughput U-Net designed to synthesize photorealistic,
converged path-traced frames from noisy draft renders and G-buffers in <15 ms.

Input Tensor:  (B, 7, H, W) [Draft_RGB (3), Inverse_Disparity (1), Camera_Normals (3)]
Output Tensor: (B, 3, H, W) [Synthesized Ground Truth RGB (3)]
"""

import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Standard double convolution block:
    [Conv3x3 -> GroupNorm -> LeakyReLU -> Conv3x3 -> GroupNorm -> LeakyReLU]
    Uses GroupNorm (num_groups=8) for batch-size-independent stability.
    """
    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        # Ensure num_groups divides channels cleanly
        groups1 = min(num_groups, out_channels)
        while out_channels % groups1 != 0 and groups1 > 1:
            groups1 -= 1

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups1, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups1, out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """
    Downsampling stage:
    [Stride-2 Conv (Halve spatial dimension) -> ConvBlock]
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        return self.conv(x)


class UpBlock(nn.Module):
    """
    Upsampling stage with Skip Connection:
    [Bilinear Upsample (Double spatial dimension) -> 1x1 Conv -> Concat Skip -> ConvBlock]
    Bilinear upsampling eliminates checkerboard artifacts.
    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv_reduce = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Bilinear 2x upsampling
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.conv_reduce(x)

        # Handle potential padding mismatches if dimensions are odd
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

        # Concatenate skip connection along channel axis
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class BaselineGlimpseUNet(nn.Module):
    """
    Lightweight Conditional U-Net for glimpse Real-Time Neural Path Tracing.
    
    Architecture Overview:
    - Input: (B, 7, H, W)
    - 4 Downsampling stages (512 -> 256 -> 128 -> 64 -> 32)
    - Bottleneck stage (32x32 receptive field for global illumination & ambient light)
    - 4 Upsampling stages with full-resolution skip connections (restoring sharp normal & depth edges)
    - Residual Learning: Synthesizes delta radiance added back to Draft RGB:
        Prediction = clamp(Draft_RGB + Residual, 0.0, 1.0)
    """
    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 3,
        base_channels: int = 32,
        residual_learning: bool = True
    ):
        super().__init__()
        self.residual_learning = residual_learning
        c = base_channels

        # Initial Feature Projection (Level 0: 512x512)
        self.inc = ConvBlock(in_channels, c)

        # Encoder (Downsampling pyramid)
        self.down1 = DownBlock(c, c * 2)        # Level 1: 256x256 (channels: 64)
        self.down2 = DownBlock(c * 2, c * 4)    # Level 2: 128x128 (channels: 128)
        self.down3 = DownBlock(c * 4, c * 8)    # Level 3: 64x64   (channels: 256)
        self.down4 = DownBlock(c * 8, c * 8)    # Level 4: 32x32   (channels: 256)

        # Bottleneck (Global Context)
        self.bottleneck = ConvBlock(c * 8, c * 8)

        # Decoder (Upsampling pyramid with Skip Connections)
        self.up4 = UpBlock(c * 8, c * 8, c * 8)   # 32 -> 64
        self.up3 = UpBlock(c * 8, c * 4, c * 4)   # 64 -> 128
        self.up2 = UpBlock(c * 4, c * 2, c * 2)   # 128 -> 256
        self.up1 = UpBlock(c * 2, c, c)           # 256 -> 512

        # Final Reconstruction Head
        self.out_conv = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: (B, 7, H, W) conditioning tensor
               x[:, :3] = Draft RGB
               x[:, 3:4] = Inverse Disparity
               x[:, 4:] = Camera-space Normals
        Returns:
            (B, 3, H, W) predicted clean Ground Truth RGB in range [0.0, 1.0]
        """
        draft_rgb = x[:, :3, :, :]

        # Encoder forward pass with skip connection caching
        x0 = self.inc(x)         # (B, c, H, W)
        x1 = self.down1(x0)      # (B, c*2, H/2, W/2)
        x2 = self.down2(x1)      # (B, c*4, H/4, W/4)
        x3 = self.down3(x2)      # (B, c*8, H/8, W/8)
        x4 = self.down4(x3)      # (B, c*8, H/16, W/16)

        # Bottleneck
        b = self.bottleneck(x4)  # (B, c*8, H/16, W/16)

        # Decoder forward pass consuming skip connections
        d4 = self.up4(b, x3)     # (B, c*8, H/8, W/8)
        d3 = self.up3(d4, x2)    # (B, c*4, H/4, W/4)
        d2 = self.up2(d3, x1)    # (B, c*2, H/2, W/2)
        d1 = self.up1(d2, x0)    # (B, c, H, W)

        residual = self.out_conv(d1)

        if self.residual_learning:
            # Predict residual difference added to draft RGB
            out = torch.clamp(draft_rgb + residual, 0.0, 1.0)
        else:
            out = torch.sigmoid(residual)

        return out


def count_parameters(model: nn.Module) -> int:
    """Returns total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    height: int = 512,
    width: int = 512,
    warmup_runs: int = 20,
    test_runs: int = 100
) -> float:
    """
    Measures GPU inference latency with hardware CUDA synchronization.
    Returns: Mean latency per frame in milliseconds (ms).
    """
    model.eval()
    dummy_input = torch.randn(1, 7, height, width, device=device)

    # Warmup GPU (wake clocks, fill caches)
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Timed inference loop
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(test_runs):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    mean_ms = (total_time / test_runs) * 1000.0
    return mean_ms


if __name__ == "__main__":
    print("=" * 65)
    print("glimpse: Baseline Conditional U-Net Verification & Latency Test")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Compute Device: {device}")
    if device.type == "cuda":
        print(f"GPU Hardware: {torch.cuda.get_device_name(0)}")

    # Instantiate model
    model = BaselineGlimpseUNet(in_channels=7, out_channels=3, base_channels=32, residual_learning=True)
    model.to(device)

    total_params = count_parameters(model)
    print(f"Trainable Parameters: {total_params:,} ({total_params / 1e6:.2f}M)")

    # Verify forward pass shape
    dummy_in = torch.randn(2, 7, 512, 512, device=device)
    with torch.no_grad():
        dummy_out = model(dummy_in)

    print(f"Input Shape          : {list(dummy_in.shape)}")
    print(f"Output Shape         : {list(dummy_out.shape)}")
    print(f"Output Range         : [{dummy_out.min():.3f}, {dummy_out.max():.3f}]")
    assert dummy_out.shape == (2, 3, 512, 512), "Shape mismatch!"

    # Measure exact inference latency
    print("\nRunning CUDA Hardware Latency Benchmark (100 iterations @ 512x512)...")
    latency_ms = benchmark_latency(model, device, height=512, width=512)
    fps = 1000.0 / latency_ms

    print("-" * 65)
    print(f"Mean Inference Latency: {latency_ms:.2f} ms per frame")
    print(f"Rendering Throughput  : {fps:.1f} FPS")
    print(f"Target Latency Budget : <15.00 ms")
    
    if latency_ms < 15.0:
        print(f"RESULT: SUCCESS! Crushes the target MR budget by {(15.0 - latency_ms):.2f} ms margin!")
    else:
        print(f"RESULT: Exceeds 15ms target. Optimization required.")
    print("=" * 65)

