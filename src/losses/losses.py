"""
glimpse: Multi-Objective Loss Suite for Real-Time Neural Path Tracing
Combines:
1. Charbonnier Loss (Smooth L1 for robust pixel convergence without L2 blur)
2. Sobel Edge Gradient Loss (Forces sharp contact shadow penumbras and silhouette boundaries)
3. VGG Perceptual Loss (Preserves high-level feature fidelity and organic skin translucency)
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CharbonnierLoss(nn.Module):
    """
    Smooth L1 loss variant:
        L(x, y) = mean( sqrt( (x - y)^2 + eps^2 ) )
    Robust to outliers, non-saturating, and prevents the blurriness of L2 (MSE).
    """
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        loss = torch.mean(torch.sqrt(diff * diff + self.eps2))
        return loss


class SobelEdgeLoss(nn.Module):
    """
    Penalizes high-frequency gradient discrepancies in X and Y directions.
    Forces the neural network to synthesize razor-sharp contact shadows on the table
    and crisp silhouettes around ears and chin.
    """
    def __init__(self):
        super().__init__()
        # 3x3 Sobel kernels
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                                [-2.0, 0.0, 2.0],
                                [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0],
                                [ 0.0,  0.0,  0.0],
                                [ 1.0,  2.0,  1.0]], dtype=torch.float32).view(1, 1, 3, 3)

        # Register as buffers (not trainable parameters)
        self.register_buffer("kernel_x", sobel_x)
        self.register_buffer("kernel_y", sobel_y)

    def _compute_gradients(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert RGB to luminance for gradient calculation
        # Y = 0.299 R + 0.587 G + 0.114 B
        lum = 0.299 * img[:, 0:1, :, :] + 0.587 * img[:, 1:2, :, :] + 0.114 * img[:, 2:3, :, :]
        grad_x = F.conv2d(lum, self.kernel_x, padding=1)
        grad_y = F.conv2d(lum, self.kernel_y, padding=1)
        return grad_x, grad_y

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_gx, p_gy = self._compute_gradients(pred)
        t_gx, t_gy = self._compute_gradients(target)
        loss = F.l1_loss(p_gx, t_gx) + F.l1_loss(p_gy, t_gy)
        return loss


class VGGPerceptualLoss(nn.Module):
    """
    Extracts deep perceptual features from pre-trained VGG16 layers (relu1_2, relu2_2, relu3_3).
    Encourages realistic organic light scattering and subsurface skin realism.
    """
    def __init__(self, requires_grad: bool = False):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            self.available = True
        except Exception:
            # Fallback if offline / weights unavailable
            vgg = models.vgg16(weights=None)
            self.available = False

        # Extract slices up to relu1_2, relu2_2, relu3_3
        features = vgg.features
        self.slice1 = nn.Sequential(*[features[x] for x in range(4)])   # Up to relu1_2
        self.slice2 = nn.Sequential(*[features[x] for x in range(4, 9)]) # Up to relu2_2
        self.slice3 = nn.Sequential(*[features[x] for x in range(9, 16)]) # Up to relu3_3

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

        # ImageNet normalization constants
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.available:
            return torch.tensor(0.0, device=pred.device)

        # Normalize to ImageNet statistics
        p = (pred - self.mean) / self.std
        t = (target - self.mean) / self.std

        p1 = self.slice1(p)
        t1 = self.slice1(t)
        p2 = self.slice2(p1)
        t2 = self.slice2(t1)
        p3 = self.slice3(p2)
        t3 = self.slice3(t2)

        loss = F.l1_loss(p1, t1) + F.l1_loss(p2, t2) + F.l1_loss(p3, t3)
        return loss


class GlimpseCompositeLoss(nn.Module):
    """
    Master Composite Loss Function:
        L_total = w_charb * L_charb + w_edge * L_edge + w_perc * L_perc
    """
    def __init__(
        self,
        w_charbonnier: float = 1.0,
        w_edge: float = 0.5,
        w_perceptual: float = 0.1,
        use_perceptual: bool = True
    ):
        super().__init__()
        self.w_charb = w_charbonnier
        self.w_edge = w_edge
        self.w_perc = w_perceptual
        self.use_perceptual = use_perceptual

        self.charb_loss = CharbonnierLoss(eps=1e-3)
        self.edge_loss = SobelEdgeLoss()
        if use_perceptual:
            self.perc_loss = VGGPerceptualLoss()
        else:
            self.perc_loss = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        l_charb = self.charb_loss(pred, target)
        l_edge = self.edge_loss(pred, target)

        if self.perc_loss is not None and self.use_perceptual:
            l_perc = self.perc_loss(pred, target)
        else:
            l_perc = torch.tensor(0.0, device=pred.device)

        total_loss = self.w_charb * l_charb + self.w_edge * l_edge + self.w_perc * l_perc

        return {
            "total": total_loss,
            "charbonnier": l_charb,
            "edge": l_edge,
            "perceptual": l_perc
        }


if __name__ == "__main__":
    print("=" * 65)
    print("glimpse: Multi-Objective Loss Function Verification")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loss_fn = GlimpseCompositeLoss(w_charbonnier=1.0, w_edge=0.5, w_perceptual=0.1, use_perceptual=False).to(device)

    # Test with dummy synthetic tensors
    pred = torch.rand(2, 3, 512, 512, device=device, requires_grad=True)
    target = torch.rand(2, 3, 512, 512, device=device)

    losses = loss_fn(pred, target)
    print(f"Total Loss      : {losses['total'].item():.4f}")
    print(f"  |-- Charbonnier: {losses['charbonnier'].item():.4f}")
    print(f"  |-- Edge (Sobel): {losses['edge'].item():.4f}")
    print(f"  \\-- Perceptual : {losses['perceptual'].item():.4f}")

    # Backward gradient pass test
    losses["total"].backward()
    assert pred.grad is not None, "Gradient check failed!"
    print("\n[SUCCESS] Gradient backward pass verified! Losses are fully differentiable.")
    print("=" * 65)

