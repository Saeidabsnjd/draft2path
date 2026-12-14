"""
glimpse: Interactive AR / Neural Rendering Runtime & Stress-Test Harness
Executes real-time GPU neural rendering with interactive mouse orbit controls.
Designed to stress-test real-world failure modes:
- Temporal boiling / flickering under fast camera motion
- Shadow penumbra detachment
- High-frequency edge noise under grazing angles
"""

import sys
import os
import time
import math
import argparse
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
from PIL import Image

from src.data.dataset import GlimpseDataset
from src.models.baseline_unet import BaselineGlimpseUNet


class InteractiveGlimpseHarness:
    def __init__(
        self,
        dataset_dir: str,
        checkpoint_path: str,
        base_channels: int = 16,
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[glimpse Harness] Using device: {self.device} ({torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'CPU'})")

        # 1. Load Dataset
        print(f"[glimpse Harness] Loading dataset from: {dataset_dir}")
        self.dataset = GlimpseDataset(dataset_dir=dataset_dir, split="all")
        print(f"[glimpse Harness] Loaded {len(self.dataset)} viewpoints.")

        # Index viewpoints by (azimuth, elevation)
        self.viewpoints = []
        for i in range(len(self.dataset)):
            frame_data = self.dataset[i]
            az = frame_data.get("azimuth_deg", 0.0)
            el = frame_data.get("elevation_deg", 0.0)
            self.viewpoints.append({
                "index": i,
                "azimuth": az,
                "elevation": el,
                "data": frame_data
            })

        # 2. Load Model Checkpoint
        print(f"[glimpse Harness] Loading model from: {checkpoint_path}")
        self.model = BaselineGlimpseUNet(
            in_channels=7,
            out_channels=3,
            base_channels=base_channels,
            residual_learning=True
        ).to(self.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        print("[glimpse Harness] Model weights successfully initialized in eval mode.")

        # Warmup GPU
        dummy = torch.zeros((1, 7, 512, 512), device=self.device)
        for _ in range(5):
            _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # State
        self.current_azimuth = 0.0
        self.current_elevation = 25.0
        self.view_mode = 1  # 1: Prediction, 2: Draft, 3: Side-by-Side, 4: Diff Heatmap
        self.cached_index = -1
        self.cached_display = None
        self.last_latency = 0.0
        self.fps = 0.0

    def find_nearest_viewpoint(self, target_az: float, target_el: float) -> int:
        """Finds the dataset viewpoint closest to target azimuth & elevation."""
        best_idx = 0
        min_dist = float("inf")

        for vp in self.viewpoints:
            # Handle 360 wrap-around for azimuth
            d_az = abs(vp["azimuth"] - (target_az % 360.0))
            d_az = min(d_az, 360.0 - d_az)
            d_el = abs(vp["elevation"] - target_el)

            dist = d_az ** 2 + (d_el * 1.5) ** 2
            if dist < min_dist:
                min_dist = dist
                best_idx = vp["index"]

        return best_idx

    @torch.no_grad()
    def render_frame(self, vp_index: int) -> np.ndarray:
        """Runs neural inference and formats the display image."""
        frame_data = self.viewpoints[vp_index]["data"]
        input_tensor = frame_data["input"].unsqueeze(0).to(self.device)  # (1, 7, H, W)
        target_tensor = frame_data["target"].unsqueeze(0).to(self.device) # (1, 3, H, W)

        # Timed Inference
        if self.device.type == "cuda":
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            pred_tensor = self.model(input_tensor)
            ender.record()
            torch.cuda.synchronize()
            self.last_latency = starter.elapsed_time(ender)
        else:
            t0 = time.perf_counter()
            pred_tensor = self.model(input_tensor)
            self.last_latency = (time.perf_counter() - t0) * 1000.0

        self.fps = 1000.0 / self.last_latency if self.last_latency > 0 else 0.0

        # Convert tensors to uint8 RGB numpy arrays
        draft_np = (input_tensor[0, :3].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pred_np = (pred_tensor[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        gt_np = (target_tensor[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        # Mode Selection
        if self.view_mode == 1:
            display = pred_np
        elif self.view_mode == 2:
            display = draft_np
        elif self.view_mode == 3:
            # Horizontal Side-by-Side: [Draft | Prediction | GT]
            display = np.concatenate([draft_np, pred_np, gt_np], axis=1)
        elif self.view_mode == 4:
            # Amplified Error Heatmap (|Pred - GT| * 5)
            diff = np.abs(pred_np.astype(np.float32) - gt_np.astype(np.float32)) * 5.0
            display = diff.clip(0, 255).astype(np.uint8)
        else:
            display = pred_np

        return display

    def run_opencv(self):
        """Interactive loop using OpenCV."""
        import cv2

        window_name = "draft2path-mr: Real-Time Neural Rendering AR Prototype"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1024, 768)

        dragging = False
        last_x, last_y = 0, 0

        def on_mouse(event, x, y, flags, param):
            nonlocal dragging, last_x, last_y
            if event == cv2.EVENT_LBUTTONDOWN:
                dragging = True
                last_x, last_y = x, y
            elif event == cv2.EVENT_MOUSEMOVE and dragging:
                dx = x - last_x
                dy = y - last_y
                self.current_azimuth = (self.current_azimuth - dx * 0.5) % 360.0
                self.current_elevation = np.clip(self.current_elevation + dy * 0.3, 5.0, 80.0)
                last_x, last_y = x, y
            elif event == cv2.EVENT_LBUTTONUP:
                dragging = False

        cv2.setMouseCallback(window_name, on_mouse)

        mode_names = {
            1: "Neural Prediction (Full)",
            2: "Draft Input (2 spp Noisy)",
            3: "Side-by-Side [Draft | Pred | GT]",
            4: "Amplified Error Heatmap (|P-GT| x 5)"
        }

        print("\n" + "=" * 65)
        print("glimpse Interactive AR Runtime Active!")
        print("Controls:")
        print("  - Left Mouse Drag : Orbit Camera (Azimuth / Elevation)")
        print("  - Keys 1, 2, 3, 4 : Switch View Mode")
        print("  - Spacebar        : Auto-Orbit Spin (Stress-test temporal stability)")
        print("  - ESC / 'q'       : Exit")
        print("=" * 65 + "\n")

        auto_spin = False

        while True:
            if auto_spin:
                self.current_azimuth = (self.current_azimuth + 1.2) % 360.0

            nearest_idx = self.find_nearest_viewpoint(self.current_azimuth, self.current_elevation)
            display = self.render_frame(nearest_idx)

            # Convert RGB to BGR for OpenCV display
            display_bgr = cv2.cvtColor(display, cv2.COLOR_RGB2BGR)

            # Draw HUD Overlay
            h, w, _ = display_bgr.shape
            vp_info = self.viewpoints[nearest_idx]
            hud_text1 = f"GPU: {self.last_latency:.2f} ms | FPS: {self.fps:.1f} | Mode: [{self.view_mode}] {mode_names[self.view_mode]}"
            hud_text2 = f"Orbit: Az={self.current_azimuth:.1f} (view {vp_info['azimuth']:.0f}) | El={self.current_elevation:.1f} (view {vp_info['elevation']:.0f})"
            hud_text3 = "Drag Mouse to Orbit | [1-4] Modes | [Space] Auto-Spin | [ESC] Exit"

            # Background rectangle for HUD readability
            cv2.rectangle(display_bgr, (10, 10), (w - 10, 85), (20, 20, 20), -1)
            cv2.putText(display_bgr, hud_text1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128), 1, cv2.LINE_AA)
            cv2.putText(display_bgr, hud_text2, (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(display_bgr, hud_text3, (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow(window_name, display_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                self.view_mode = int(chr(key))
            elif key == ord(' '):
                auto_spin = not auto_spin

        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="glimpse Interactive AR Neural Rendering Harness")
    parser.add_argument("--data_dir", type=str, default="data/orbit96_ground", help="Dataset directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/glimpse_baseline_latest.pt", help="Path to checkpoint .pt")
    parser.add_argument("--base_channels", type=int, default=16, help="Model base channels")
    args = parser.parse_args()

    harness = InteractiveGlimpseHarness(
        dataset_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        base_channels=args.base_channels
    )

    try:
        harness.run_opencv()
    except ImportError:
        print("[Notice] opencv-python not installed. Please install via: pip install opencv-python")


if __name__ == "__main__":
    main()

