"""
glimpse: Real-Time Mixed Reality (AR) Runtime Engine
Features:
- Live video passthrough (webcam or synthetic physical desk workspace)
- Virtual 3D object insertion on physical planar surface
- Interactive Dynamic Lighting: rotate/move the light in real time with mouse/arrow keys
- Real-time Differential Shadow Matting:
    I_composite = I_camera * (1 - M_shadow) + I_virtual * alpha
- Live GPU neural harmonization at 60+ FPS via PyTorch U-Net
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
import cv2

from src.data.dataset import GlimpseDataset
from src.models.baseline_unet import BaselineGlimpseUNet
from src.models.relighting_unet import RelightingGlimpseUNet
from src.render.live_rasterizer import LiveRasterizer


class GlimpseARRuntime:
    def __init__(
        self,
        dataset_root: str = "data/dynamic_relighting",
        models_dir: str = "assets/models",
        checkpoint_path: str = "checkpoints/glimpse_relighting_latest.pt",
        base_channels: int = 16,
        camera_id: int = 0,
        live_rendering: bool = True,
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print("=" * 70)
        print("glimpse: Real-Time Mixed Reality AR Runtime Engine")
        print(f"Target Hardware : {self.device} ({torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'CPU'})")
        print("=" * 70)

        # 1. Setup Live GPU Rendering or Dataset Playback
        self.live_mode = live_rendering and Path(models_dir).is_dir()
        self.models_dir = Path(models_dir).resolve()
        self.camera_radius = 1.70

        if self.live_mode:
            self.rasterizer = LiveRasterizer(512)
            self.model_files = sorted(list(self.models_dir.glob("*.glb")))
            if not self.model_files:
                print(f"[WARNING] No .glb models found in {models_dir}. Falling back to playback mode.")
                self.live_mode = False
            else:
                self.object_names = [p.stem for p in self.model_files]
                self.current_obj_idx = 0
                print(f"[AR Engine] Mode: LIVE CONTINUOUS GPU RENDERING (Zero frame snapping)")
                print(f"[AR Engine] Discovered {len(self.object_names)} 3D models: {self.object_names}")

        if not self.live_mode:
            self.dataset_root = Path(dataset_root).resolve()
            self.available_objects = {}
            for sub in sorted(self.dataset_root.iterdir()):
                if sub.is_dir() and (sub / "transforms.json").exists() and not sub.name.endswith("_test"):
                    self.available_objects[sub.name] = str(sub)

            if not self.available_objects:
                if (self.dataset_root / "transforms.json").exists():
                    self.available_objects[self.dataset_root.name] = str(self.dataset_root)
                else:
                    raise FileNotFoundError(f"No valid assets found in {dataset_root}")

            self.object_names = list(self.available_objects.keys())
            self.current_obj_idx = 0
            print(f"[AR Engine] Mode: DATASET PLAYBACK")
            print(f"[AR Engine] Discovered {len(self.object_names)} virtual assets: {self.object_names}")

        # 2. Load Active Model / Asset
        self.load_active_object(self.object_names[self.current_obj_idx])

        # 3. Load Trained Neural Network (Baseline or Relighting FiLM U-Net)
        print(f"\n[AR Engine] Loading neural checkpoint: {checkpoint_path}")
        is_relighting = False
        state_dict = None
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            if any("film_" in k for k in state_dict.keys()):
                is_relighting = True
            base_channels = checkpoint.get("base_channels", base_channels)

        if is_relighting:
            self.model = RelightingGlimpseUNet(
                in_channels=7,
                out_channels=3,
                base_channels=base_channels,
                cond_dim=3,
                residual_learning=True
            ).to(self.device)
            print("[AR Engine] Initialized FiLM Relighting U-Net architecture.")
        else:
            self.model = BaselineGlimpseUNet(
                in_channels=7,
                out_channels=3,
                base_channels=base_channels,
                residual_learning=True
            ).to(self.device)
            print("[AR Engine] Initialized Baseline U-Net architecture.")

        if state_dict is not None:
            self.model.load_state_dict(state_dict)
            print("[AR Engine] Checkpoint weights loaded successfully.")
        else:
            print(f"[WARNING] Checkpoint {checkpoint_path} not found. Running with initial weights for pipeline demonstration.")

        self.model.eval()

        # Warmup GPU
        dummy = torch.zeros((1, 7, 512, 512), device=self.device)
        for _ in range(5):
            _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # 4. Initialize Camera Stream (Webcam or Desktop Studio)
        self.camera_id = camera_id
        self.cap = cv2.VideoCapture(self.camera_id)
        self.has_webcam = self.cap.isOpened()

        if self.has_webcam:
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                self.has_webcam = False
                self.cap.release()

        if self.has_webcam:
            print(f"[AR Engine] Connected to physical webcam (Device #{self.camera_id}). Live passthrough ACTIVE.")
        else:
            print("[AR Engine] No physical webcam detected. Initializing synthetic photorealistic physical tabletop workspace.")
            self.desk_bg = self.generate_synthetic_tabletop(512, 512)

        # 5. Dynamic Lighting & Interactive State
        self.current_azimuth = 0.0
        self.current_elevation = 30.0
        
        # Dynamic Light Position (Spherical angles)
        self.light_azimuth = 45.0      # Light angle around object (0 - 360 deg)
        self.light_elevation = 55.0    # Light height angle (15 - 85 deg)
        self.light_intensity = 1.0     # Light power multiplier
        
        self.view_mode = 1             # 1: Full AR Composite, 2: Shadow Matte Only, 3: Neural Object, 4: Split View
        self.auto_spin_camera = False
        self.auto_orbit_light = False
        self.last_latency = 0.0
        self.fps = 0.0

    def load_active_object(self, obj_name: str):
        """Loads viewpoints and geometry for the selected virtual asset."""
        if obj_name in self.object_names:
            self.current_obj_idx = self.object_names.index(obj_name)

        if self.live_mode:
            mesh_path = self.model_files[self.current_obj_idx]
            print(f"[AR Engine] Live Mode: Compiling 3D mesh '{mesh_path.name}' onto GPU...")
            self.rasterizer.load_asset(str(mesh_path))
            print(f"[AR Engine] Asset '{mesh_path.name}' compiled and ready for live 60+ FPS rendering.")
        else:
            obj_dir = self.available_objects[obj_name]
            print(f"[AR Engine] Playback Mode: Loading asset '{obj_name}' from: {obj_dir}")
            self.dataset = GlimpseDataset(dataset_dir=obj_dir, split="all")
            self.viewpoints = []
            for i in range(len(self.dataset)):
                frame_data = self.dataset[i]
                cam_az = frame_data.get("azimuth_deg", 0.0)
                cam_el = frame_data.get("elevation_deg", 0.0)
                light_az = frame_data.get("light_azimuth_deg", 0.0)
                light_el = frame_data.get("light_elevation_deg", 45.0)
                self.viewpoints.append({
                    "index": i,
                    "cam_az": cam_az,
                    "cam_el": cam_el,
                    "light_az": light_az,
                    "light_el": light_el,
                    "data": frame_data
                })
            print(f"[AR Engine] Asset '{obj_name}' ready with {len(self.viewpoints)} viewpoints.")

    def generate_synthetic_tabletop(self, h: int, w: int) -> np.ndarray:
        """Generates a textured physical wood/slate tabletop for passthrough when no webcam is connected."""
        xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        # Warm oak/walnut desk grain with natural vignette
        grain = np.sin(xx * 60.0 + np.sin(yy * 15.0) * 2.0) * 0.08
        vignette = 1.0 - 0.35 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[..., 0] = np.clip((0.55 + grain) * vignette, 0, 1)  # B
        base[..., 1] = np.clip((0.62 + grain) * vignette, 0, 1)  # G
        base[..., 2] = np.clip((0.72 + grain) * vignette, 0, 1)  # R
        return (base * 255.0).astype(np.uint8)

    def find_nearest_viewpoint(
        self,
        target_cam_az: float,
        target_cam_el: float,
        target_light_az: float = 0.0,
        target_light_el: float = 45.0
    ) -> int:
        """Finds closest viewpoint matching both camera orientation and light orientation."""
        best_idx = 0
        min_dist = float("inf")
        for vp in self.viewpoints:
            d_cam_az = abs(vp["cam_az"] - (target_cam_az % 360.0))
            d_cam_az = min(d_cam_az, 360.0 - d_cam_az)
            d_cam_el = abs(vp["cam_el"] - target_cam_el)

            d_light_az = abs(vp["light_az"] - (target_light_az % 360.0))
            d_light_az = min(d_light_az, 360.0 - d_light_az)
            d_light_el = abs(vp["light_el"] - target_light_el)

            # Match camera pose primarily, break ties and select draft via light direction
            dist = (d_cam_az ** 2 + (d_cam_el * 1.5) ** 2) * 1.0 + (d_light_az ** 2 + (d_light_el * 1.5) ** 2) * 0.35
            if dist < min_dist:
                min_dist = dist
                best_idx = vp["index"]
        return best_idx

    def compute_dynamic_shadow_matte(
        self,
        object_mask: np.ndarray,
        light_azimuth_deg: float,
        light_elevation_deg: float,
        intensity: float = 1.0
    ) -> np.ndarray:
        """
        Calculates dynamic directional contact shadow and ambient occlusion on the tabletop plane.
        - Casts shadow along the projected light vector: s = -[cos(phi), sin(phi)] / tan(theta)
        - Implements physical contact hardening (sharp under base, soft penumbra far away).
        """
        h, w = object_mask.shape
        rad_az = math.radians(light_azimuth_deg)
        rad_el = math.radians(max(15.0, light_elevation_deg))

        # Ground projection offset in pixels
        length = (h * 0.28) / math.tan(rad_el)
        shift_x = -length * math.sin(rad_az)
        shift_y = length * math.cos(rad_az) * 0.45  # perspective foreshortening on plane

        # 1. Base footprint of object sitting flush on table (lowest 20% of mask)
        y_indices, x_indices = np.where(object_mask > 0.1)
        if len(y_indices) == 0:
            return np.zeros((h, w), dtype=np.float32)

        base_y_thresh = np.percentile(y_indices, 80)
        footprint_mask = np.zeros_like(object_mask)
        footprint_mask[(object_mask > 0.1) & (np.arange(h)[:, None] >= base_y_thresh)] = 1.0

        # 2. Directional Shadow Projection using Affine Shear
        M = np.float32([
            [1.0, -shift_x / (h * 0.4), shift_x * 0.5],
            [0.0, 0.45, shift_y + h * 0.35]
        ])
        projected = cv2.warpAffine(object_mask, M, (w, h), flags=cv2.INTER_LINEAR)

        # 3. Contact Hardening Blur (Sharp contact near base, soft penumbra further out)
        contact_ao = cv2.GaussianBlur(footprint_mask, (15, 15), 3.0)
        soft_penumbra = cv2.GaussianBlur(projected, (35, 35), 12.0)

        # Combine contact AO + directional shadow
        shadow_matte = (contact_ao * 0.85 + soft_penumbra * 0.60) * intensity
        shadow_matte = np.clip(shadow_matte, 0.0, 0.88)

        # Ensure shadow does not occlude the virtual object itself
        shadow_matte[object_mask > 0.1] = 0.0

        return shadow_matte

    @torch.no_grad()
    def process_ar_frame(self, vp_index: int, background_bgr: np.ndarray) -> np.ndarray:
        """
        Executes real-time AR composition with neural light transport:
        1. Infers denoised virtual object and G-buffers via U-Net.
        2. Computes dynamic contact shadow matching active light angle.
        3. Composites physically grounded AR render onto camera passthrough.
        """
        if self.live_mode:
            stream = self.rasterizer.render_stream(
                cam_azimuth_deg=self.current_azimuth,
                cam_elevation_deg=self.current_elevation,
                cam_radius=self.camera_radius,
                light_azimuth_deg=self.light_azimuth,
                light_elevation_deg=self.light_elevation
            )
            input_tensor = stream["input"].unsqueeze(0).to(self.device)
            L_cam_tensor = stream["light_dir_cam"].unsqueeze(0).to(self.device)
        else:
            frame_data = self.viewpoints[vp_index]["data"]
            input_tensor = frame_data["input"].unsqueeze(0).to(self.device)  # (1, 7, H, W)

            # Compute camera-space light direction from active light azimuth/elevation
            rad_az = math.radians(self.light_azimuth)
            rad_el = math.radians(self.light_elevation)
            lx = math.cos(rad_el) * math.sin(rad_az)
            ly = math.cos(rad_el) * math.cos(rad_az)
            lz = math.sin(rad_el)
            L_world = np.array([lx, ly, lz], dtype=np.float32)

            c2w = frame_data["c2w_matrix"].numpy()
            R_cam = c2w[:3, :3]
            L_cam = R_cam.T @ L_world
            norm_c = np.linalg.norm(L_cam)
            L_cam = L_cam / (norm_c + 1e-8)
            L_cam_tensor = torch.from_numpy(L_cam).unsqueeze(0).to(self.device)

        # Measure Pure GPU Inference Latency
        if self.device.type == "cuda":
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            if isinstance(self.model, RelightingGlimpseUNet):
                pred_tensor = self.model(input_tensor, L_cam_tensor)
            else:
                pred_tensor = self.model(input_tensor)
            ender.record()
            torch.cuda.synchronize()
            self.last_latency = starter.elapsed_time(ender)
        else:
            t0 = time.perf_counter()
            if isinstance(self.model, RelightingGlimpseUNet):
                pred_tensor = self.model(input_tensor, L_cam_tensor)
            else:
                pred_tensor = self.model(input_tensor)
            self.last_latency = (time.perf_counter() - t0) * 1000.0

        self.fps = 1000.0 / self.last_latency if self.last_latency > 0 else 0.0

        # Convert tensors to uint8 RGB numpy arrays
        pred_rgb = (pred_tensor[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)

        draft_rgb = (input_tensor[0, :3].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        draft_bgr = cv2.cvtColor(draft_rgb, cv2.COLOR_RGB2BGR)

        # Extract depth / silhouette mask and 3D ground shadow from input stream
        if self.live_mode and "object_mask" in stream:
            object_mask = stream["object_mask"]
            shadow_matte = stream.get("shadow_matte", np.zeros_like(object_mask))
        else:
            disparity_map = input_tensor[0, 3].cpu().numpy()
            object_mask = (disparity_map > 0.05).astype(np.float32)
            # In dataset playback mode: extract ray-traced contact shadow directly from neural floor prediction
            pred_floor_gray = pred_tensor[0].mean(dim=0).cpu().numpy().clip(0, 1)
            shadow_matte = np.clip((0.35 - pred_floor_gray) / 0.35, 0.0, 1.0) * (1.0 - object_mask)
            shadow_matte = np.clip(shadow_matte * 1.5, 0.0, 0.92)

        object_mask_3c = np.stack([object_mask] * 3, axis=-1)
        shadow_matte_3c = np.stack([shadow_matte] * 3, axis=-1)

        # Differential Shadow Matting: I_composite = I_camera * (1 - M_shadow) + I_virtual * alpha
        bg_resized = cv2.resize(background_bgr, (512, 512))
        bg_shadowed = (bg_resized.astype(np.float32) * (1.0 - shadow_matte_3c)).clip(0, 255).astype(np.uint8)

        # Alpha composite virtual object on top of physical shadowed tabletop
        ar_composite = (pred_bgr.astype(np.float32) * object_mask_3c + bg_shadowed.astype(np.float32) * (1.0 - object_mask_3c)).clip(0, 255).astype(np.uint8)

        # Mode Selection
        if self.view_mode == 1:
            display = ar_composite
        elif self.view_mode == 2:
            # Shadow Matte visualization heatmap
            shadow_vis = (shadow_matte_3c * 255.0).astype(np.uint8)
            display = cv2.applyColorMap(shadow_vis[..., 0], cv2.COLORMAP_JET)
        elif self.view_mode == 3:
            # Pure neural prediction including studio floor & swinging contact shadow
            display = pred_bgr
        elif self.view_mode == 4:
            # 4-Way Quad View: [Draft 2-spp | Pure Neural | Camera Passthrough | Augmented AR]
            top_row = np.concatenate([draft_bgr, pred_bgr], axis=1)
            bot_row = np.concatenate([bg_resized, ar_composite], axis=1)
            quad = np.concatenate([top_row, bot_row], axis=0)
            display = cv2.resize(quad, (512, 512))
        else:
            display = ar_composite

        return display

    def run(self):
        """Interactive real-time Mixed Reality loop."""
        window_name = "draft2path-mr: Real-Time Mixed Reality AR Engine"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1100, 800)

        dragging_camera = False
        dragging_light = False
        last_x, last_y = 0, 0

        def on_mouse(event, x, y, flags, param):
            nonlocal dragging_camera, dragging_light, last_x, last_y
            is_shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)

            # Left Click: Camera Orbit (or Light Orbit if Shift is held)
            if event == cv2.EVENT_LBUTTONDOWN:
                if is_shift:
                    dragging_light = True
                    dragging_camera = False
                else:
                    dragging_camera = True
                    dragging_light = False
                last_x, last_y = x, y
            elif event == cv2.EVENT_MOUSEMOVE:
                if dragging_camera:
                    dx = x - last_x
                    dy = y - last_y
                    self.current_azimuth = (self.current_azimuth - dx * 0.5) % 360.0
                    self.current_elevation = np.clip(self.current_elevation + dy * 0.3, 5.0, 80.0)
                    last_x, last_y = x, y
                elif dragging_light or bool(flags & cv2.EVENT_FLAG_RBUTTON):
                    dx = x - last_x
                    dy = y - last_y
                    self.light_azimuth = (self.light_azimuth + dx * 0.7) % 360.0
                    self.light_elevation = np.clip(self.light_elevation - dy * 0.4, 15.0, 85.0)
                    last_x, last_y = x, y
            elif event == cv2.EVENT_LBUTTONUP:
                dragging_camera = False
                dragging_light = False

            # Right Click: Dynamic Light Source Orbit
            elif event == cv2.EVENT_RBUTTONDOWN:
                dragging_light = True
                dragging_camera = False
                last_x, last_y = x, y
            elif event == cv2.EVENT_RBUTTONUP:
                dragging_light = False

        cv2.setMouseCallback(window_name, on_mouse)

        mode_names = {
            1: "Full AR Passthrough (Neural Object + Neural Contact Shadow)",
            2: "Differential Shadow Matte Heatmap (M_shadow)",
            3: "Pure Neural Render (Full Frame with Studio Floor)",
            4: "4-Way Quad View: [Draft | Neural | Camera | AR Composite]"
        }

        print("\n" + "=" * 70)
        print("glimpse Real-Time AR Engine ACTIVE!")
        print("Interactive Controls:")
        print("  - Left Mouse Drag   : Orbit Camera View")
        print("  - Right Mouse Drag  : Move Dynamic Light Source (or Shift + Left Drag)")
        print("  - A / D / W / S     : Move Dynamic Light Source (Azimuth & Elevation)")
        print("  - Keys 1, 2, 3, 4   : Switch Display Mode")
        print("  - Tab / 'o'         : Switch Virtual 3D Asset (Helmet -> BoomBox -> Camera)")
        print("  - 'l'               : Auto-Orbit Dynamic Light")
        print("  - Spacebar          : Auto-Spin Camera")
        print("  - ESC / 'q'         : Exit")
        print("=" * 70 + "\n")

        while True:
            # Automated animation modes
            if self.auto_spin_camera:
                self.current_azimuth = (self.current_azimuth + 1.2) % 360.0
            if self.auto_orbit_light:
                self.light_azimuth = (self.light_azimuth + 2.0) % 360.0

            # 1. Grab Passthrough Video Feed (Webcam or Desktop)
            if self.has_webcam:
                ret, bg_frame = self.cap.read()
                if not ret:
                    bg_frame = self.desk_bg
            else:
                bg_frame = self.desk_bg

            # 2. Render and Process AR Frame (Live Continuous or Dataset Playback)
            if self.live_mode:
                display = self.process_ar_frame(0, bg_frame)
            else:
                nearest_idx = self.find_nearest_viewpoint(
                    self.current_azimuth,
                    self.current_elevation,
                    self.light_azimuth,
                    self.light_elevation
                )
                display = self.process_ar_frame(nearest_idx, bg_frame)

            # 3. Draw Telemetry HUD & Light Compass
            h, w, _ = display.shape
            cur_obj = self.object_names[self.current_obj_idx]
            
            # HUD Strings
            mode_tag = "LIVE" if self.live_mode else "PLAYBACK"
            hud1 = f"GPU: {self.last_latency:.2f} ms | FPS: {self.fps:.1f} | [{mode_tag}] Asset: [{cur_obj.upper()}] (Tab to switch)"
            hud2 = f"Dynamic Light: Az={self.light_azimuth:.1f}deg, El={self.light_elevation:.1f}deg (Right-drag/A,D,W,S)"
            hud3 = f"Mode [{self.view_mode}]: {mode_names[self.view_mode]}"
            hud4 = "Left-drag: Orbit View | Right-drag/A,D,W,S: Move Light | [L] Auto-Light | [Space] Auto-Cam"

            cv2.rectangle(display, (10, 10), (min(w - 10, 750), 96), (15, 15, 15), -1)
            cv2.rectangle(display, (10, 10), (min(w - 10, 750), 96), (0, 255, 128), 1)

            cv2.putText(display, hud1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 128), 1, cv2.LINE_AA)
            cv2.putText(display, hud2, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(display, hud3, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(display, hud4, (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

            # Draw Light Direction Compass on HUD (top-right)
            compass_cx, compass_cy = min(w - 55, 710), 55
            compass_r = 30
            cv2.circle(display, (compass_cx, compass_cy), compass_r, (30, 30, 30), -1)
            cv2.circle(display, (compass_cx, compass_cy), compass_r, (0, 255, 128), 1)
            cv2.circle(display, (compass_cx, compass_cy), 2, (150, 150, 150), -1)
            
            rad_az = math.radians(self.light_azimuth)
            sun_x = int(compass_cx + compass_r * 0.75 * math.sin(rad_az))
            sun_y = int(compass_cy - compass_r * 0.75 * math.cos(rad_az))
            cv2.line(display, (compass_cx, compass_cy), (sun_x, sun_y), (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(display, (sun_x, sun_y), 5, (0, 255, 255), -1)

            cv2.imshow(window_name, display)

            # Key Handling
            raw_key = cv2.waitKey(1)
            key = raw_key & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                self.view_mode = int(chr(key))
            elif key == ord(' '):
                self.auto_spin_camera = not self.auto_spin_camera
            elif key == ord('l'):
                self.auto_orbit_light = not self.auto_orbit_light
            elif key == ord('\t') or key == ord('o'):
                self.current_obj_idx = (self.current_obj_idx + 1) % len(self.object_names)
                self.load_active_object(self.object_names[self.current_obj_idx])
            elif key == ord('a') or raw_key in (81, 2424832, 0x250000):  # Left / A
                self.light_azimuth = (self.light_azimuth - 8.0) % 360.0
            elif key == ord('d') or raw_key in (83, 2555904, 0x270000):  # Right / D
                self.light_azimuth = (self.light_azimuth + 8.0) % 360.0
            elif key == ord('w') or raw_key in (82, 2490368, 0x260000):  # Up / W
                self.light_elevation = np.clip(self.light_elevation + 5.0, 15.0, 85.0)
            elif key == ord('s') or raw_key in (84, 2621440, 0x280000):  # Down / S
                self.light_elevation = np.clip(self.light_elevation - 5.0, 15.0, 85.0)

        if self.has_webcam:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    default_data_dir = "data/dynamic_relighting" if Path("data/dynamic_relighting").exists() else "data/multiobject"
    default_checkpoint = "checkpoints/glimpse_relighting_latest.pt" if Path("checkpoints/glimpse_relighting_latest.pt").exists() else "checkpoints/glimpse_baseline_latest.pt"

    parser = argparse.ArgumentParser(description="glimpse Real-Time Mixed Reality AR Engine")
    parser.add_argument("--models_dir", type=str, default="assets/models", help="Directory containing .glb 3D assets for live GPU rendering")
    parser.add_argument("--data_dir", type=str, default=default_data_dir, help="Root dynamic lighting dataset directory for playback mode")
    parser.add_argument("--checkpoint", type=str, default=default_checkpoint, help="Neural model checkpoint")
    parser.add_argument("--base_channels", type=int, default=16, help="Model base channels")
    parser.add_argument("--camera_id", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--playback", action="store_true", help="Force discrete dataset playback mode instead of live GPU rasterization")
    args = parser.parse_args()

    runtime = GlimpseARRuntime(
        dataset_root=args.data_dir,
        models_dir=args.models_dir,
        checkpoint_path=args.checkpoint,
        base_channels=args.base_channels,
        camera_id=args.camera_id,
        live_rendering=not args.playback
    )
    runtime.run()


if __name__ == "__main__":
    main()

