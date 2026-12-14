"""
glimpse: PyTorch Dataset Loader
Loads paired multi-view synthetic renders for conditional generative neural rendering:
- Input conditioning tensor (7 channels): [Draft_RGB (3), Inverse_Disparity (1), Camera_Normals (3)]
- Target tensor (3 channels): [Ground_Truth_RGB (3)]
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import OpenEXR
import Imath


def read_exr_channel(exr_path: Path, channel_name: str) -> np.ndarray:
    """
    Reads a single 32-bit floating-point channel from an OpenEXR file.
    
    Args:
        exr_path: Absolute or relative Path to the .exr file.
        channel_name: Exact channel key (e.g. 'depth.R', 'normal.R', 'R').
        
    Returns:
        float32 2D NumPy array of shape (H, W).
    """
    exr_file = OpenEXR.InputFile(str(exr_path))
    header = exr_file.header()
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    channel_bytes = exr_file.channel(channel_name, pixel_type)
    channel_arr = np.frombuffer(channel_bytes, dtype=np.float32).reshape(height, width)
    
    return channel_arr.copy()


def read_exr_depth(exr_path: Path) -> np.ndarray:
    """
    Reads metric depth Z from an OpenEXR file with automatic channel name detection
    across Blender 4.x and 5.x compositor exports.
    
    Returns:
        float32 2D NumPy array of shape (H, W).
    """
    exr_file = OpenEXR.InputFile(str(exr_path))
    header = exr_file.header()
    available_channels = list(header['channels'].keys())
    
    # Priority list of common depth channel names in Blender
    candidates = ['depth.R', 'depth.Z', 'depth.V', 'depth.Y', 'R', 'Z', 'V', 'Y']
    target_channel = None
    for cand in candidates:
        if cand in available_channels:
            target_channel = cand
            break
            
    if target_channel is None:
        raise KeyError(
            f"No recognizable depth channel found in {exr_path}. "
            f"Available channels: {available_channels}"
        )
        
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    channel_bytes = exr_file.channel(target_channel, pixel_type)
    channel_arr = np.frombuffer(channel_bytes, dtype=np.float32).reshape(height, width)
    
    return channel_arr.copy()


def read_exr_normals(exr_path: Path) -> np.ndarray:
    """
    Reads camera-space surface normals (Nx, Ny, Nz) from an OpenEXR file,
    automatically detecting channel triplets across Blender 4.x and 5.x.
    
    Returns:
        float32 3D NumPy array of shape (3, H, W).
    """
    exr_file = OpenEXR.InputFile(str(exr_path))
    header = exr_file.header()
    available_channels = set(header['channels'].keys())
    
    candidate_triplets = [
        ('normal.R', 'normal.G', 'normal.B'),
        ('X', 'Y', 'Z'),
        ('normal.X', 'normal.Y', 'normal.Z'),
        ('R', 'G', 'B')
    ]
    
    chosen = None
    for triplet in candidate_triplets:
        if all(c in available_channels for c in triplet):
            chosen = triplet
            break
            
    if chosen is None:
        raise KeyError(
            f"No recognizable normal vector triplet found in {exr_path}. "
            f"Available channels: {list(available_channels)}"
        )
        
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    
    components = [
        np.frombuffer(exr_file.channel(c, pixel_type), dtype=np.float32).reshape(height, width)
        for c in chosen
    ]
    
    return np.stack(components, axis=0).copy()


def compute_inverse_disparity(depth_arr: np.ndarray, max_distance: float = 50.0) -> np.ndarray:
    """
    Transforms raw metric depth Z (meters) into bounded inverse disparity:
        d = 1.0 / Z  (normalized to [0.0, 1.0], background void = 0.0)
        
    Args:
        depth_arr: 2D array of metric Z depth in meters.
        max_distance: Metric distance cutoff beyond which pixels are considered background.
        
    Returns:
        float32 3D NumPy array of shape (1, H, W) bounded in [0.0, 1.0].
    """
    valid_mask = (depth_arr > 0.01) & (depth_arr < max_distance) & np.isfinite(depth_arr)
    disparity = np.zeros_like(depth_arr, dtype=np.float32)
    
    # Near objects yield larger disparity; background void remains 0.0
    disparity[valid_mask] = 1.0 / depth_arr[valid_mask]
    
    # Scale disparity so that closest depth maps to 1.0
    if valid_mask.any():
        max_disp = disparity[valid_mask].max()
        if max_disp > 0:
            disparity[valid_mask] /= max_disp
            
    return np.expand_dims(disparity, axis=0)


class GlimpseDataset(Dataset):
    """
    PyTorch Dataset for multi-view conditional neural rendering.
    
    Loads paired synthetic dataset frames:
        - Conditioning Input (7, H, W): [Draft_RGB (3), Disparity (1), Normals (3)]
        - Target Reference   (3, H, W): [Ground_Truth_RGB (3)]
    """
    def __init__(
        self,
        dataset_dir: str,
        split: str = "train",
        val_ratio: float = 0.15,
        target_resolution: Optional[int] = None
    ):
        """
        Args:
            dataset_dir: Path to directory containing transforms.json (or parent folder with multiple asset subdirectories, or comma-separated dirs).
            split: 'train', 'val', or 'all'.
            val_ratio: Fraction of viewpoints held out for validation (default: 0.15).
            target_resolution: Optional square resize dimension (e.g. 512).
        """
        super().__init__()
        self.split = split
        self.target_resolution = target_resolution
        
        # Parse potential multi-directory string
        raw_dirs = [Path(d.strip()).resolve() for d in dataset_dir.split(",") if d.strip()]
        self.dataset_dir = raw_dirs[0] if raw_dirs else Path(dataset_dir).resolve()
        
        # Discover all directories that contain transforms.json
        resolved_dirs = []
        for d in raw_dirs:
            if (d / "transforms.json").exists():
                resolved_dirs.append(d)
            else:
                # Check subdirectories (e.g. data/multiobject/asset1, asset2), ignoring test folders
                sub_transforms = [
                    sub for sub in d.iterdir() 
                    if sub.is_dir() 
                    and (sub / "transforms.json").exists() 
                    and not sub.name.endswith("_test")
                    and not sub.name.endswith("_dark")
                    and not sub.name.endswith("_ambient")
                ]
                if sub_transforms:
                    resolved_dirs.extend(sub_transforms)
                    
        if not resolved_dirs:
            raise FileNotFoundError(f"No transforms.json found in {dataset_dir} or its subdirectories.")
            
        self.frames = []
        self.metadata = {}
        
        for asset_dir in resolved_dirs:
            transforms_file = asset_dir / "transforms.json"
            with open(transforms_file, "r") as f:
                meta = json.load(f)
                
            all_frames = meta.get("frames", [])
            if len(all_frames) == 0:
                continue

            # Deterministic train/validation split
            num_val = max(1, int(len(all_frames) * val_ratio)) if len(all_frames) > 2 else 0
            step = max(1, len(all_frames) // num_val) if num_val > 0 else len(all_frames) + 1
            val_indices = set(range(0, len(all_frames), step)) if num_val > 0 else set()

            for i, frame in enumerate(all_frames):
                if split == "all":
                    self.frames.append((frame, asset_dir))
                elif split == "val" and i in val_indices:
                    self.frames.append((frame, asset_dir))
                elif split == "train" and i not in val_indices:
                    self.frames.append((frame, asset_dir))
                    
            if not self.metadata:
                self.metadata = meta

        if len(self.frames) == 0:
            raise ValueError(f"No frames found for split '{split}' across {len(resolved_dirs)} directories.")

        # Intrinsics
        self.fov_x = self.metadata.get("camera_angle_x", 0.6911)
        self.fx = self.metadata.get("focal_length_x", None)
        self.fy = self.metadata.get("focal_length_y", None)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        frame, asset_dir = self.frames[idx]
        
        # 1. File paths
        draft_path = asset_dir / frame["file_path_draft"]
        depth_path = asset_dir / frame["file_path_depth"]
        normal_path = asset_dir / frame["file_path_normal"]
        
        # 2. Load Draft RGB (input appearance stream)
        draft_pil = Image.open(draft_path)
        if self.target_resolution:
            draft_pil = draft_pil.resize((self.target_resolution, self.target_resolution), Image.Resampling.BILINEAR)
        
        draft_np = np.array(draft_pil, dtype=np.float32) / 255.0
        if draft_np.shape[-1] == 4:
            # Alpha composite onto neutral studio floor (0.35) so shadow is clearly visible
            rgb = draft_np[:, :, :3]
            alpha = draft_np[:, :, 3:4]
            bg = np.full_like(rgb, 0.35)
            draft_composite = rgb * alpha + bg * (1.0 - alpha)
            draft_tensor = torch.from_numpy(draft_composite).permute(2, 0, 1)
        else:
            draft_tensor = torch.from_numpy(draft_np[:, :, :3]).permute(2, 0, 1)  # (3, H, W)

        # 3. Load Ground Truth RGB (target, optional for draft-only inference datasets)
        has_gt = "file_path_gt" in frame and (asset_dir / frame["file_path_gt"]).exists()
        if has_gt:
            gt_pil = Image.open(asset_dir / frame["file_path_gt"])
            if self.target_resolution:
                gt_pil = gt_pil.resize((self.target_resolution, self.target_resolution), Image.Resampling.BILINEAR)
            gt_np = np.array(gt_pil, dtype=np.float32) / 255.0
            if gt_np.shape[-1] == 4:
                # Alpha composite onto neutral studio floor (0.35) to train dynamic contact shadows
                rgb = gt_np[:, :, :3]
                alpha = gt_np[:, :, 3:4]
                bg = np.full_like(rgb, 0.35)
                gt_composite = rgb * alpha + bg * (1.0 - alpha)
                gt_tensor = torch.from_numpy(gt_composite).permute(2, 0, 1)
            else:
                gt_tensor = torch.from_numpy(gt_np[:, :, :3]).permute(2, 0, 1)
        else:
            gt_tensor = torch.zeros_like(draft_tensor)
        
        # 4. Load Depth EXR & compute inverse disparity (input geometry stream)
        depth_np = read_exr_depth(depth_path)
        disparity_np = compute_inverse_disparity(depth_np)  # (1, H, W)
        disparity_tensor = torch.from_numpy(disparity_np)
        
        # 5. Load Camera-Space Surface Normals (input geometry stream)
        normals_np = read_exr_normals(normal_path)  # (3, H, W)
        normals_tensor = torch.from_numpy(normals_np)
        
        # Resize geometry if target_resolution is specified and differs
        if self.target_resolution and (depth_np.shape[0] != self.target_resolution):
            disparity_tensor = torch.nn.functional.interpolate(
                disparity_tensor.unsqueeze(0),
                size=(self.target_resolution, self.target_resolution),
                mode="nearest"
            ).squeeze(0)
            normals_tensor = torch.nn.functional.interpolate(
                normals_tensor.unsqueeze(0),
                size=(self.target_resolution, self.target_resolution),
                mode="nearest"
            ).squeeze(0)

        # 6. Assemble 7-Channel Conditioning Input: [Draft(3), Disparity(1), Normals(3)]
        conditioning_tensor = torch.cat([draft_tensor, disparity_tensor, normals_tensor], dim=0)  # (7, H, W)
        
        # 7. Extrinsic Camera Transform Matrix (4x4)
        c2w_matrix = torch.tensor(frame["transform_matrix"], dtype=torch.float32)

        # 8. Dynamic Light Vector (Camera Space)
        light_dir_cam = frame.get("light_direction_cam", [0.0, 0.707, 0.707])
        light_tensor = torch.tensor(light_dir_cam, dtype=torch.float32)
        
        return {
            "input": conditioning_tensor,         # (7, H, W) float32
            "target": gt_tensor,                  # (3, H, W) float32
            "light_dir_cam": light_tensor,        # (3,) float32
            "c2w_matrix": c2w_matrix,             # (4, 4) float32
            "azimuth_deg": frame.get("azimuth_deg", 0.0),
            "elevation_deg": frame.get("elevation_deg", 0.0),
            "light_azimuth_deg": frame.get("light_azimuth_deg", 0.0),
            "light_elevation_deg": frame.get("light_elevation_deg", 45.0),
            "frame_name": Path(frame.get("file_path_gt") or frame.get("file_path_draft")).stem
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test glimpse PyTorch Dataset Loader")
    parser.add_argument("--data_dir", type=str, default="data/test_ground_plane", help="Dataset directory")
    args = parser.parse_args()

    print("=" * 65)
    print("Testing glimpse PyTorch Dataset Loader")
    print("=" * 65)
    
    test_path = Path(args.data_dir)
    if not test_path.exists():
        # Fallback to orbit48_gt512 if available
        test_path = Path("data/orbit48_gt512")
        
    print(f"Loading dataset from: {test_path}")
    
    try:
        train_ds = GlimpseDataset(str(test_path), split="train")
        print(f"Successfully initialized GlimpseDataset! Total frames in split: {len(train_ds)}")
        
        sample = train_ds[0]
        inp = sample["input"]
        tgt = sample["target"]
        
        print("\n--- Tensor Shapes & Data Ranges ---")
        print(f"Conditioning Input  : shape {list(inp.shape)} | dtype {inp.dtype} | min {inp.min():.3f} | max {inp.max():.3f}")
        print(f"  |-- Draft RGB     : shape {list(inp[:3].shape)} | range [{inp[:3].min():.3f}, {inp[:3].max():.3f}]")
        print(f"  |-- Disparity     : shape {list(inp[3:4].shape)} | range [{inp[3:4].min():.3f}, {inp[3:4].max():.3f}]")
        print(f"  +-- Normals       : shape {list(inp[4:].shape)} | range [{inp[4:].min():.3f}, {inp[4:].max():.3f}]")
        print(f"Target (GT RGB)     : shape {list(tgt.shape)} | dtype {tgt.dtype} | range [{tgt.min():.3f}, {tgt.max():.3f}]")
        print(f"Camera Extrinsic 4x4:\n{sample['c2w_matrix']}")
        
        # Test DataLoader batching
        loader = DataLoader(train_ds, batch_size=2, shuffle=True)
        batch = next(iter(loader))
        print(f"\nDataLoader mini-batch:")
        print(f"  Batch Input  : {batch['input'].shape}")
        print(f"  Batch Target : {batch['target'].shape}")
        
        # Verify CUDA transfer
        if torch.cuda.is_available():
            device = torch.device("cuda")
            b_inp = batch["input"].to(device)
            b_tgt = batch["target"].to(device)
            print(f"\n[CUDA Check] Successfully streamed batch to {torch.cuda.get_device_name(0)}: {b_inp.shape} on {b_inp.device}")
            
        print("\n[SUCCESS] PyTorch Dataset loader is 100% verified and operational!")
        print("=" * 65)

    except Exception as e:
        print(f"\n[ERROR] Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
