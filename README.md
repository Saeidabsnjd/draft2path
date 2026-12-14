# draft2path-mr — Sub-15 ms Path-Traced Neural Reconstruction from Real-Time Rasterizer Drafts

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange)
![ModernGL](https://img.shields.io/badge/ModernGL-5.x-lightgrey)
![Blender](https://img.shields.io/badge/Blender-4.x%2F5.x-lightblue)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview
`draft2path-mr` is a real-time neural rendering and illumination harmonization pipeline for Mixed Reality (MR). Rather than relying on slow iterative diffusion or continuous Monte Carlo BVH traversal at runtime, the system couples an analytical sub-1.5 ms GPU rasterizer with a single-pass conditional residual U-Net (`~1.77M` parameters) to reconstruct converged 512-spp path-traced appearance, subsurface scattering, and 3D planar tabletop contact shadows within a strict `<15 ms` (`>60 FPS`) frame-time budget.

Key components:
- **G-Buffer Conditioning:** 7-channel input stream comprising fast draft RGB (3), normalized inverse disparity $d = 1/Z$ (1), and camera-space surface normals (3).
- **Camera-Space FiLM Relighting:** Feature-wise Linear Modulation conditioned on the normalized camera-space light vector $\mathbf{L}_{\text{cam}} = \mathbf{R}_{\text{cam}}^{\top} \mathbf{L}_{\text{world}}$, preserving rotational invariance under $360^\circ$ camera orbits.
- **Rasterizer-to-Path-Tracing Domain Adaptation:** Live ModernGL PBR shader alignment (4-point studio model, dielectric Fresnel, and $Z=0$ planar shadow projection) enabling continuous real-time interaction.

## Structure
```text
src/
  data/
    camera_orbit.py                  Spherical camera trajectory and upper-hemisphere orbit generator
    dataset_engine.py                Headless Blender Cycles engine exporting 512-spp GT, 2-spp draft, and OpenEXR G-buffers
    dataset.py                       PyTorch multimodal dataset loader with 32-bit float OpenEXR parsing
  models/
    baseline_unet.py                 Lightweight residual U-Net (1.70M params, ~9.0 ms @ 512x512)
    relighting_unet.py               FiLM-conditioned relighting U-Net (1.77M params, ~9.5 ms @ 512x512)
  losses/
    losses.py                        Composite loss (Charbonnier + Sobel Edge Gradient + VGG perceptual)
  render/
    live_rasterizer.py               Sub-1.5 ms ModernGL GPU rasterizer with 3D planar tabletop shadow projection
  utils/                             Camera projection math and EXR I/O helpers
  train.py                           Baseline neural renderer training engine
  train_relighting.py                Dynamic FiLM relighting training engine
  evaluate.py                        Quantitative PSNR, SSIM, MAE, and CUDA latency benchmark suite
  ar_runtime.py                      Interactive real-time Mixed Reality runtime loop
  interactive_demo.py                Lightweight interactive viewer prototype
```

## Reproduce

```bash
# 1. Clone repository and create environment
git clone https://github.com/Saeidabsnjd/draft2path-mr.git
cd draft2path-mr
python -m venv .venv

# Windows activation:
.venv\Scripts\activate
# Linux activation:
source .venv/bin/activate

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install openexr numpy pillow moderngl trimesh opencv-python

# 3. Generate paired synthetic training data via Blender (Headless Cycles)
blender --background --python src/data/dataset_engine.py -- --asset_path assets/models/DamagedHelmet.glb --output_dir data/multiobject/damaged_helmet --num_views 96 --gt_samples 512 --draft_samples 2 --resolution 512

# 4. Train and benchmark
python src/train.py --data_dir data/multiobject --epochs 300 --batch_size 4 --base_channels 16 --use_perceptual
python src/evaluate.py --data_dir data/multiobject --checkpoint checkpoints/glimpse_baseline_latest.pt --split all

# 5. Launch real-time interactive AR runtime
python src/ar_runtime.py
```
