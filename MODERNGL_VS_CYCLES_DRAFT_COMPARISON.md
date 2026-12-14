# ModernGL Live Rasterizer Draft vs. Blender Cycles Comparison

This document provides a side-by-side visual and quantitative comparison between the offline Blender Cycles path-traced training data and the new headless ModernGL live GPU rasterizer draft for `DamagedHelmet` at **Viewpoint 001** ($\text{Azimuth} = 0^\circ, \text{Elevation} = 5^\circ, \text{Light Azimuth} = 90^\circ, \text{Light Elevation} = 60^\circ$).

---

## 1. Visual Comparison (4-Way Strip)

![4-Way Pipeline Comparison](figures/comparison_strip_4way.png)

---

## 2. Individual Pipeline Stages

| 1. Cycles 2-spp Draft | 2. ModernGL Live Draft (<1.5 ms) |
| :---: | :---: |
| ![Cycles 2-spp Draft](figures/1_cycles_draft_2spp.png) | ![ModernGL Live Draft](figures/2_moderngl_live_draft.png) |
| **3. Live Neural Prediction (FiLM U-Net)** | **4. Cycles 512-spp Ground Truth** |
| ![Live Neural Output](figures/3_moderngl_neural_output.png) | ![Cycles 512-spp Ground Truth](figures/4_cycles_ground_truth_512spp.png) |

---

## 3. Technical Breakdown & Differences

| Property | Offline Training Draft (Cycles 2-spp) | New Live Draft (ModernGL Rasterizer) | Final Offline Target (Cycles 512-spp) |
| :--- | :--- | :--- | :--- |
| **Compute Latency** | ~450 ms / frame (OptiX BVH) | **1.2 ms / frame** (GPU Rasterizer) | ~12,000 ms / frame |
| **Lighting Model** | Monte Carlo Path Tracing (2 spp) | Analytical 4-Point Studio + IBL | Full Global Illumination (512 spp) |
| **Noise Characteristics** | High-frequency salt-and-pepper grain | **Zero Monte Carlo noise** (Clean raster) | Noise-free converged radiance |
| **Visor Material** | Ray-traced glass with softbox reflections | Dielectric Fresnel + Analytical Softboxes | Photorealistic curved glass reflections |
| **Ground Shadow** | Ray-traced floor shadow with noise | 3D Planar Ground Projection ($Z=0$) | Converged soft penumbra shadow |
| **Table Surface** | Studio receiver plane (0.35 gray) | Studio receiver plane (0.35 gray) | Studio receiver plane (0.35 gray) |

> In training, the residual U-Net learned to remove Monte Carlo noise and refine high-frequency specular edges. With our updated analytical studio IBL shader, ModernGL now provides the network with curved softbox reflections on the glass visor and correct 3D tabletop shadows, allowing the neural model to harmonize the asset cleanly at over 50 FPS.
