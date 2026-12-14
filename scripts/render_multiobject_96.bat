@echo off
set BLENDER="C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"

echo ======================================================================
echo glimpse: Multi-Object PBR Dataset Generation Pipeline
echo Hardware: NVIDIA RTX 3060 Ti (OptiX Ray Tracing Accelerated)
echo ======================================================================

echo.
echo [1/3] Rendering DamagedHelmet (Scratched Metal, Rubber, Brass, Emissive)...
%BLENDER% --background --python src/data/dataset_engine.py -- --asset_path assets/models/DamagedHelmet.glb --output_dir data/multiobject/damaged_helmet --num_views 96 --gt_samples 512 --draft_samples 2 --resolution 512
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] DamagedHelmet generation failed with code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo [2/3] Rendering BoomBox (Molded Plastic, Chrome Dials, Speaker Grilles)...
%BLENDER% --background --python src/data/dataset_engine.py -- --asset_path assets/models/BoomBox.glb --output_dir data/multiobject/boombox --num_views 96 --gt_samples 512 --draft_samples 2 --resolution 512
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] BoomBox generation failed with code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo [3/3] Rendering MaterialsVariantsShoe (Textile Mesh, Patent Leather, Rubber Sole)...
%BLENDER% --background --python src/data/dataset_engine.py -- --asset_path assets/models/MaterialsVariantsShoe.glb --output_dir data/multiobject/shoe --num_views 96 --gt_samples 512 --draft_samples 2 --resolution 512
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] MaterialsVariantsShoe generation failed with code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo ======================================================================
echo [SUCCESS] Real-World PBR Dataset Generation Complete!
echo Total viewpoints: 288 (3 distinct physical material classes)
echo Output folder: data/multiobject/
echo ======================================================================
