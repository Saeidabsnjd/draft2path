"""
glimpse: Automated Blender Synthetic Dataset Engine
Executes headless within Blender 5.x to render paired multi-view datasets:
- Ground Truth: Cycles path-traced at 512+ spp with Subsurface Scattering
- Draft Input: Cycles path-traced at 2 spp
- G-Buffers: Metric Depth (Z) and Camera-Space Surface Normals
- Camera Metadata: transforms.json (NeRF / 3DGS format)
"""

import sys
import os
import json
import math
import argparse
from pathlib import Path
import numpy as np

# Add project root to sys.path so we can import our camera_orbit module
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import bpy
import mathutils
from src.data.camera_orbit import generate_hemisphere_orbit, spherical_to_cartesian, compute_look_at_matrix


def parse_args():
    """
    Parses command line arguments passed after Blender's '--' separator.
    Example: blender -b -P dataset_engine.py -- --output_dir ./data/run1
    """
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="glimpse Blender Synthetic Dataset Engine")
    parser.add_argument("--output_dir", type=str, default="data/sample_dataset", help="Output directory path")
    parser.add_argument("--samples_gt", type=int, default=512, help="Cycles samples for Ground Truth")
    parser.add_argument("--samples_draft", type=int, default=2, help="Cycles samples for Draft Input")
    parser.add_argument("--gt_samples", type=int, default=None, help="Alias for --samples_gt")
    parser.add_argument("--draft_samples", type=int, default=None, help="Alias for --samples_draft")
    parser.add_argument("--num_views", type=int, default=None, help="Total viewpoints (e.g. 96: 16 azimuth x 6 elevation)")
    parser.add_argument("--n_azimuth", type=int, default=12, help="Horizontal orbit steps (default: 12)")
    parser.add_argument("--n_elevation", type=int, default=4, help="Vertical elevation steps (default: 4)")
    parser.add_argument("--camera_radius", type=float, default=1.6, help="Distance from object in meters")
    parser.add_argument("--radii", type=str, default=None, help="Comma-separated radii (e.g. '1.3,1.7,2.1') for multi-distance orbit")
    parser.add_argument("--resolution", type=int, default=512, help="Image width and height in pixels")
    parser.add_argument("--asset_path", type=str, default=None, help="Optional path to 3D asset (.obj, .fbx, .glb, .ply, .stl)")
    parser.add_argument("--material", type=str, default="auto", choices=["auto", "ceramic", "plaster", "metal", "skin"], help="PBR material preset for untextured models (default: auto = preserve native or ceramic)")
    parser.add_argument("--sss_scale", type=float, default=0.10, help="Subsurface scattering scale in meters (default: 0.10)")
    parser.add_argument("--sss_weight", type=float, default=1.0, help="Subsurface scattering blend weight (default: 1.0)")
    parser.add_argument("--preserve_materials", action="store_true", default=True, help="Preserve native textures and shaders from imported 3D asset (default: True)")
    parser.add_argument("--draft_only", action="store_true", default=False, help="Render only draft 2-spp inputs with depth and normals (skips ground truth)")
    parser.add_argument("--shadow_catcher", action="store_true", default=False, help="Enable Cycles Shadow Catcher on ground plane (transparent background)")
    parser.add_argument("--dynamic_lighting", action="store_true", default=False, help="Orbit key light across multiple angles for dynamic relighting training")
    parser.add_argument("--n_lights_per_cam", type=int, default=4, help="Number of dynamic light angles per camera viewpoint (default: 4)")
    parser.add_argument("--light_radius", type=float, default=2.2, help="Distance from scene center to key light in meters (default: 2.2)")
    parser.add_argument("--light_energy", type=float, default=350.0, help="Energy of primary dynamic key light in Watts (default: 350.0)")
    
    args = parser.parse_args(argv)
    if args.gt_samples is not None:
        args.samples_gt = args.gt_samples
    if args.draft_samples is not None:
        args.samples_draft = args.draft_samples
    if args.num_views is not None:
        if args.num_views == 96:
            args.n_azimuth = 16
            args.n_elevation = 6
        elif args.num_views == 48:
            args.n_azimuth = 12
            args.n_elevation = 4
        else:
            elev = 6 if args.num_views % 6 == 0 else 4
            args.n_elevation = elev
            args.n_azimuth = max(1, args.num_views // elev)

    return args


def configure_optix_gpu():
    """
    Configures Blender Cycles GPU compute.
    - Uses OPTIX on RTX GPUs (e.g., RTX 3060 Ti / RTX 4090) with hardware RT cores.
    - Uses CUDA on GTX GPUs (e.g., GTX 1660 Ti) which lack dedicated RT cores.
    """
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'

    cycles_prefs = bpy.context.preferences.addons['cycles'].preferences
    
    # Query all available GPU devices
    cycles_prefs.compute_device_type = 'CUDA'
    cycles_prefs.get_devices()
    cuda_devices = [d for d in cycles_prefs.devices if d.type == 'CUDA']
    
    has_rtx = any("RTX" in d.name.upper() for d in cuda_devices)

    if has_rtx:
        # Use OptiX for hardware ray tracing on RTX GPUs
        cycles_prefs.compute_device_type = 'OPTIX'
        cycles_prefs.get_devices()
        for device in cycles_prefs.devices:
            if device.type == 'OPTIX':
                device.use = True
                print(f"[glimpse Engine] Enabled OptiX Hardware RT: {device.name}")
    else:
        # Use CUDA for GTX and non-RTX NVIDIA GPUs
        cycles_prefs.compute_device_type = 'CUDA'
        cycles_prefs.get_devices()
        for device in cycles_prefs.devices:
            if device.type == 'CUDA':
                device.use = True
                print(f"[glimpse Engine] Enabled CUDA GPU Compute: {device.name}")


def create_pbr_material(
    material_type="ceramic",
    sss_scale: float = 0.10,
    sss_weight: float = 1.0,
    name="PBR_Material"
):
    """
    Creates physically accurate PBR materials across dielectric, metallic, and organic classes.
    - ceramic: Glazed white porcelain (dielectric specular highlights, subtle IOR 1.5)
    - plaster: Matte classical sculptor's plaster (diffuse shading, zero SSS)
    - metal: Polished/brushed industrial conductor (metallic 1.0, roughness 0.22)
    - skin: Calibrated organic skin (warm tone, red hemoglobin BSSRDF scatter)
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_out = nodes.new(type='ShaderNodeOutputMaterial')
    node_out.location = (400, 0)

    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    bsdf.location = (0, 0)

    if material_type == "ceramic":
        # Glazed white/ivory porcelain with sharp specular highlights
        bsdf.inputs['Base Color'].default_value = (0.92, 0.90, 0.88, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.15
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.50
        elif 'Specular' in bsdf.inputs:
            bsdf.inputs['Specular'].default_value = 0.50
        if 'IOR' in bsdf.inputs:
            bsdf.inputs['IOR'].default_value = 1.50

    elif material_type == "plaster":
        # Matte classical sculptor's plaster (diffuse bust)
        bsdf.inputs['Base Color'].default_value = (0.78, 0.76, 0.73, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.70
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.10
        elif 'Specular' in bsdf.inputs:
            bsdf.inputs['Specular'].default_value = 0.10

    elif material_type == "metal":
        # Polished / brushed industrial metal
        bsdf.inputs['Base Color'].default_value = (0.95, 0.93, 0.88, 1.0)
        if 'Metallic' in bsdf.inputs:
            bsdf.inputs['Metallic'].default_value = 1.0
        bsdf.inputs['Roughness'].default_value = 0.22

    elif material_type == "skin":
        # Natural organic skin tone (warm Caucasian / Mediterranean base)
        bsdf.inputs['Base Color'].default_value = (0.80, 0.58, 0.48, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.35

        # Activate Random Walk Skin if available
        if hasattr(bsdf, 'subsurface_method'):
            try:
                bsdf.subsurface_method = 'RANDOM_WALK_SKIN'
            except Exception:
                bsdf.subsurface_method = 'RANDOM_WALK'

        if 'Subsurface Weight' in bsdf.inputs:
            bsdf.inputs['Subsurface Weight'].default_value = sss_weight
        elif 'Subsurface' in bsdf.inputs:
            bsdf.inputs['Subsurface'].default_value = sss_weight

        if 'Subsurface Radius' in bsdf.inputs:
            bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.05, 0.01)

        if 'Subsurface Scale' in bsdf.inputs:
            bsdf.inputs['Subsurface Scale'].default_value = sss_scale

        if 'Subsurface IOR' in bsdf.inputs:
            bsdf.inputs['Subsurface IOR'].default_value = 1.4

        if 'Subsurface Anisotropy' in bsdf.inputs:
            bsdf.inputs['Subsurface Anisotropy'].default_value = 0.80

    else:
        # Default clean neutral studio dielectric
        bsdf.inputs['Base Color'].default_value = (0.85, 0.85, 0.85, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.30

    links.new(bsdf.outputs['BSDF'], node_out.inputs['Surface'])
    return mat


def create_calibrated_sss_material(name="Skin_SSS_Calibrated", sss_scale=0.10, sss_weight=1.0):
    return create_pbr_material(material_type="skin", sss_scale=sss_scale, sss_weight=sss_weight, name=name)


def create_ground_receiver_plane(size=8.0, z_height=-0.5, name="Ground_Receiver_Plane", shadow_catcher=False):
    """
    Creates a horizontal receiver plane underneath the asset
    to capture realistic contact shadows, ambient occlusion, and indirect bounces.
    If shadow_catcher is True, enables Cycles is_shadow_catcher to isolate pure shadow matte.
    """
    # 1. Spawn plane mesh
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z_height))
    plane = bpy.context.active_object
    plane.name = name

    if shadow_catcher:
        plane.is_shadow_catcher = True
        return plane

    # 2. Create neutral dark matte receiver material
    mat = bpy.data.materials.new(name=f"{name}_Mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()

    # Output node
    node_out = nodes.new(type='ShaderNodeOutputMaterial')
    node_out.location = (300, 0)

    # Principled BSDF node
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    bsdf.location = (0, 0)

    # Neutral slate receiver with realistic contact shadow contrast
    bsdf.inputs['Base Color'].default_value = (0.25, 0.25, 0.25, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.55
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.20
    elif 'Specular' in bsdf.inputs:
        bsdf.inputs['Specular'].default_value = 0.20

    mat.node_tree.links.new(bsdf.outputs['BSDF'], node_out.inputs['Surface'])

    if plane.data.materials:
        plane.data.materials[0] = mat
    else:
        plane.data.materials.append(mat)

    return plane


def setup_scene(asset_path=None, material="auto", sss_scale=0.10, sss_weight=1.0, preserve_materials=True, shadow_catcher=False):
    """
    Cleans the default scene, creates camera and studio lights,
    and loads the 3D model (or generates a high-poly test bust).
    Automatically centers and standardizes mesh bounds and assigns calibrated SSS.
    If shadow_catcher is True, enables film transparency and ground shadow catcher.
    """
    # Delete default startup objects (Cube, default Light, default Camera)
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)

    if shadow_catcher:
        bpy.context.scene.render.film_transparent = True

    # Create Studio Lighting (Front Key/Fill + High-Intensity Ear Backlights for SSS)
    # 4-Point Diagonal Cross-Rim Lighting (Dominant key light for crisp contact shadows + rim SSS)
    # 1. Primary Dominant Key Light (Casts sharp, detailed contact shadows)
    key_r_data = bpy.data.lights.new(name="Key_Light_FR", type='POINT')
    key_r_data.energy = 320.0
    key_r_data.shadow_soft_size = 0.025  # Small physical radius for crisp contact shadow lines
    key_r_data.color = (1.0, 0.96, 0.92)
    key_r = bpy.data.objects.new(name="Key_Light_FR", object_data=key_r_data)
    key_r.location = (1.3, 1.2, 1.8)
    bpy.context.collection.objects.link(key_r)

    # 2. Front-Left Soft Ambient Fill (Softened to avoid washing out the primary contact shadow)
    fill_l_data = bpy.data.lights.new(name="Fill_Light_FL", type='POINT')
    fill_l_data.energy = 45.0
    fill_l_data.shadow_soft_size = 0.30
    fill_l_data.color = (1.0, 0.98, 0.95)  # Warm neutral fill (prevents blue bruising in concave crevices)
    fill_l = bpy.data.objects.new(name="Fill_Light_FL", object_data=fill_l_data)
    fill_l.location = (-1.5, 1.2, 0.8)
    bpy.context.collection.objects.link(fill_l)

    # 3. Back-Right Cross-Rim Light (for SSS translucency)
    rim_br_data = bpy.data.lights.new(name="Rim_Light_BR", type='POINT')
    rim_br_data.energy = 300.0
    rim_br_data.shadow_soft_size = 0.05
    rim_br_data.color = (1.0, 0.92, 0.82)
    rim_br = bpy.data.objects.new(name="Rim_Light_BR", object_data=rim_br_data)
    rim_br.location = (1.2, -1.2, 0.6)
    bpy.context.collection.objects.link(rim_br)

    # 4. Back-Left Cross-Rim Light (for SSS translucency)
    rim_bl_data = bpy.data.lights.new(name="Rim_Light_BL", type='POINT')
    rim_bl_data.energy = 300.0
    rim_bl_data.shadow_soft_size = 0.05
    rim_bl_data.color = (1.0, 0.92, 0.82)
    rim_bl = bpy.data.objects.new(name="Rim_Light_BL", object_data=rim_bl_data)
    rim_bl.location = (-1.2, -1.2, 0.6)
    bpy.context.collection.objects.link(rim_bl)

    # 5. Low ambient fill for clean shadow contrast & punchy studio lighting
    bpy.context.scene.world.use_nodes = True
    bg_node = bpy.context.scene.world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs['Color'].default_value = (0.02, 0.02, 0.02, 1.0)  # Neutral dark background
        bg_node.inputs['Strength'].default_value = 0.15

    # Load 3D Asset or generate test bust
    ground_z = -0.5
    if asset_path and os.path.exists(asset_path):
        ext = os.path.splitext(asset_path)[1].lower()
        if ext == '.obj':
            try:
                bpy.ops.wm.obj_import(filepath=asset_path)
            except AttributeError:
                bpy.ops.import_scene.obj(filepath=asset_path)
        elif ext in ['.glb', '.gltf']:
            bpy.ops.import_scene.gltf(filepath=asset_path)
        elif ext == '.fbx':
            bpy.ops.import_scene.fbx(filepath=asset_path)
        elif ext == '.ply':
            bpy.ops.wm.ply_import(filepath=asset_path)
        elif ext == '.stl':
            bpy.ops.wm.stl_import(filepath=asset_path)
            
        imported_objs = list(bpy.context.selected_objects)
        if not any(o.type == 'MESH' for o in imported_objs):
            imported_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']

        # 1. Unparent all imported objects keeping their world coordinates
        for o in imported_objs:
            if o.parent:
                mw = o.matrix_world.copy()
                o.parent = None
                o.matrix_world = mw

        # 2. Extract meshes & clean armatures/rigging
        mesh_objs = []
        for o in imported_objs:
            if o.type == 'MESH':
                for mod in list(o.modifiers):
                    if mod.type in ['ARMATURE', 'HOOK']:
                        o.modifiers.remove(mod)
                mesh_objs.append(o)
            else:
                bpy.data.objects.remove(o, do_unlink=True)

        if not mesh_objs:
            raise RuntimeError(f"No 3D mesh objects found in imported asset: {asset_path}")

        # 3. Join multi-part meshes if needed
        if len(mesh_objs) > 1:
            bpy.ops.object.select_all(action='DESELECT')
            for m in mesh_objs:
                m.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            bpy.ops.object.join()
            obj = bpy.context.active_object
        else:
            obj = mesh_objs[0]

        # 4. Bake transforms into raw geometry
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # 5. Direct vertex-level normalization & centering
        verts = [v.co for v in obj.data.vertices]
        if len(verts) > 0:
            min_x = min(v.x for v in verts)
            max_x = max(v.x for v in verts)
            min_y = min(v.y for v in verts)
            max_y = max(v.y for v in verts)
            min_z = min(v.z for v in verts)
            max_z = max(v.z for v in verts)

            cx = (min_x + max_x) / 2.0
            cy = (min_y + max_y) / 2.0
            cz = (min_z + max_z) / 2.0

            # Center at (0, 0, 0)
            for v in obj.data.vertices:
                v.co.x -= cx
                v.co.y -= cy
                v.co.z -= cz
            obj.data.update()

            # Standardize scale to ~0.70m so the full object fits inside the camera view
            max_dim = max(max_x - min_x, max_y - min_y, max_z - min_z)
            if max_dim > 1e-4:
                scale_fac = 0.70 / max_dim
                for v in obj.data.vertices:
                    v.co *= scale_fac
                obj.data.update()

            # Align base flush on ground (Z=0.0)
            new_min_z = min(v.co.z for v in obj.data.vertices)
            for v in obj.data.vertices:
                v.co.z -= new_min_z
            obj.data.update()

            final_zs = [v.co.z for v in obj.data.vertices]
            target_z = float((min(final_zs) + max(final_zs)) / 2.0)
            
            # Recalculate smooth shading
            bpy.ops.object.shade_smooth()
            if hasattr(obj.data, 'calc_normals'):
                try:
                    obj.data.calc_normals()
                except Exception:
                    pass

        ground_z = 0.0
    else:
        # Generate test bust (Suzanne monkey head with Subdivision Surface)
        bpy.ops.mesh.primitive_monkey_add(size=1.0, location=(0, 0, 0))
        obj = bpy.context.active_object
        obj.rotation_euler = (0.0, 0.0, math.radians(180))

        # Add Subdivision Surface modifier for smooth curved skin
        subdiv = obj.modifiers.new(name="Subsurf", type='SUBSURF')
        subdiv.levels = 2
        subdiv.render_levels = 2
        bpy.ops.object.shade_smooth()
        ground_z = -0.5
        target_z = 0.0

    # Assign material: preserve native PBR textures if available, otherwise assign requested PBR preset
    has_native_materials = (
        obj.data.materials 
        and len(obj.data.materials) > 0 
        and any(m is not None for m in obj.data.materials)
    )

    if material == "auto":
        if has_native_materials and preserve_materials:
            print(f"[glimpse Engine] Preserved native PBR materials: {[m.name for m in obj.data.materials if m]}")
        else:
            pbr_mat = create_pbr_material(material_type="ceramic")
            if obj.data.materials:
                for i in range(len(obj.data.materials)):
                    obj.data.materials[i] = pbr_mat
            else:
                obj.data.materials.append(pbr_mat)
            print("[glimpse Engine] Untextured mesh: assigned glazed ceramic PBR material.")
    else:
        # Explicit user-specified material override (ceramic, plaster, metal, skin)
        pbr_mat = create_pbr_material(material_type=material, sss_scale=sss_scale, sss_weight=sss_weight)
        if obj.data.materials:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = pbr_mat
        else:
            obj.data.materials.append(pbr_mat)
        print(f"[glimpse Engine] Assigned PBR material preset: {material}")

    # Spawn ground receiver plane under the object for contact shadows & AO
    create_ground_receiver_plane(size=8.0, z_height=ground_z, shadow_catcher=shadow_catcher)

    # Create virtual camera
    cam_data = bpy.data.cameras.new(name="glimpse_Camera")
    cam_data.lens = 50.0  # 50mm portrait lens
    cam_data.sensor_width = 36.0  # 35mm full frame sensor
    cam_obj = bpy.data.objects.new(name="glimpse_Camera", object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    return cam_obj, cam_data, target_z


def setup_compositor_nodes(output_dir):
    """
    Configures the Blender Compositor to export:
    - Normal Pass (Camera Space)
    - Depth Pass (Metric Z)
    """
    scene = bpy.context.scene
    view_layer = scene.view_layers["ViewLayer"]

    # Enable G-buffer passes in Cycles
    view_layer.use_pass_z = True
    view_layer.use_pass_normal = True

    # Support Blender 5.x compositing_node_group vs Blender 4.x scene.node_tree
    if hasattr(scene, "compositing_node_group"):
        if scene.compositing_node_group is None:
            scene.compositing_node_group = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
        tree = scene.compositing_node_group
    elif hasattr(scene, "node_tree") and scene.node_tree is not None:
        tree = scene.node_tree
    else:
        scene.use_nodes = True
        tree = scene.node_tree

    tree.nodes.clear()

    # Render Layers Input
    render_layers = tree.nodes.new(type='CompositorNodeRLayers')
    render_layers.location = (0, 0)

    # Create separate output directories for depth and normal
    depth_dir = str(Path(output_dir).resolve() / "depth")
    normal_dir = str(Path(output_dir).resolve() / "normal")
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(normal_dir, exist_ok=True)

    # 1. Depth Output Node
    depth_node = tree.nodes.new(type='CompositorNodeOutputFile')
    depth_node.location = (400, 100)

    # 2. Normal Output Node
    normal_node = tree.nodes.new(type='CompositorNodeOutputFile')
    normal_node.location = (400, -100)

    if hasattr(depth_node, "file_output_items"):
        # Blender 5.x API
        depth_node.directory = depth_dir
        depth_node.format.file_format = 'OPEN_EXR_MULTILAYER'
        depth_node.format.color_depth = '32'
        depth_node.file_output_items.clear()
        depth_node.file_output_items.new('RGBA', 'depth')
        tree.links.new(render_layers.outputs['Depth'], depth_node.inputs['depth'])

        normal_node.directory = normal_dir
        normal_node.format.file_format = 'OPEN_EXR_MULTILAYER'
        normal_node.format.color_depth = '32'
        normal_node.file_output_items.clear()
        normal_node.file_output_items.new('RGBA', 'normal')
        tree.links.new(render_layers.outputs['Normal'], normal_node.inputs['normal'])
    else:
        # Blender 4.x API fallback
        depth_node.base_path = depth_dir
        depth_node.format.file_format = 'OPEN_EXR'
        depth_node.format.color_depth = '32'
        depth_node.file_slots.clear()
        depth_node.file_slots.new("depth")
        tree.links.new(render_layers.outputs['Depth'], depth_node.inputs['depth'])

        normal_node.base_path = normal_dir
        normal_node.format.file_format = 'OPEN_EXR'
        normal_node.format.color_depth = '32'
        normal_node.file_slots.clear()
        normal_node.file_slots.new("normal")
        tree.links.new(render_layers.outputs['Normal'], normal_node.inputs['normal'])

    return depth_node, normal_node


def run_dataset_generation():
    """
    Main loop executing multi-view orbit rendering.
    """
    args = parse_args()
    print("=" * 65)
    print("glimpse: Automated Blender Dataset Engine")
    print("=" * 65)
    print(f"Output directory : {args.output_dir}")
    print(f"Ground Truth spp : {args.samples_gt}")
    print(f"Draft Input spp  : {args.samples_draft}")
    print(f"Resolution       : {args.resolution}x{args.resolution}")
    print("=" * 65)

    # Ensure output directories exist
    out_dir = Path(args.output_dir).resolve()
    gt_dir = out_dir / "ground_truth"
    draft_dir = out_dir / "draft"
    depth_dir = out_dir / "depth"
    normal_dir = out_dir / "normal"

    gt_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)

    # Parse multi-radii if specified
    radii_list = None
    if args.radii:
        radii_list = [float(r.strip()) for r in args.radii.split(",") if r.strip()]

    # Configure hardware & scene
    configure_optix_gpu()
    use_sc = args.shadow_catcher or args.dynamic_lighting
    cam_obj, cam_data, target_z = setup_scene(
        asset_path=args.asset_path,
        material=args.material,
        sss_scale=args.sss_scale,
        sss_weight=args.sss_weight,
        preserve_materials=args.preserve_materials,
        shadow_catcher=use_sc
    )
    depth_out_node, normal_out_node = setup_compositor_nodes(str(out_dir))

    # Retrieve key light object for dynamic relighting
    key_light = bpy.data.objects.get("Key_Light_FR")
    if key_light and hasattr(key_light.data, "energy"):
        key_light.data.energy = args.light_energy

    # Configure resolution
    scene = bpy.context.scene
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100

    # Calculate camera intrinsic field of view (FOV)
    fov_rad = cam_data.angle_x
    fx = (args.resolution / 2.0) / math.tan(fov_rad / 2.0)
    fy = fx
    cx = args.resolution / 2.0
    cy = args.resolution / 2.0

    target_pos = np.array([0.0, 0.0, target_z], dtype=np.float32)

    # Determine camera & light sampling parameters
    n_lights = max(1, args.n_lights_per_cam) if args.dynamic_lighting else 1
    if args.dynamic_lighting and args.num_views is not None:
        n_cam = max(1, args.num_views // n_lights)
        elev = 4 if n_cam <= 16 else 6
        n_az = max(1, n_cam // elev)
        n_el = elev
    else:
        n_az = args.n_azimuth
        n_el = args.n_elevation

    viewpoints = generate_hemisphere_orbit(
        radius=args.camera_radius,
        n_azimuth=n_az,
        n_elevation=n_el,
        radii=radii_list,
        target_pos=target_pos
    )
    print(f"\n[glimpse Engine] Generated {len(viewpoints)} camera views x {n_lights} light angles = {len(viewpoints)*n_lights} total frames.")
    if use_sc:
        print("[glimpse Engine] Cycles Shadow Catcher ACTIVE (tabletop is 100% transparent alpha shadow matte).")
    if args.dynamic_lighting:
        print(f"[glimpse Engine] Dynamic Key Light ACTIVE (Radius={args.light_radius}m, Power={args.light_energy}W).")

    metadata = {
        "camera_angle_x": fov_rad,
        "focal_length_x": fx,
        "focal_length_y": fy,
        "principal_point_x": cx,
        "principal_point_y": cy,
        "samples_ground_truth": args.samples_gt,
        "samples_draft": args.samples_draft,
        "dynamic_lighting": args.dynamic_lighting,
        "shadow_catcher": use_sc,
        "frames": []
    }

    # Pre-calculate diverse light angles
    if args.dynamic_lighting:
        light_azimuths = np.linspace(0.0, 360.0, n_lights, endpoint=False)
        base_elevations = [35.0, 60.0, 45.0, 75.0, 30.0, 55.0, 40.0, 70.0]
        light_elevations = [base_elevations[k % len(base_elevations)] for k in range(n_lights)]
    else:
        light_azimuths = [45.0]
        light_elevations = [55.0]

    total_frames = len(viewpoints) * n_lights
    frame_idx = 0

    # Main Rendering Loop (Camera views x Dynamic Light views)
    for cam_idx, vp in enumerate(viewpoints):
        mat4 = vp['transform_matrix']
        cam_obj.matrix_world = mathutils.Matrix(mat4)
        R_cam = np.array(cam_obj.matrix_world)[:3, :3]

        for l_idx in range(n_lights):
            frame_name = f"view_{frame_idx:03d}"
            l_az = float(light_azimuths[l_idx])
            l_el = float(light_elevations[l_idx])

            # Position dynamic key light if enabled
            if args.dynamic_lighting and key_light:
                light_cartesian = spherical_to_cartesian(args.light_radius, l_az, l_el)
                light_pos_world = light_cartesian + target_pos
                key_light.location = mathutils.Vector(light_pos_world)
            elif key_light:
                light_pos_world = np.array(key_light.location, dtype=np.float32)
            else:
                light_pos_world = np.array([1.3, 1.2, 1.8], dtype=np.float32)

            # Compute normalized light direction vectors (world & camera space)
            L_world = light_pos_world - target_pos
            norm_w = np.linalg.norm(L_world)
            L_world = L_world / norm_w if norm_w > 1e-6 else np.array([0.0, 0.0, 1.0])

            # Camera-space light direction: L_cam = R_cam.T @ L_world
            L_cam = R_cam.T @ L_world
            norm_c = np.linalg.norm(L_cam)
            L_cam = L_cam / norm_c if norm_c > 1e-6 else np.array([0.0, 0.0, 1.0])

            print(f"\nRendering [{frame_idx+1}/{total_frames}]: {frame_name} | Cam(Az:{vp['azimuth_deg']:.1f}°, El:{vp['elevation_deg']:.1f}°) | Light(Az:{l_az:.1f}°, El:{l_el:.1f}°)")

            if args.draft_only or args.samples_gt == 0:
                # FAST DRAFT-ONLY PASS: Renders 2-spp draft + depth + normals in a SINGLE pass (~30ms)
                scene.cycles.samples = args.samples_draft
                scene.cycles.use_denoising = False
                scene.render.filepath = str(draft_dir / f"{frame_name}.png")

                if hasattr(depth_out_node, "file_name"):
                    depth_out_node.file_name = frame_name
                    normal_out_node.file_name = frame_name
                else:
                    depth_out_node.file_slots[0].path = f"{frame_name}_"
                    normal_out_node.file_slots[0].path = f"{frame_name}_"

                depth_out_node.mute = False
                normal_out_node.mute = False
                bpy.ops.render.render(write_still=True)

                raw_depth = depth_dir / f"{frame_name}_0001.exr"
                clean_depth = depth_dir / f"{frame_name}.exr"
                if raw_depth.exists():
                    if clean_depth.exists():
                        clean_depth.unlink()
                    raw_depth.replace(clean_depth)

                raw_normal = normal_dir / f"{frame_name}_0001.exr"
                clean_normal = normal_dir / f"{frame_name}.exr"
                if raw_normal.exists():
                    if clean_normal.exists():
                        clean_normal.unlink()
                    raw_normal.replace(clean_normal)

                metadata["frames"].append({
                    "file_path_draft": f"draft/{frame_name}.png",
                    "file_path_depth": f"depth/{frame_name}.exr",
                    "file_path_normal": f"normal/{frame_name}.exr",
                    "transform_matrix": mat4.tolist(),
                    "azimuth_deg": float(vp['azimuth_deg']),
                    "elevation_deg": float(vp['elevation_deg']),
                    "radius": float(vp.get('radius', args.camera_radius)),
                    "light_azimuth_deg": l_az,
                    "light_elevation_deg": l_el,
                    "light_direction_world": L_world.tolist(),
                    "light_direction_cam": L_cam.tolist(),
                    "light_pos_world": light_pos_world.tolist()
                })
            else:
                # 2. Render Ground Truth (clean reference, e.g. 512 samples)
                scene.cycles.samples = args.samples_gt
                scene.cycles.use_denoising = True
                scene.render.filepath = str(gt_dir / f"{frame_name}.png")

                if hasattr(depth_out_node, "file_name"):
                    depth_out_node.file_name = frame_name
                    normal_out_node.file_name = frame_name
                else:
                    depth_out_node.file_slots[0].path = f"{frame_name}_"
                    normal_out_node.file_slots[0].path = f"{frame_name}_"

                depth_out_node.mute = False
                normal_out_node.mute = False
                bpy.ops.render.render(write_still=True)

                raw_depth = depth_dir / f"{frame_name}_0001.exr"
                clean_depth = depth_dir / f"{frame_name}.exr"
                if raw_depth.exists():
                    if clean_depth.exists():
                        clean_depth.unlink()
                    raw_depth.replace(clean_depth)

                raw_normal = normal_dir / f"{frame_name}_0001.exr"
                clean_normal = normal_dir / f"{frame_name}.exr"
                if raw_normal.exists():
                    if clean_normal.exists():
                        clean_normal.unlink()
                    raw_normal.replace(clean_normal)

                # 3. Render Draft Input (raw noisy Monte Carlo input, e.g. 2 samples)
                scene.cycles.samples = args.samples_draft
                scene.cycles.use_denoising = False
                scene.render.filepath = str(draft_dir / f"{frame_name}.png")
                depth_out_node.mute = True
                normal_out_node.mute = True
                bpy.ops.render.render(write_still=True)
                depth_out_node.mute = False
                normal_out_node.mute = False

                metadata["frames"].append({
                    "file_path_gt": f"ground_truth/{frame_name}.png",
                    "file_path_draft": f"draft/{frame_name}.png",
                    "file_path_depth": f"depth/{frame_name}.exr",
                    "file_path_normal": f"normal/{frame_name}.exr",
                    "transform_matrix": mat4.tolist(),
                    "azimuth_deg": float(vp['azimuth_deg']),
                    "elevation_deg": float(vp['elevation_deg']),
                    "radius": float(vp.get('radius', args.camera_radius)),
                    "light_azimuth_deg": l_az,
                    "light_elevation_deg": l_el,
                    "light_direction_world": L_world.tolist(),
                    "light_direction_cam": L_cam.tolist(),
                    "light_pos_world": light_pos_world.tolist()
                })

            frame_idx += 1

    # Save transforms.json
    transforms_path = out_dir / "transforms.json"
    with open(transforms_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[glimpse Engine] Dataset generation COMPLETE!")
    print(f"[glimpse Engine] Saved transforms metadata to: {transforms_path}")


if __name__ == "__main__":
    run_dataset_generation()
