"""
glimpse: High-Performance GPU Live Rasterizer
Rasterizes 3D PBR assets (.glb) in real-time (<1.5 ms) using ModernGL to generate
the 7-channel conditioning tensor [Draft RGB (3), Inverse Disparity (1), Camera-Space Normals (3)]
plus the camera-space light direction vector L_cam for live continuous neural rendering.
"""

import math
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import moderngl
import trimesh
from PIL import Image
import torch
import cv2


# Vertex Shader
VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_normal;
layout (location = 2) in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat3 u_normal_matrix;

out vec3 v_view_pos;
out vec3 v_view_normal;
out vec2 v_uv;

void main() {
    vec4 view_pos4 = u_view * u_model * vec4(in_position, 1.0);
    v_view_pos = view_pos4.xyz;
    v_view_normal = normalize(u_normal_matrix * in_normal);
    v_uv = in_uv;
    gl_Position = u_proj * view_pos4;
}
"""

# Shadow Vertex Shader (3D Planar Ground Projection onto Tabletop Z=0)
SHADOW_VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 in_position;

uniform mat4 u_shadow_model;
uniform mat4 u_view;
uniform mat4 u_proj;

void main() {
    vec4 world_pos = u_shadow_model * vec4(in_position, 1.0);
    // Lift slightly above Z=0 to prevent z-fighting with the ground plane
    world_pos.z += 0.001;
    gl_Position = u_proj * u_view * world_pos;
}
"""

# Shadow Fragment Shader (renders directly into the studio floor attachment)
SHADOW_FRAGMENT_SHADER = """
#version 330 core
layout (location = 0) out vec4 out_draft;
layout (location = 1) out vec4 out_depth;
layout (location = 2) out vec4 out_normal;

uniform float u_shadow_density;

void main() {
    // Studio floor is neutral 0.35 gray. Shadow darkens it down to ~0.08
    float dark_floor = 0.35 * (1.0 - u_shadow_density * 0.78);
    out_draft = vec4(dark_floor, dark_floor, dark_floor, 0.0); // alpha = 0.0 so object_mask remains 0 on floor
    out_depth = vec4(0.0);
    out_normal = vec4(0.0);
}
"""

# Fragment Shader (MRT: Physically-Based PBR Draft RGB, Metric Depth Z, Camera-Space Normals)
FRAGMENT_SHADER = """
#version 330 core

in vec3 v_view_pos;
in vec3 v_view_normal;
in vec2 v_uv;

uniform sampler2D u_texture;
uniform bool u_has_texture;
uniform sampler2D u_mr_texture;
uniform bool u_has_mr_texture;
uniform bool u_force_dielectric;
uniform vec3 u_base_color;
uniform vec3 u_light_dir_cam;

layout (location = 0) out vec4 out_draft;   // Draft RGB in [0, 1]
layout (location = 1) out vec4 out_depth;   // Metric positive Z depth
layout (location = 2) out vec4 out_normal;  // Camera-space normals in [-1, 1]

// Analytical Studio Environment Reflection (Simulates 4-Point Studio Lighting + Ceiling Softboxes)
vec3 sample_studio_env(vec3 R, float roughness) {
    // Upper studio hemisphere gradient
    float sky = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(vec3(0.08, 0.09, 0.11), vec3(0.45, 0.48, 0.55), sky);

    // Overhead rectangular softbox light reflection
    float top_softbox = smoothstep(0.70, 0.98, R.y) * 1.8;

    // Front-diagonal studio key softbox reflection
    vec3 key_softbox_dir = normalize(vec3(0.4, 0.6, 0.7));
    float key_softbox = pow(max(dot(R, key_softbox_dir), 0.0), mix(64.0, 4.0, roughness)) * 2.2;

    // Lateral studio fill softbox
    vec3 fill_softbox_dir = normalize(vec3(-0.6, 0.3, 0.6));
    float fill_softbox = pow(max(dot(R, fill_softbox_dir), 0.0), mix(48.0, 3.0, roughness)) * 1.1;

    // Dual rear rim highlights (calibrated from dataset_engine.py SSS rim lights)
    vec3 rim_r_dir = normalize(vec3(0.6, -0.6, 0.3));
    vec3 rim_l_dir = normalize(vec3(-0.6, -0.6, 0.3));
    float rim_r = pow(max(dot(R, rim_r_dir), 0.0), mix(32.0, 2.0, roughness)) * 1.2;
    float rim_l = pow(max(dot(R, rim_l_dir), 0.0), mix(32.0, 2.0, roughness)) * 1.2;

    vec3 env = ambient + vec3(1.0, 0.98, 0.92) * (key_softbox + top_softbox) + vec3(0.85, 0.92, 1.0) * fill_softbox + vec3(1.0, 0.92, 0.82) * (rim_r + rim_l);
    return env;
}

void main() {
    vec3 base = u_has_texture ? texture(u_texture, v_uv).rgb : u_base_color;
    vec3 N = normalize(v_view_normal);
    vec3 L = normalize(u_light_dir_cam);
    vec3 V = normalize(-v_view_pos);
    vec3 H = normalize(L + V);

    float roughness = 0.45;
    float metallic = 0.0;
    if (u_has_mr_texture && !u_force_dielectric) {
        vec3 mr = texture(u_mr_texture, v_uv).rgb;
        roughness = clamp(mr.g, 0.04, 1.0);
        metallic = clamp(mr.b, 0.0, 1.0);
    }

    // Dielectrics have F0 = 0.04 (glass, plastic, skin). Metals have F0 = base color
    vec3 F0 = mix(vec3(0.04), base, metallic);
    vec3 diffuse_color = base * (1.0 - metallic);

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    // 1. Direct Lighting (Cook-Torrance GGX)
    float alpha_r = roughness * roughness;
    float a2 = max(alpha_r * alpha_r, 1e-4);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    float D = a2 / (3.14159265 * denom * denom + 1e-7);

    // Fresnel Schlick (Direct)
    vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);

    // Smith Geometric Shadowing
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float G = (NdotL / (NdotL * (1.0 - k) + k)) * (NdotV / (NdotV * (1.0 - k) + k));

    // Direct Specular
    vec3 spec_direct = (D * F * G) / max(4.0 * NdotV * NdotL, 0.05);

    // Direct Key Light Contribution
    vec3 direct_key = (diffuse_color * (vec3(1.0) - F) + spec_direct) * NdotL * 1.5;

    // 2. Studio Secondary Lighting (Opposing Fill + Back Rim Lights)
    vec3 L_fill = normalize(vec3(-0.6, 0.4, 0.6));
    float NdotFill = max(dot(N, L_fill), 0.0);
    vec3 direct_fill = diffuse_color * NdotFill * 0.35 * vec3(0.85, 0.92, 1.0);

    vec3 L_rim = normalize(vec3(0.0, -0.8, 0.4));
    float NdotRim = max(dot(N, L_rim), 0.0);
    vec3 direct_rim = diffuse_color * NdotRim * 0.45 * vec3(1.0, 0.94, 0.88);

    // 3. Image-Based Studio Environment Reflection (IBL)
    vec3 R = reflect(-V, N);
    vec3 env_radiance = sample_studio_env(R, roughness);
    // Environment Fresnel with roughness attenuation
    vec3 F_env = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
    vec3 env_specular = env_radiance * F_env * (1.0 - roughness * 0.6);

    // Ambient diffuse irradiance
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 diffuse_ambient = diffuse_color * (vec3(1.0) - F0) * mix(0.12, 0.22, hemi);

    // Total Draft Color
    vec3 draft_color = direct_key + direct_fill + direct_rim + diffuse_ambient + env_specular * 0.75;
    draft_color = clamp(draft_color, 0.0, 1.0);

    out_draft = vec4(draft_color, 1.0);
    out_depth = vec4(-v_view_pos.z, 0.0, 0.0, 1.0);
    out_normal = vec4(N, 1.0);
}
"""


class LiveRasterizer:
    """
    Headless GPU rasterizer producing live G-buffer conditioning streams for glimpse.
    """

    def __init__(self, resolution: int = 512, fov_rad: float = 0.6911):
        self.resolution = resolution
        self.fov_rad = fov_rad

        # 1. Initialize ModernGL Context
        self.ctx = moderngl.create_context(standalone=True)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        # 2. Compile Shader Programs
        self.program = self.ctx.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER
        )
        self.shadow_program = self.ctx.program(
            vertex_shader=SHADOW_VERTEX_SHADER,
            fragment_shader=SHADOW_FRAGMENT_SHADER
        )

        # 3. Create Multi-Render-Target (MRT) Framebuffer
        self.tex_draft = self.ctx.texture((resolution, resolution), 4, dtype="f4")
        self.tex_depth = self.ctx.texture((resolution, resolution), 4, dtype="f4")
        self.tex_normal = self.ctx.texture((resolution, resolution), 4, dtype="f4")
        self.depth_rb = self.ctx.depth_renderbuffer((resolution, resolution))

        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.tex_draft, self.tex_depth, self.tex_normal],
            depth_attachment=self.depth_rb
        )

        # 4. Projection Matrix (OpenGL Standard)
        near = 0.1
        far = 50.0
        f = 1.0 / math.tan(self.fov_rad / 2.0)
        proj = np.array([
            [f, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far), (2.0 * far * near) / (near - far)],
            [0.0, 0.0, -1.0, 0.0]
        ], dtype=np.float32)
        self.proj_bytes = proj.T.tobytes()

        # Mesh data storage
        self.vaos = []
        self.shadow_vaos = []
        self.textures = []
        self.mr_textures = []
        self.current_mesh_path = None
        self.model_scale = 1.0
        self.model_offset = np.zeros(3, dtype=np.float32)

    def load_asset(self, glb_path: str):
        """Loads a 3D asset from a .glb file and creates GPU buffers."""
        path = Path(glb_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Asset file not found: {path}")

        # Clean existing buffers
        for vao in self.vaos:
            vao.release()
        for s_vao in self.shadow_vaos:
            s_vao.release()
        for tex in self.textures:
            if tex is not None:
                tex.release()
        for tex in self.mr_textures:
            if tex is not None:
                tex.release()
        self.vaos.clear()
        self.shadow_vaos.clear()
        self.textures.clear()
        self.mr_textures.clear()

        scene = trimesh.load(str(path))
        if isinstance(scene, trimesh.Trimesh):
            geoms = [scene]
        elif hasattr(scene, 'dump'):
            geoms = list(scene.dump())
        elif hasattr(scene, 'geometry'):
            geoms = list(scene.geometry.values())
        else:
            raise ValueError(f"Unsupported geometry type: {type(scene)}")

        # Convert standard GLTF coordinate system (Y-up) to Blender/World coordinate system (Z-up)
        R_rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
        for g in geoms:
            if hasattr(g, 'apply_transform'):
                g.apply_transform(R_rot)

        # Compute bounding box and normalization scale across all geometries
        all_verts = np.concatenate([g.vertices for g in geoms if hasattr(g, 'vertices') and len(g.vertices) > 0], axis=0)
        min_b = all_verts.min(axis=0)
        max_b = all_verts.max(axis=0)
        center = (min_b + max_b) * 0.5
        max_dim = (max_b - min_b).max()
        if max_dim < 1e-4:
            max_dim = 1.0

        # Exact standardization matching dataset_engine.py (0.70m scale)
        self.model_scale = 0.70 / max_dim
        self.model_offset = -center * self.model_scale
        # Sit flush on table z = 0.0
        new_min_z = (min_b[2] - center[2]) * self.model_scale
        self.model_offset[2] -= new_min_z
        # Camera look-at target height (vertical center of object)
        height = (max_b[2] - min_b[2]) * self.model_scale
        self.target_z = float(height * 0.5)

        for geom in geoms:
            if not hasattr(geom, 'vertices') or len(geom.vertices) == 0:
                continue

            vertices = geom.vertices.astype(np.float32)
            normals = geom.vertex_normals.astype(np.float32) if hasattr(geom, 'vertex_normals') else np.zeros_like(vertices)
            
            if hasattr(geom.visual, 'uv') and geom.visual.uv is not None and len(geom.visual.uv) == len(vertices):
                uvs = geom.visual.uv.astype(np.float32)
            else:
                uvs = np.zeros((len(vertices), 2), dtype=np.float32)

            faces = geom.faces.astype(np.int32)

            # Interleave vertex data: [x, y, z, nx, ny, nz, u, v]
            vbo_data = np.zeros((len(vertices), 8), dtype=np.float32)
            vbo_data[:, :3] = vertices
            vbo_data[:, 3:6] = normals
            vbo_data[:, 6:8] = uvs

            vbo = self.ctx.buffer(vbo_data.tobytes())
            ibo = self.ctx.buffer(faces.tobytes())

            vao = self.ctx.vertex_array(
                self.program,
                [
                    (vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")
                ],
                index_buffer=ibo
            )
            self.vaos.append(vao)

            shadow_vao = self.ctx.vertex_array(
                self.shadow_program,
                [
                    (vbo, "3f 20x", "in_position")
                ],
                index_buffer=ibo
            )
            self.shadow_vaos.append(shadow_vao)

            # Texture extraction
            tex = None
            mr_tex = None
            if hasattr(geom.visual, 'material'):
                mat = geom.visual.material
                img = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
                if img is not None:
                    if not isinstance(img, Image.Image):
                        img = Image.fromarray(img)
                    img = img.convert("RGB")
                    img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    tex = self.ctx.texture(img.size, 3, img.tobytes())
                    tex.build_mipmaps()

                mr_img = getattr(mat, 'metallicRoughnessTexture', None)
                if mr_img is not None:
                    if not isinstance(mr_img, Image.Image):
                        mr_img = Image.fromarray(mr_img)
                    mr_img = mr_img.convert("RGB")
                    mr_img = mr_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    mr_tex = self.ctx.texture(mr_img.size, 3, mr_img.tobytes())
                    mr_tex.build_mipmaps()

            self.textures.append(tex)
            self.mr_textures.append(mr_tex)

        self.is_dielectric = any(k in path.name.lower() for k in ['hand', 'dog', 'shiba'])
        self.current_mesh_path = str(path)
        print(f"[LiveRasterizer] Loaded '{path.name}' with {len(self.vaos)} submeshes (Dielectric override: {self.is_dielectric}).")

    def render_stream(
        self,
        cam_azimuth_deg: float,
        cam_elevation_deg: float,
        cam_radius: float = 1.70,
        light_azimuth_deg: float = 45.0,
        light_elevation_deg: float = 55.0
    ) -> Dict[str, Any]:
        """
        Renders the active 3D model for arbitrary camera and light angles in <1.5 ms.
        
        Returns:
            Dictionary containing:
                "input": (7, H, W) float32 PyTorch tensor [Draft(3), Disparity(1), Normals(3)]
                "light_dir_cam": (3,) float32 PyTorch tensor
                "c2w_matrix": (4, 4) float32 PyTorch tensor
        """
        if not self.vaos:
            raise RuntimeError("No asset loaded. Call load_asset() first.")

        # 1. Camera Spherical to Cartesian (targeting center of object at target_z)
        az_rad = math.radians(cam_azimuth_deg)
        el_rad = math.radians(cam_elevation_deg)
        target_z = getattr(self, "target_z", 0.35)
        cx = cam_radius * math.cos(el_rad) * math.sin(az_rad)
        cy = cam_radius * math.cos(el_rad) * math.cos(az_rad)
        cz = target_z + cam_radius * math.sin(el_rad)
        cam_pos = np.array([cx, cy, cz], dtype=np.float32)
        target_pos = np.array([0.0, 0.0, target_z], dtype=np.float32)

        # 2. Look-At Matrix (Target at object center)
        forward = target_pos - cam_pos
        f_norm = np.linalg.norm(forward)
        forward = forward / (f_norm + 1e-8)

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        r_norm = np.linalg.norm(right)
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / r_norm

        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        # Camera rotation matrix R (columns are right, up, -forward)
        R_cam = np.column_stack([right, up, -forward]).astype(np.float32)

        # View Matrix V = [R^T, -R^T * pos]
        view_rot = R_cam.T
        view_trans = -view_rot @ cam_pos
        view_mat = np.eye(4, dtype=np.float32)
        view_mat[:3, :3] = view_rot
        view_mat[:3, 3] = view_trans

        # Camera-to-World 4x4 matrix
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R_cam
        c2w[:3, 3] = cam_pos

        # 3. Dynamic Light Vector (World Space and Camera Space)
        l_az_rad = math.radians(light_azimuth_deg)
        l_el_rad = math.radians(max(10.0, light_elevation_deg))
        lx = math.cos(l_el_rad) * math.sin(l_az_rad)
        ly = math.cos(l_el_rad) * math.cos(l_az_rad)
        lz = math.sin(l_el_rad)
        L_world = np.array([lx, ly, lz], dtype=np.float32)
        L_world = L_world / np.linalg.norm(L_world)

        L_cam = R_cam.T @ L_world
        L_cam = L_cam / (np.linalg.norm(L_cam) + 1e-8)

        # 4. Model Matrix (Centering and Normalizing)
        model_mat = np.eye(4, dtype=np.float32)
        model_mat[0, 0] = self.model_scale
        model_mat[1, 1] = self.model_scale
        model_mat[2, 2] = self.model_scale
        model_mat[:3, 3] = self.model_offset

        # 5. 3D Planar Ground Shadow Matrix onto Tabletop Z=0
        # Projects vertices along -L_world onto world table Z=0
        M_proj_shadow = np.eye(4, dtype=np.float32)
        M_proj_shadow[0, 2] = -L_world[0] / max(L_world[2], 0.15)
        M_proj_shadow[1, 2] = -L_world[1] / max(L_world[2], 0.15)
        M_proj_shadow[2, 2] = 0.0
        shadow_model_mat = M_proj_shadow @ model_mat

        # Normal Matrix: inverse transpose of upper-left 3x3 of (view * model)
        vm = view_mat @ model_mat
        normal_mat = np.linalg.inv(vm[:3, :3]).T

        # 6. Bind FBO and Pass Uniforms
        self.fbo.use()
        # Clear Draft to neutral studio floor 0.35, Depth to 1.0, Normals to 0
        self.ctx.clear(0.35, 0.35, 0.35, 0.0, depth=1.0)

        # Pass A: 3D Planar Ground Shadow Pass (Renders flattened shadow onto Z=0)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.depth_mask = False
        self.shadow_program["u_proj"].write(self.proj_bytes)
        self.shadow_program["u_view"].write(view_mat.T.tobytes())
        self.shadow_program["u_shadow_model"].write(shadow_model_mat.T.tobytes())
        self.shadow_program["u_shadow_density"].value = 0.85
        for s_vao in self.shadow_vaos:
            s_vao.render()
        self.ctx.depth_mask = True
        self.ctx.enable(moderngl.CULL_FACE)

        # Pass B: Object Geometry PBR Pass
        self.program["u_proj"].write(self.proj_bytes)
        self.program["u_view"].write(view_mat.T.tobytes())
        self.program["u_model"].write(model_mat.T.tobytes())
        self.program["u_normal_matrix"].write(normal_mat.T.tobytes())
        self.program["u_light_dir_cam"].value = tuple(L_cam.tolist())
        self.program["u_force_dielectric"].value = self.is_dielectric

        for i, vao in enumerate(self.vaos):
            tex = self.textures[i]
            mr_tex = self.mr_textures[i] if i < len(self.mr_textures) else None
            if tex is not None:
                tex.use(location=0)
                self.program["u_texture"].value = 0
                self.program["u_has_texture"].value = True
            else:
                self.program["u_has_texture"].value = False
                self.program["u_base_color"].value = (0.75, 0.75, 0.75)

            if mr_tex is not None and not self.is_dielectric:
                mr_tex.use(location=1)
                self.program["u_mr_texture"].value = 1
                self.program["u_has_mr_texture"].value = True
            else:
                self.program["u_has_mr_texture"].value = False
                self.program["u_base_color"].value = (0.75, 0.75, 0.75)

            vao.render()

        # 7. Read Attachments directly into Tensors
        # Attachment 0: Draft RGB and Alpha mask
        raw_draft = np.frombuffer(self.tex_draft.read(), dtype=np.float32).reshape(self.resolution, self.resolution, 4)
        draft_rgba = np.flipud(raw_draft).copy()
        draft_rgb = draft_rgba[:, :, :3]
        alpha = draft_rgba[:, :, 3]  # 1.0 on model geometry, 0.0 on background / shadow

        # Attachment 1: Metric Depth Z
        raw_depth = np.frombuffer(self.tex_depth.read(), dtype=np.float32).reshape(self.resolution, self.resolution, 4)
        depth_z = np.flipud(raw_depth[:, :, 0]).copy()

        # Attachment 2: Camera Normals
        raw_normal = np.frombuffer(self.tex_normal.read(), dtype=np.float32).reshape(self.resolution, self.resolution, 4)
        normals = np.flipud(raw_normal[:, :, :3]).copy()

        # 8. Compute Object Silhouette & 3D Ground Shadow & Inverse Disparity
        object_mask = (alpha > 0.5)

        disparity = np.zeros_like(depth_z, dtype=np.float32)
        if object_mask.any():
            disparity[object_mask] = 1.0 / np.clip(depth_z[object_mask], 0.1, 40.0)
            max_d = disparity[object_mask].max()
            if max_d > 0:
                disparity[object_mask] /= max_d

        # Background: disparity is strictly 0.0, normals are strictly 0.0
        normals[~object_mask] = 0.0

        # Extract 3D perspective shadow matte directly from ground plane darkening
        floor_dark = np.clip((0.35 - draft_rgb.mean(axis=-1)) / 0.35, 0.0, 1.0) * (~object_mask)
        shadow_matte = cv2.GaussianBlur(floor_dark, (17, 17), 3.5)
        shadow_matte = np.clip(shadow_matte * 1.25, 0.0, 0.88)

        # Assemble 7-Channel Conditioning: [Draft RGB (3), Disparity (1), Normals (3)]
        draft_tensor = torch.from_numpy(draft_rgb).permute(2, 0, 1)          # (3, H, W)
        disparity_tensor = torch.from_numpy(disparity).unsqueeze(0)           # (1, H, W)
        normals_tensor = torch.from_numpy(normals).permute(2, 0, 1)          # (3, H, W)

        conditioning_tensor = torch.cat([draft_tensor, disparity_tensor, normals_tensor], dim=0) # (7, H, W)
        light_tensor = torch.tensor(L_cam, dtype=torch.float32)              # (3,)
        c2w_tensor = torch.from_numpy(c2w)                                   # (4, 4)

        return {
            "input": conditioning_tensor,
            "light_dir_cam": light_tensor,
            "c2w_matrix": c2w_tensor,
            "object_mask": object_mask.astype(np.float32),
            "shadow_matte": shadow_matte.astype(np.float32),
            "draft_rgb_np": draft_rgb,
            "disparity_np": disparity,
            "normals_np": normals
        }

