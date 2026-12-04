"""Edge-aware 2.5D/3D PBR Mesh Reconstruction from RGB + Depth + Ternary Mask.

Features:
- Camera-space perspective unprojection with configurable FOV and depth scale
- Balanced-ternary discontinuity culling (via ``ternary_ai.ternary_core.depth_mask``)
  to eliminate stretched "rubber-sheet" triangles across foreground/background cliffs
- Optional foreground alpha mask culling
- Fast vectorized Laplacian surface smoothing and smooth area-weighted vertex normals
- Analytical tangent-space PBR normal map, ambient occlusion, and roughness synthesis
- Multi-format export: embedded-texture glTF 2.0 binary (``.glb``), Wavefront
  ``.obj`` + ``.mtl`` + textures, vertex-colored ``.ply``, and diagnostic PNGs
- Optional ``open3d`` Screened Poisson surface reconstruction when installed
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ternary_ai.ai.depth_gpu import normalize_depth, to_rgb_uint8
from ternary_ai.ai.depth_onnx import _resize_depth, _resize_rgb
from ternary_ai.ternary_core.depth_mask import (
    compute_ternary_discontinuity_mask,
    mask_to_rgb,
)

logger = logging.getLogger(__name__)


@dataclass
class MeshBuildResult:
    """Metadata and output paths produced by :meth:`MeshBuilder.build`."""

    job_id: str
    vertex_count: int
    face_count: int
    culled_faces: int
    discontinuity_ratio: float
    bounds_min: list[float]
    bounds_max: list[float]
    build_ms: float
    reconstructed_with: str = "edge-aware-grid"
    files: dict[str, str] = field(default_factory=dict)
    filenames: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    try:
        import cv2

        ksize = max(3, int(round(sigma * 4.0)) | 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (ksize, ksize), sigmaX=sigma)
    except ImportError:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    """Render a normalized ``[0, 1]`` depth map to a crisp RGB Inferno colormap."""
    d_u8 = np.clip(normalize_depth(depth) * 255.0, 0, 255).astype(np.uint8)
    try:
        import cv2

        bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except ImportError:
        # Perceptually ordered fallback Inferno-like LUT
        t = d_u8.astype(np.float32) / 255.0
        r = np.clip(255.0 * (1.8 * t - 0.15) ** 1.15, 0, 255)
        g = np.clip(255.0 * (np.maximum(0.0, t - 0.25) / 0.75) ** 1.6, 0, 255)
        b = np.clip(255.0 * np.sin(np.pi * np.clip(t * 1.15, 0.0, 1.0)) * 0.75 + 255.0 * (t ** 4) * 0.6, 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)


def compute_pbr_maps(
    rgb: np.ndarray,
    depth: np.ndarray,
    *,
    normal_strength: float = 3.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize analytical tangent-space normal, ambient occlusion, and roughness maps.

    Returns ``(normal_rgb, ao_u8, roughness_u8)`` matching ``rgb`` dimensions.
    """
    depth_f = normalize_depth(depth)
    smooth_d = _blur_2d(depth_f, sigma=1.1)

    # Tangent-space gradients (+X right, +Y up, +Z out toward viewer)
    # Since depth=1 is closer (+Z), increasing depth to the right means surface slopes toward -X
    dz_dy, dz_dx = np.gradient(smooth_d)
    nx = -dz_dx * normal_strength * (depth_f.shape[1] / 128.0)
    ny = dz_dy * normal_strength * (depth_f.shape[0] / 128.0)
    nz = np.ones_like(smooth_d, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm
    ny /= norm
    nz /= norm

    normal_rgb = np.stack(
        [
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Multi-scale screen-space ambient occlusion from depth concavity
    local_mean = 0.55 * _blur_2d(depth_f, sigma=3.0) + 0.45 * _blur_2d(depth_f, sigma=9.0)
    cavity = np.clip(local_mean - depth_f, 0.0, 1.0)
    ao = np.clip(1.0 - cavity * 3.8, 0.25, 1.0)
    ao_u8 = np.clip(ao * 255.0, 0, 255).astype(np.uint8)

    # Roughness from local luminance micro-contrast (smooth areas slightly glossier)
    lum = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    ) / 255.0
    lum_blur = _blur_2d(lum, sigma=2.0)
    detail = np.abs(lum - lum_blur)
    rough = np.clip(0.58 + detail * 2.2, 0.35, 0.96)
    rough_u8 = np.clip(rough * 255.0, 0, 255).astype(np.uint8)

    return normal_rgb, ao_u8, rough_u8


def _laplacian_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 2,
    lamb: float = 0.35,
) -> np.ndarray:
    """Fast vectorized Laplacian smoothing preserving mesh silhouette stability."""
    if iterations <= 0 or len(vertices) == 0 or len(faces) == 0:
        return vertices

    verts = vertices.astype(np.float32, copy=True)
    n_verts = len(verts)

    # Build undirected edge arrays from triangles
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])

    counts = np.bincount(src, minlength=n_verts).astype(np.float32)
    valid = counts > 0
    inv_counts = np.zeros(n_verts, dtype=np.float32)
    inv_counts[valid] = 1.0 / counts[valid]

    for _ in range(iterations):
        accum = np.zeros_like(verts)
        np.add.at(accum, src, verts[dst])
        avg = accum * inv_counts[:, None]
        # Taubin-like gentle smoothing focused strongly on Z while keeping X/Y crisp
        delta = avg - verts
        verts[valid, 0] += delta[valid, 0] * (lamb * 0.35)
        verts[valid, 1] += delta[valid, 1] * (lamb * 0.35)
        verts[valid, 2] += delta[valid, 2] * lamb

    return verts


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted unit vertex normals."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    if len(faces) == 0:
        normals[:, 2] = 1.0
        return normals

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    good = lengths[:, 0] > 1e-8
    normals[good] /= lengths[good]
    normals[~good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def _write_obj_and_mtl(
    obj_path: Path,
    mtl_path: Path,
    vertices: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    albedo_filename: str,
    normal_filename: str,
) -> None:
    """Write a clean Wavefront OBJ + MTL pair referencing albedo & normal maps."""
    mtl_text = (
        "# TernaryUnityAI v2 PBR Material\n"
        "newmtl ternary_pbr\n"
        "Ka 0.08 0.08 0.08\n"
        "Kd 1.00 1.00 1.00\n"
        "Ks 0.15 0.15 0.15\n"
        "Ns 48.0\n"
        "d 1.0\n"
        "illum 2\n"
        f"map_Kd {albedo_filename}\n"
        f"norm {normal_filename}\n"
        f"map_Bump {normal_filename}\n"
    )
    mtl_path.write_text(mtl_text, encoding="utf-8")

    lines: list[str] = [
        "# TernaryUnityAI v2 Edge-Aware Reconstructed Mesh",
        f"mtllib {mtl_path.name}",
        "o TernaryMesh",
        "usemtl ternary_pbr",
    ]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
    lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in uvs)
    lines.extend(f"vn {nx:.6f} {ny:.6f} {nz:.6f}" for nx, ny, nz in normals)
    faces_1 = faces + 1
    lines.extend(
        f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}"
        for a, b, c in faces_1
    )
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _try_open3d_poisson(
    vertices: np.ndarray,
    normals: np.ndarray,
    colors_rgb: np.ndarray,
    depth_octree: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Optionally run Open3D Screened Poisson reconstruction if open3d is installed."""
    try:
        import open3d as o3d  # type: ignore[import-untyped]
    except ImportError:
        return None

    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices.astype(np.float64))
        pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(colors_rgb.astype(np.float64) / 255.0)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.2)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth_octree
        )
        densities_np = np.asarray(densities)
        if densities_np.size > 0:
            threshold = float(np.quantile(densities_np, 0.04))
            mesh.remove_vertices_by_mask(densities_np < threshold)
        mesh.compute_vertex_normals()

        out_verts = np.asarray(mesh.vertices, dtype=np.float32)
        out_faces = np.asarray(mesh.triangles, dtype=np.int32)
        out_colors = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        if len(out_verts) == 0 or len(out_faces) == 0:
            return None
        return out_verts, out_faces, out_colors
    except Exception as exc:  # noqa: BLE001
        logger.warning("Open3D Poisson reconstruction failed (%s); falling back to grid mesh.", exc)
        return None


class MeshBuilder:
    """Builds textured, edge-aware PBR 3D meshes and preview maps from RGB + Depth."""

    def build(
        self,
        rgb: np.ndarray | Image.Image,
        depth: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        depth_scale: float = 1.5,
        fov_deg: float = 55.0,
        max_grid: int = 256,
        discontinuity_threshold: float = 0.08,
        smooth_iters: int = 2,
        output_dir: Path | str,
        job_id: str,
        export_formats: Sequence[str] = ("glb", "obj", "ply"),
        use_open3d_poisson: bool = False,
    ) -> MeshBuildResult:
        """Reconstruct a 3D PBR mesh and write artifacts to ``output_dir``."""
        import trimesh
        from trimesh.visual import ColorVisuals, TextureVisuals
        from trimesh.visual.material import PBRMaterial

        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        rgb_u8 = to_rgb_uint8(rgb)
        orig_h, orig_w = rgb_u8.shape[:2]

        depth_f = normalize_depth(depth)
        if depth_f.shape != (orig_h, orig_w):
            depth_f = normalize_depth(_resize_depth(depth_f, orig_w, orig_h))

        mask_f: np.ndarray | None = None
        if mask is not None:
            m = np.asarray(mask, dtype=np.float32)
            if m.ndim == 3:
                m = m[:, :, 0]
            if m.shape != (orig_h, orig_w):
                m = _resize_depth(m, orig_w, orig_h)
            mask_f = np.clip(m, 0.0, 1.0)

        # 1. Full-resolution diagnostic & PBR textures
        ternary_mask_full = compute_ternary_discontinuity_mask(
            depth_f, threshold=discontinuity_threshold
        )
        ternary_rgb = mask_to_rgb(ternary_mask_full)
        discontinuity_ratio = float(np.mean(ternary_mask_full != 0))

        depth_color_rgb = depth_to_colormap(depth_f)
        normal_rgb, ao_u8, rough_u8 = compute_pbr_maps(rgb_u8, depth_f)

        # Pack glTF 2.0 MetallicRoughness map: R=AO, G=Roughness, B=Metallic
        metallic_u8 = np.full_like(rough_u8, 14, dtype=np.uint8)
        mr_rgb = np.stack([ao_u8, rough_u8, metallic_u8], axis=-1)

        # Prepare albedo (preserve alpha matte if provided)
        if mask_f is not None:
            alpha_u8 = np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)
            albedo_img = Image.fromarray(
                np.concatenate([rgb_u8, alpha_u8[:, :, None]], axis=-1), mode="RGBA"
            )
        else:
            albedo_img = Image.fromarray(rgb_u8, mode="RGB")

        normal_img = Image.fromarray(normal_rgb, mode="RGB")
        mr_img = Image.fromarray(mr_rgb, mode="RGB")
        ao_img = Image.fromarray(ao_u8, mode="L")
        rough_img = Image.fromarray(rough_u8, mode="L")
        depth_color_img = Image.fromarray(depth_color_rgb, mode="RGB")
        ternary_img = Image.fromarray(ternary_rgb, mode="RGB")

        # Save preview / texture PNGs
        files: dict[str, str] = {}
        filenames: dict[str, str] = {}

        def _save_png(key: str, img: Image.Image, fname: str) -> Path:
            p = out_dir / fname
            img.save(p, format="PNG", optimize=False)
            files[key] = str(p)
            filenames[key] = fname
            return p

        _save_png("albedo", albedo_img, "albedo.png")
        _save_png("depth_colormap", depth_color_img, "depth_colormap.png")
        _save_png("normal_map", normal_img, "normal_map.png")
        _save_png("ternary_mask", ternary_img, "ternary_mask.png")
        _save_png("ao_map", ao_img, "ao_map.png")
        _save_png("roughness_map", rough_img, "roughness_map.png")

        # 2. Subsample to reconstruction grid
        max_dim = max(orig_h, orig_w)
        scale = min(1.0, float(max(8, max_grid)) / float(max_dim))
        gw = max(8, int(round(orig_w * scale)))
        gh = max(8, int(round(orig_h * scale)))

        rgb_grid = _resize_rgb(rgb_u8, gw, gh) if (gh, gw) != (orig_h, orig_w) else rgb_u8
        depth_grid = (
            normalize_depth(_resize_depth(depth_f, gw, gh))
            if (gh, gw) != (orig_h, orig_w)
            else depth_f
        )
        mask_grid = (
            np.clip(_resize_depth(mask_f, gw, gh), 0.0, 1.0)
            if mask_f is not None and (gh, gw) != (orig_h, orig_w)
            else mask_f
        )

        # Compute ternary discontinuity mask directly on the mesh grid
        ternary_grid = compute_ternary_discontinuity_mask(
            depth_grid, threshold=discontinuity_threshold
        )

        # 3. Camera-space perspective unprojection (+X right, +Y up, +Z toward viewer)
        fov_rad = math.radians(float(np.clip(fov_deg, 15.0, 140.0)))
        focal = (gw * 0.5) / math.tan(fov_rad * 0.5)
        cx = (gw - 1) * 0.5
        cy = (gh - 1) * 0.5

        rows, cols = np.mgrid[0:gh, 0:gw].astype(np.float32)
        z_near = 1.0
        z_dist = z_near + (1.0 - depth_grid) * float(depth_scale)

        xs = (cols - cx) * z_dist / focal
        ys = -(rows - cy) * z_dist / focal
        zs = -z_dist

        vertices_all = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3).astype(np.float32)
        # OpenGL / OBJ / trimesh UV convention (v=1 at top, v=0 at bottom; trimesh flips for glTF)
        u_coords = cols / max(gw - 1, 1)
        v_coords = 1.0 - (rows / max(gh - 1, 1))
        uvs_all = np.stack([u_coords, v_coords], axis=-1).reshape(-1, 2).astype(np.float32)
        colors_all = rgb_grid.reshape(-1, 3).astype(np.uint8)
        depth_flat = depth_grid.reshape(-1)
        ternary_flat = ternary_grid.reshape(-1)

        # 4. Build regular grid triangles with +Z front-facing CCW winding
        r_idx = np.arange(gh - 1, dtype=np.int32)[:, None]
        c_idx = np.arange(gw - 1, dtype=np.int32)[None, :]
        v00 = (r_idx * gw + c_idx).reshape(-1)
        v01 = v00 + 1
        v10 = v00 + gw
        v11 = v10 + 1

        tri_a = np.stack([v00, v10, v01], axis=-1)
        tri_b = np.stack([v01, v10, v11], axis=-1)
        all_faces = np.concatenate([tri_a, tri_b], axis=0)
        total_candidate_faces = int(len(all_faces))

        # 5. Cull stretched rubber-sheet triangles using depth span + ternary cliff transitions
        tri_d = depth_flat[all_faces]
        d_span = tri_d.max(axis=1) - tri_d.min(axis=1)

        tri_t = ternary_flat[all_faces]
        bridges_ternary_cliff = (tri_t.min(axis=1) < 0) & (tri_t.max(axis=1) > 0)

        keep = (d_span <= discontinuity_threshold) & ~(
            bridges_ternary_cliff & (d_span > discontinuity_threshold * 0.5)
        )

        if mask_grid is not None:
            mask_flat = mask_grid.reshape(-1)
            tri_m = mask_flat[all_faces]
            keep &= tri_m.min(axis=1) >= 0.25

        kept_faces = all_faces[keep]

        # Graceful safeguard if mask/threshold is extreme so pipeline never fails on empty geometry
        if len(kept_faces) == 0 and total_candidate_faces > 0:
            logger.warning(
                "Discontinuity/mask culling removed all %d faces; relaxing threshold.",
                total_candidate_faces,
            )
            relaxed_thresh = max(discontinuity_threshold * 3.0, float(np.percentile(d_span, 50)))
            kept_faces = all_faces[d_span <= relaxed_thresh]
            if len(kept_faces) == 0:
                kept_faces = all_faces

        culled_faces = total_candidate_faces - int(len(kept_faces))

        # 6. Compact referenced vertices & center around origin for Three.js / VR comfort
        used_verts, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
        faces = inverse.reshape(-1, 3).astype(np.int32)
        vertices = vertices_all[used_verts]
        uvs = uvs_all[used_verts]
        colors_rgb = colors_all[used_verts]

        centroid = vertices.mean(axis=0, keepdims=True)
        vertices = (vertices - centroid).astype(np.float32)

        # 7. Optional Laplacian smoothing & smooth vertex normals
        if smooth_iters > 0:
            vertices = _laplacian_smooth(vertices, faces, iterations=smooth_iters, lamb=0.35)
        normals = _compute_vertex_normals(vertices, faces)

        # 8. Optional Open3D Screened Poisson reconstruction
        reconstructed_with = "edge-aware-grid"
        if use_open3d_poisson:
            poisson_res = _try_open3d_poisson(vertices, normals, colors_rgb)
            if poisson_res is not None:
                vertices, faces, colors_rgb = poisson_res
                normals = _compute_vertex_normals(vertices, faces)
                # Project planar UVs back onto Poisson vertices for texture compatibility
                v_min = vertices.min(axis=0)
                v_span = np.maximum(vertices.max(axis=0) - v_min, 1e-6)
                uvs = np.stack(
                    [
                        (vertices[:, 0] - v_min[0]) / v_span[0],
                        (vertices[:, 1] - v_min[1]) / v_span[1],
                    ],
                    axis=-1,
                ).astype(np.float32)
                reconstructed_with = "open3d-poisson"

        # 9. Export requested 3D formats
        formats_lower = {fmt.lower().lstrip(".") for fmt in export_formats}

        # Use slightly reduced texture size for embedded GLB if source is massive (keeps GLB snappy)
        glb_tex_max = 1024
        if max(albedo_img.size) > glb_tex_max:
            tex_scale = glb_tex_max / float(max(albedo_img.size))
            tw = max(64, int(round(albedo_img.width * tex_scale)))
            th = max(64, int(round(albedo_img.height * tex_scale)))
            glb_albedo = albedo_img.resize((tw, th), Image.Resampling.LANCZOS)
            glb_normal = normal_img.resize((tw, th), Image.Resampling.BILINEAR)
            glb_mr = mr_img.resize((tw, th), Image.Resampling.BILINEAR)
        else:
            glb_albedo = albedo_img
            glb_normal = normal_img
            glb_mr = mr_img

        if "glb" in formats_lower:
            pbr_material = PBRMaterial(
                name="ternary_pbr",
                baseColorTexture=glb_albedo,
                normalTexture=glb_normal,
                metallicRoughnessTexture=glb_mr,
                metallicFactor=0.05,
                roughnessFactor=0.90,
                doubleSided=True,
                alphaMode="BLEND" if mask_f is not None else "OPAQUE",
            )
            tex_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                vertex_normals=normals,
                visual=TextureVisuals(uv=uvs, material=pbr_material),
                process=False,
            )
            glb_fname = f"{job_id}.glb"
            glb_path = out_dir / glb_fname
            glb_bytes = tex_mesh.export(file_type="glb")
            glb_path.write_bytes(glb_bytes)
            files["glb"] = str(glb_path)
            filenames["glb"] = glb_fname

        if "obj" in formats_lower:
            obj_fname = f"{job_id}.obj"
            mtl_fname = f"{job_id}.mtl"
            obj_path = out_dir / obj_fname
            mtl_path = out_dir / mtl_fname
            _write_obj_and_mtl(
                obj_path=obj_path,
                mtl_path=mtl_path,
                vertices=vertices,
                uvs=uvs,
                normals=normals,
                faces=faces,
                albedo_filename="albedo.png",
                normal_filename="normal_map.png",
            )
            files["obj"] = str(obj_path)
            filenames["obj"] = obj_fname
            files["mtl"] = str(mtl_path)
            filenames["mtl"] = mtl_fname

        if "ply" in formats_lower:
            alpha_col = np.full((len(colors_rgb), 1), 255, dtype=np.uint8)
            rgba_verts = np.concatenate([colors_rgb, alpha_col], axis=1)
            ply_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                vertex_normals=normals,
                visual=ColorVisuals(vertex_colors=rgba_verts),
                process=False,
            )
            ply_fname = f"{job_id}.ply"
            ply_path = out_dir / ply_fname
            ply_bytes = ply_mesh.export(file_type="ply")
            if isinstance(ply_bytes, str):
                ply_path.write_text(ply_bytes, encoding="utf-8")
            else:
                ply_path.write_bytes(ply_bytes)
            files["ply"] = str(ply_path)
            filenames["ply"] = ply_fname

        bounds_min = [round(float(x), 4) for x in vertices.min(axis=0)] if len(vertices) else [0.0, 0.0, 0.0]
        bounds_max = [round(float(x), 4) for x in vertices.max(axis=0)] if len(vertices) else [0.0, 0.0, 0.0]
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return MeshBuildResult(
            job_id=job_id,
            vertex_count=int(len(vertices)),
            face_count=int(len(faces)),
            culled_faces=culled_faces,
            discontinuity_ratio=round(discontinuity_ratio, 4),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            build_ms=build_ms,
            reconstructed_with=reconstructed_with,
            files=files,
            filenames=filenames,
        )
