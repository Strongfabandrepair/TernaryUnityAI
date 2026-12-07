"""Pre-export mesh health validator, boundary loop analyzer, and topology repair pass.

Inspects reconstructed triangle meshes for:
- Disconnected components / stray shards (``component_count``, ``largest_component_ratio``)
- Undirected boundary edges (``incident_faces == 1``) & closed boundary loops
- Genuine interior tears/holes vs. natural open-sheet outer perimeters
- Non-manifold edges (``incident_faces > 2``) & degenerate/zero-area triangles

Provides :func:`repair_mesh_topology` to remove degenerate or duplicate triangles,
stably cap interior tear loops with winding-consistent triangles (3-edge direct
fill or centroid-fan fill for larger loops), and lightly relax jagged open rims
without shrinking primary silhouette geometry.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class MeshHealthReport:
    """Structured mesh topology diagnostics attached to build & API responses."""

    vertex_count: int = 0
    face_count: int = 0
    component_count: int = 0
    largest_component_ratio: float = 1.0
    boundary_edge_count: int = 0
    boundary_loop_count: int = 0
    interior_hole_count: int = 0
    non_manifold_edge_count: int = 0
    degenerate_face_count: int = 0
    auto_repaired: bool = False
    holes_filled: int = 0
    degenerate_removed: int = 0
    boundary_smoothed_vertices: int = 0
    status: str = "healthy"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_smooth_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute angle- and area-weighted unit vertex normals (with CUDA acceleration on large meshes)."""
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    n_verts = len(v)
    if n_verts == 0 or len(f) == 0:
        normals = np.zeros((n_verts, 3), dtype=np.float32)
        if n_verts > 0:
            normals[:, 2] = 1.0
        return normals

    if len(f) >= 4096:
        try:
            from ternary_ai.ai.gpu_geometry import compute_vertex_normals_gpu

            gpu_n = compute_vertex_normals_gpu(v, f)
            if gpu_n is not None:
                return gpu_n
        except Exception:
            pass

    normals = np.zeros((n_verts, 3), dtype=np.float32)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1
    fn = np.cross(e01, e02).astype(np.float32)

    u01 = e01 / np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-8)
    u02 = e02 / np.maximum(np.linalg.norm(e02, axis=1, keepdims=True), 1e-8)
    u12 = e12 / np.maximum(np.linalg.norm(e12, axis=1, keepdims=True), 1e-8)

    ang0 = np.arccos(np.clip(np.sum(u01 * u02, axis=1), -1.0, 1.0))[:, None].astype(np.float32)
    ang1 = np.arccos(np.clip(np.sum((-u01) * u12, axis=1), -1.0, 1.0))[:, None].astype(np.float32)
    ang2 = np.arccos(np.clip(np.sum((-u02) * (-u12), axis=1), -1.0, 1.0))[:, None].astype(np.float32)

    np.add.at(normals, f[:, 0], fn * ang0)
    np.add.at(normals, f[:, 1], fn * ang1)
    np.add.at(normals, f[:, 2], fn * ang2)

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    good = (lens[:, 0] >= 1e-8) & np.isfinite(lens[:, 0])
    normals = np.where(good[:, None], normals / np.maximum(lens, 1e-8), 0.0).astype(np.float32)
    if np.any(~good):
        normals[~good, 2] = 1.0
    return normals


def _extract_edge_stats(
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unique sorted undirected edges, counts, directed half-edges, and half-edge faces."""
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        empty_e = np.zeros((0, 2), dtype=np.int64)
        empty_c = np.zeros((0,), dtype=np.int64)
        return empty_e, empty_c, empty_e, empty_c

    dir_e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    sorted_e = np.sort(dir_e, axis=1)
    # Pack 2 int64 indices into 1D view only for small/safe vertex counts; structured dtype works for any int64
    e_view = np.ascontiguousarray(sorted_e).view(np.dtype([("u", np.int64), ("v", np.int64)])).ravel()
    uniq_view, first_idx, counts = np.unique(e_view, return_index=True, return_counts=True)
    uniq_edges = sorted_e[first_idx]
    return uniq_edges, counts, dir_e, sorted_e


def _vertex_component_labels(
    n_verts: int, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute vectorized connected components over vertices and faces (largest component = label 0).

    Returns ``(vert_labels, face_labels, component_count)`` where ``component_count`` counts
    face components sorted descending by face count, with ``-1`` for isolated unreferenced vertices.
    """
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0 or n_verts == 0:
        return np.full(n_verts, -1, dtype=np.int64), np.zeros(0, dtype=np.int64), 0

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        row = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
        col = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
        data = np.ones(len(row), dtype=np.int8)
        adj = csr_matrix((data, (row, col)), shape=(n_verts, n_verts))
        n_raw, raw_v_lbl = connected_components(adj, directed=False)
        raw_f_lbl = raw_v_lbl[f[:, 0]]
        comp_counts = np.bincount(raw_f_lbl, minlength=n_raw)
        active = np.flatnonzero(comp_counts > 0)
        order = active[np.argsort(-comp_counts[active], kind="mergesort")]
        remap = np.full(n_raw, -1, dtype=np.int64)
        remap[order] = np.arange(len(order), dtype=np.int64)
        return remap[raw_v_lbl], remap[raw_f_lbl], int(len(order))
    except ImportError:
        vert_faces: list[list[int]] = [[] for _ in range(n_verts)]
        for fi, (a, b, c) in enumerate(f):
            vert_faces[int(a)].append(fi)
            vert_faces[int(b)].append(fi)
            vert_faces[int(c)].append(fi)

        visited = np.zeros(len(f), dtype=bool)
        comps: list[list[int]] = []
        for start in range(len(f)):
            if visited[start]:
                continue
            comp: list[int] = []
            queue = deque([start])
            visited[start] = True
            while queue:
                cur = queue.popleft()
                comp.append(cur)
                for v_idx in f[cur]:
                    for nb in vert_faces[int(v_idx)]:
                        if not visited[nb]:
                            visited[nb] = True
                            queue.append(nb)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        v_lbl = np.full(n_verts, -1, dtype=np.int64)
        f_lbl = np.zeros(len(f), dtype=np.int64)
        for cid, face_list in enumerate(comps):
            for fi in face_list:
                f_lbl[fi] = cid
                v_lbl[f[fi]] = cid
        return v_lbl, f_lbl, len(comps)


def _face_components(n_verts: int, faces: np.ndarray) -> list[list[int]]:
    """Group face indices into edge/vertex-connected mesh components (largest first)."""
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return []
    _, f_lbl, n_comps = _vertex_component_labels(n_verts, f)
    return [np.flatnonzero(f_lbl == cid).tolist() for cid in range(n_comps)]


def _trace_boundary_loops(
    boundary_dir_edges: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Trace directed half-edges lying on mesh boundaries into ordered vertex/half-edge loops.

    Each returned loop contains directed boundary half-edges ``(u, v)`` ordered along the
    existing triangle winding (so the adjacent mesh interior lies to the left of ``u -> v``,
    and a hole-filling patch should add triangles with reverse boundary orientation ``(v, u, c)``).
    """
    adj: dict[int, list[int]] = defaultdict(list)
    remaining: set[tuple[int, int]] = set()
    for u, v in boundary_dir_edges:
        adj[u].append(v)
        remaining.add((u, v))

    loops: list[list[tuple[int, int]]] = []
    for start_u, start_v in boundary_dir_edges:
        if (start_u, start_v) not in remaining:
            continue
        loop: list[tuple[int, int]] = [(start_u, start_v)]
        remaining.remove((start_u, start_v))
        cur = start_v
        guard = len(remaining) + 2
        while cur != start_u and guard > 0:
            guard -= 1
            next_v: int | None = None
            for cand in adj.get(cur, ()):
                if (cur, cand) in remaining:
                    next_v = cand
                    break
            if next_v is None:
                break
            remaining.remove((cur, next_v))
            loop.append((cur, next_v))
            cur = next_v
        loops.append(loop)
    return loops


def _classify_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    is_closed_expected: bool = False,
    vert_labels: np.ndarray | None = None,
) -> tuple[int, int, int, list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    """Analyze boundary edges and classify loops into outer perimeters vs. interior holes.

    Returns ``(boundary_edge_count, boundary_loop_count, interior_hole_count, all_loops, hole_loops)``.
    """
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return 0, 0, 0, [], []

    # Ignore degenerate repeated-vertex triangles so they cannot distort boundary counts
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    if len(f) == 0:
        return 0, 0, 0, [], []

    dir_e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    sorted_e = np.sort(dir_e, axis=1)
    e_view = np.ascontiguousarray(sorted_e).view(np.dtype([("u", np.int64), ("v", np.int64)])).ravel()
    _, inv_idx, inv_counts = np.unique(e_view, return_inverse=True, return_counts=True)
    boundary_edge_count = int(np.sum(inv_counts == 1))
    is_bnd_half = inv_counts[inv_idx] == 1
    if not np.any(is_bnd_half):
        return 0, 0, 0, [], []
    bnd_dir = [(int(dir_e[i, 0]), int(dir_e[i, 1])) for i in np.flatnonzero(is_bnd_half)]

    if vert_labels is None:
        vert_labels, _, _ = _vertex_component_labels(len(v), f)

    by_comp: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for edge in bnd_dir:
        cid = int(vert_labels[edge[0]])
        by_comp[cid].append(edge)

    all_loops: list[list[tuple[int, int]]] = []
    hole_loops: list[list[tuple[int, int]]] = []
    for _cid, comp_edges in by_comp.items():
        loops = _trace_boundary_loops(comp_edges)
        all_loops.extend(loops)
        closed_indices = [
            i for i, lp in enumerate(loops) if len(lp) >= 3 and lp[0][0] == lp[-1][1]
        ]
        if not closed_indices:
            continue
        if is_closed_expected:
            for idx in closed_indices:
                hole_loops.append(loops[idx])
        elif len(loops) > 1:
            # Largest bounding-span chain/loop on an open sheet is its outer silhouette perimeter
            # (even if non-manifold edges interrupt it into an open chain); every smaller closed
            # loop on the same sheet is an interior tear/hole.
            def _loop_span(lp: list[tuple[int, int]]) -> float:
                pts = v[[e[0] for e in lp]]
                return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

            outer_idx = max(range(len(loops)), key=lambda i: (_loop_span(loops[i]), len(loops[i])))
            for idx in closed_indices:
                if idx != outer_idx:
                    hole_loops.append(loops[idx])

    return boundary_edge_count, len(all_loops), len(hole_loops), all_loops, hole_loops


def analyze_mesh_health(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    is_closed_expected: bool = False,
    discontinuity_threshold: float | None = None,
    user_selected_mask: bool = False,
    repair_stats: dict[str, Any] | None = None,
) -> MeshHealthReport:
    """Compute topological health diagnostics and actionable guardrail warnings."""
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    n_verts = int(len(v))
    n_faces = int(len(f))

    if n_verts == 0 or n_faces == 0:
        return MeshHealthReport(
            vertex_count=n_verts,
            face_count=n_faces,
            component_count=0,
            largest_component_ratio=0.0,
            status="warning",
            warnings=["Empty mesh produced — check depth mask or Edge Separation settings."],
        )

    # Degenerate check: repeated vertex indices or near-zero area
    same_idx = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    tri_area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate_face_count = int(np.sum(same_idx | (tri_area2 < 1e-11)))

    _, counts, _, _ = _extract_edge_stats(f)
    non_manifold_edge_count = int(np.sum(counts > 2))

    vert_labels, face_labels, component_count = _vertex_component_labels(n_verts, f)
    if component_count > 0:
        comp_sizes = np.bincount(face_labels)
        largest_component_ratio = round(float(comp_sizes.max()) / float(max(n_faces, 1)), 4)
    else:
        largest_component_ratio = 1.0

    bnd_edges, bnd_loops, interior_holes, _, _ = _classify_boundary_loops(
        v, f, is_closed_expected=is_closed_expected, vert_labels=vert_labels
    )

    warnings: list[str] = []
    if interior_holes > 0:
        warnings.append(
            f"Detected {interior_holes} interior hole/tear loop(s); enable Auto-Repair or raise Edge Separation."
        )
    if non_manifold_edge_count > 0:
        warnings.append(
            f"Detected {non_manifold_edge_count} non-manifold edge(s) (>2 shared faces)."
        )
    if degenerate_face_count > 0:
        warnings.append(f"Detected {degenerate_face_count} degenerate zero-area triangle(s).")
    if discontinuity_threshold is not None and discontinuity_threshold < 0.045:
        warnings.append(
            f"Aggressive Edge Separation ({discontinuity_threshold:.3f}) may fragment silhouettes."
        )
    if user_selected_mask and is_closed_expected and interior_holes > 0:
        warnings.append("Snip 360° closure left minor open seam loops.")

    holes_filled = int((repair_stats or {}).get("holes_filled", 0))
    degenerate_removed = int((repair_stats or {}).get("degenerate_removed", 0))
    boundary_smoothed = int((repair_stats or {}).get("boundary_smoothed_vertices", 0))
    auto_repaired = bool((repair_stats or {}).get("auto_repaired", False))

    if auto_repaired and (holes_filled > 0 or degenerate_removed > 0):
        status = "repaired" if interior_holes == 0 and non_manifold_edge_count == 0 else "warning"
    elif interior_holes > 0 or non_manifold_edge_count > 0 or degenerate_face_count > 0:
        status = "warning"
    else:
        status = "healthy"

    return MeshHealthReport(
        vertex_count=n_verts,
        face_count=n_faces,
        component_count=component_count,
        largest_component_ratio=largest_component_ratio,
        boundary_edge_count=bnd_edges,
        boundary_loop_count=bnd_loops,
        interior_hole_count=interior_holes,
        non_manifold_edge_count=non_manifold_edge_count,
        degenerate_face_count=degenerate_face_count,
        auto_repaired=auto_repaired,
        holes_filled=holes_filled,
        degenerate_removed=degenerate_removed,
        boundary_smoothed_vertices=boundary_smoothed,
        status=status,
        warnings=warnings,
    )


def _prune_small_islands_topology(
    v: np.ndarray,
    f: np.ndarray,
    uv_arr: np.ndarray | None,
    col_arr: np.ndarray | None,
    lock_arr: np.ndarray | None,
    *,
    min_area_ratio: float = 0.005,
    keep_largest_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Remove isolated micro-islands (< min_area_ratio of total surface area) and compact vertices."""
    if len(f) < 3 or len(v) < 3:
        return v, f, uv_arr, col_arr, lock_arr, 0

    _, f_lbl, n_comps = _vertex_component_labels(len(v), f)
    if n_comps <= 1:
        return v, f, uv_arr, col_arr, lock_arr, 0

    if keep_largest_only:
        keep_comp = np.zeros(n_comps, dtype=bool)
        keep_comp[0] = True
    else:
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        tri_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        comp_areas = np.bincount(f_lbl, weights=tri_area, minlength=n_comps)
        total_area = float(comp_areas.sum())
        keep_comp = comp_areas >= (float(min_area_ratio) * max(total_area, 1e-8))
        keep_comp[0] = True

    keep_faces = keep_comp[f_lbl]
    if bool(np.all(keep_faces)):
        return v, f, uv_arr, col_arr, lock_arr, 0

    removed_faces = int(np.sum(~keep_faces))
    f_kept = f[keep_faces]
    uniq_v, inv = np.unique(f_kept.reshape(-1), return_inverse=True)
    v_out = v[uniq_v]
    f_out = inv.reshape(-1, 3).astype(np.int32)
    uv_out = uv_arr[uniq_v] if uv_arr is not None else None
    col_out = col_arr[uniq_v] if col_arr is not None else None
    lock_out = lock_arr[uniq_v] if lock_arr is not None else None
    return v_out, f_out, uv_out, col_out, lock_out, removed_faces


def repair_mesh_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    uvs: np.ndarray | None = None,
    colors_rgb: np.ndarray | None = None,
    lock_mask: np.ndarray | None = None,
    is_closed_expected: bool = False,
    max_hole_edges: int = 96,
    smooth_boundary: bool = True,
    smooth_iters: int = 2,
    min_component_area_ratio: float = 0.005,
    keep_largest_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Repair degenerate faces, micro-islands, interior tears, and jagged open boundaries.

    Returns ``(new_vertices, new_faces, repair_info)`` where ``repair_info`` includes updated
    ``uvs``, ``colors_rgb``, ``normals``, ``lock_mask``, ``holes_filled``, ``degenerate_removed``,
    ``islands_removed``, ``boundary_smoothed_vertices``, and ``auto_repaired``.
    """
    v = np.asarray(vertices, dtype=np.float32).copy()
    f = np.asarray(faces, dtype=np.int32).copy()
    uv_arr = np.asarray(uvs, dtype=np.float32).copy() if uvs is not None else None
    col_arr = np.asarray(colors_rgb, dtype=np.uint8).copy() if colors_rgb is not None else None
    lock_arr = np.asarray(lock_mask, dtype=bool).copy() if lock_mask is not None else None

    if len(v) == 0 or len(f) == 0:
        normals = _compute_smooth_vertex_normals(v, f)
        return v, f, {
            "uvs": uv_arr,
            "colors_rgb": col_arr,
            "normals": normals,
            "lock_mask": lock_arr,
            "holes_filled": 0,
            "degenerate_removed": 0,
            "islands_removed": 0,
            "boundary_smoothed_vertices": 0,
            "auto_repaired": False,
        }

    orig_faces_len = len(f)

    # 1. Remove degenerate and exact duplicate unordered triangles
    valid_idx = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid_mask = valid_idx & (area2 >= 1e-11)
    f = f[valid_mask]
    if len(f) > 0:
        f_sorted = np.sort(f, axis=1)
        f_view = np.ascontiguousarray(f_sorted).view(
            np.dtype([("a", f.dtype), ("b", f.dtype), ("c", f.dtype)])
        ).ravel()
        _, uniq_first = np.unique(f_view, return_index=True)
        f = f[np.sort(uniq_first)]
    degenerate_removed = max(0, orig_faces_len - len(f))

    # 1b. Prune excess non-manifold wing triangles (edges shared by > 2 faces)
    non_manifold_pruned = 0
    for _ in range(128):
        if len(f) < 3:
            break
        dir_e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
        sorted_e = np.sort(dir_e, axis=1)
        e_view = np.ascontiguousarray(sorted_e).view(np.dtype([("u", sorted_e.dtype), ("v", sorted_e.dtype)])).ravel()
        _, inv_idx, counts = np.unique(e_view, return_inverse=True, return_counts=True)
        nm_edge_mask = counts[inv_idx] > 2
        if not np.any(nm_edge_mask):
            break
        nf = len(f)
        nm_per_half = nm_edge_mask.reshape(3, nf)
        tri_nm_hits = nm_per_half.sum(axis=0)
        v0_nm, v1_nm, v2_nm = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        areas = np.linalg.norm(np.cross(v1_nm - v0_nm, v2_nm - v0_nm), axis=1)
        cand = np.flatnonzero(tri_nm_hits > 0)
        worst = max(
            cand,
            key=lambda fi: (int(tri_nm_hits[fi]), -float(areas[fi]), int(fi)),
        )
        f = np.delete(f, worst, axis=0)
        non_manifold_pruned += 1
    degenerate_removed += non_manifold_pruned

    # 1c. Remove isolated micro-islands (< 0.5% area) or secondary shards when keep_largest_only
    v, f, uv_arr, col_arr, lock_arr, islands_removed = _prune_small_islands_topology(
        v,
        f,
        uv_arr,
        col_arr,
        lock_arr,
        min_area_ratio=min_component_area_ratio,
        keep_largest_only=keep_largest_only,
    )

    # 2. Fill interior boundary loops with curvature-continuous bridging
    holes_filled = 0
    if len(f) >= 3:
        _, _, _, _, hole_loops = _classify_boundary_loops(
            v, f, is_closed_expected=is_closed_expected
        )
        valid_loops = [
            lp for lp in hole_loops if 3 <= len(lp) <= max_hole_edges and lp[0][0] == lp[-1][1]
        ]
        if valid_loops:
            # Estimate local surface normals on intact mesh to lift hole caps smoothly
            pre_normals = _compute_smooth_vertex_normals(v, f)
            new_verts_list: list[np.ndarray] = []
            new_uv_list: list[np.ndarray] = []
            new_col_list: list[np.ndarray] = []
            new_lock_list: list[bool] = []
            added_faces: list[list[int]] = []

            next_vid = len(v)
            for loop in valid_loops:
                k = len(loop)
                if k == 3:
                    a, b, c = loop[0][0], loop[1][0], loop[2][0]
                    added_faces.append([c, b, a])
                    holes_filled += 1
                    continue

                v_ids = np.array([e[0] for e in loop], dtype=np.int64)
                b_pts = v[v_ids]
                b_nrm = pre_normals[v_ids]
                c_flat = b_pts.mean(axis=0).astype(np.float32)

                n_avg = b_nrm.mean(axis=0).astype(np.float32)
                n_len = float(np.linalg.norm(n_avg))
                if n_len > 1e-6:
                    n_avg /= n_len
                else:
                    n_avg = np.array([0.0, 0.0, 1.0], dtype=np.float32)

                loop_rad = max(float(np.mean(np.linalg.norm(b_pts - c_flat[None, :], axis=1))), 1e-5)
                sagitta = -0.5 * float(np.mean(np.sum((c_flat[None, :] - b_pts) * b_nrm, axis=1)))
                sagitta = float(np.clip(sagitta, -0.35 * loop_rad, 0.35 * loop_rad))
                c_lifted = (c_flat + sagitta * n_avg).astype(np.float32)

                c_vid = next_vid
                next_vid += 1
                new_verts_list.append(c_lifted)
                if uv_arr is not None:
                    new_uv_list.append(uv_arr[v_ids].mean(axis=0).astype(np.float32))
                if col_arr is not None:
                    new_col_list.append(np.clip(col_arr[v_ids].mean(axis=0), 0, 255).astype(np.uint8))
                if lock_arr is not None:
                    new_lock_list.append(False)

                if k >= 6:
                    # 1-ring Hermite subdivision ring for curvature-continuous bridging
                    ring_ids: list[int] = []
                    for idx_b, vid in enumerate(v_ids):
                        mid_xyz = 0.5 * (v[vid] + c_lifted) + (0.25 * sagitta) * n_avg
                        r_vid = next_vid
                        next_vid += 1
                        ring_ids.append(r_vid)
                        new_verts_list.append(mid_xyz.astype(np.float32))
                        if uv_arr is not None:
                            new_uv_list.append((0.5 * (uv_arr[vid] + new_uv_list[c_vid - len(v)])).astype(np.float32))
                        if col_arr is not None:
                            new_col_list.append(
                                np.clip(0.5 * (col_arr[vid].astype(np.float32) + new_col_list[c_vid - len(v)].astype(np.float32)), 0, 255).astype(np.uint8)
                            )
                        if lock_arr is not None:
                            new_lock_list.append(False)
                    for idx_b in range(k):
                        u_i, v_i = int(loop[idx_b][0]), int(loop[idx_b][1])
                        ru = ring_ids[idx_b]
                        rv = ring_ids[(idx_b + 1) % k]
                        added_faces.append([v_i, u_i, ru])
                        added_faces.append([v_i, ru, rv])
                        added_faces.append([rv, ru, c_vid])
                else:
                    for u_i, v_i in loop:
                        added_faces.append([int(v_i), int(u_i), c_vid])
                holes_filled += 1

            if added_faces:
                if new_verts_list:
                    v = np.concatenate([v, np.asarray(new_verts_list, dtype=np.float32)], axis=0)
                    if uv_arr is not None:
                        uv_arr = np.concatenate([uv_arr, np.asarray(new_uv_list, dtype=np.float32)], axis=0)
                    if col_arr is not None:
                        col_arr = np.concatenate([col_arr, np.asarray(new_col_list, dtype=np.uint8)], axis=0)
                    if lock_arr is not None:
                        lock_arr = np.concatenate([lock_arr, np.asarray(new_lock_list, dtype=bool)], axis=0)
                f = np.concatenate([f, np.asarray(added_faces, dtype=np.int32)], axis=0)

    # 3. Vectorized tangential smoothing on unlocked boundary vertices
    boundary_smoothed = 0
    if smooth_boundary and smooth_iters > 0 and len(f) >= 3 and len(v) >= 4:
        uniq_e, e_cnt, _, _ = _extract_edge_stats(f)
        bnd_e = uniq_e[e_cnt == 1]
        if len(bnd_e) > 0:
            n_v = len(v)
            src_b = np.concatenate([bnd_e[:, 0], bnd_e[:, 1]])
            dst_b = np.concatenate([bnd_e[:, 1], bnd_e[:, 0]])
            deg_b = np.bincount(src_b, minlength=n_v)
            mov_b = deg_b == 2
            if lock_arr is not None:
                mov_b &= ~lock_arr
            boundary_smoothed = int(np.sum(deg_b > 0) if lock_arr is None else np.sum((deg_b > 0) & (~lock_arr)))
            if np.any(mov_b):
                for _ in range(smooth_iters):
                    acc = np.zeros_like(v)
                    np.add.at(acc, src_b, v[dst_b])
                    nb_mean = acc[mov_b] * 0.5
                    v[mov_b] = v[mov_b] * 0.72 + nb_mean * 0.28

    normals = _compute_smooth_vertex_normals(v, f)
    return v, f, {
        "uvs": uv_arr,
        "colors_rgb": col_arr,
        "normals": normals,
        "lock_mask": lock_arr,
        "holes_filled": holes_filled,
        "degenerate_removed": degenerate_removed,
        "islands_removed": islands_removed,
        "boundary_smoothed_vertices": boundary_smoothed,
        "auto_repaired": True,
    }
