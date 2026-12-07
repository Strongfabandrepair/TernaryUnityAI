# Phase 1 Codebase Audit & Root-Cause Report (`TernaryUnityAI v2.3 Studio`)

## 1. Pipeline Component Map

| Subsystem | File(s) & Exact Lines | Current Behavior |
|---|---|---|
| **Depth Pro Inference & Serialization** | `ternary_ai/ai/depth_gpu.py:205-210`, `389-570`, `598-640` | Auto-selects `torch.bfloat16` on RTX 5070; `_run_depth_pro_streamed` casts all submodules (`patch_encoder`, `image_encoder`, `neck`, `fusion_stage`, `head`) to `bfloat16` and streams submodules CPU ↔ CUDA with `chunk_size=5` and three `torch.cuda.empty_cache()` stalls. |
| **BiRefNet Matting RPC** | `ternary_ai/distributed/edge_server.py:322-373`<br>`ternary_ai/distributed/scheduler.py:683-732` | `microdesktop:8091` `/edge/v1/segment` runs `birefnet-onnx:DmlExecutionProvider` (~1,225 ms inference + ~50–70 ms RTT) and encodes alpha as `uint8_b64`. `scheduler.py` decodes to `[0, 1]` `float32`. |
| **Ternary 5-Trit/Byte Codec & ECC** | `ternary_ai/ternary_core/quantizer.py:90-326`<br>`ternary_ai/ternary_core/ecc.py:135-206`<br>`ternary_ai/distributed/edge_server.py:286-305`<br>`ternary_ai/distributed/scheduler.py:640-663, 1333-1360` | Edge RPC `/edge/v1/depth` with `ternary_compress=True` runs lossy 3-level per-tile ternary quantization (`~33 dB` PSNR) and dequantizes before meshing. Local GPU jobs also run `encode_depth_ternary` *before* meshing (`85-114 ms`) using Python tile & scalar SECDED loops. |
| **Depth-to-Mesh Grid, Culling & Repair** | `ternary_ai/ternary_core/depth_mask.py:14-56`<br>`ternary_ai/ai/mesh_builder.py:365-557`, `2210-2544`<br>`ternary_ai/ai/mesh_health.py:48-70, 202-540` | `compute_ternary_discontinuity_mask` uses raw unnormalized `|Δd| >= threshold` with no semantic protection or `|∇(1/Z)|`. `MeshBuilder.build` uses fixed diagonal triangulation (`tri_a=[v00,v10,v01]`, `tri_b=[v01,v10,v11]`), counts `raw_cliff_faces` on the raw unlayered grid (`3,465` culled), runs `_purify_foreground_mask_with_depth` (`coherent = fg_b & (g_in < cliff_cut)`), and runs unmasked Taubin (`lamb=0.38, mu=-0.35`). `repair_mesh_topology` caps holes >3 edges with flat planar centroid fans, does not prune `<0.5%` area micro-islands, and smooths boundaries with Python loops. |
| **3DMM Oblique Synthesis & Normals** | `ternary_ai/ai/head_3dmm_360.py:369-685`<br>`ternary_ai/ai/mesh_builder.py:1792-1819`<br>`ternary_ai/ai/gpu_geometry.py:553-643`<br>`ternary_ai/ai/normal_baker.py:20-44, 129-266` | `regularize_foreshortened_cheek_geometry` gates cheek blending at `r2_xy < 0.96` with a ~4.6 px blur (no ≥16 px cosine feather); `synthesize_oblique_unwrapped_foreground` uses a 3 px Gaussian gate. Vertex normals in CPU/GPU/health paths are area-weighted only (not angle-weighted). `normal_baker.py` runs bilateral/Gaussian filters on CPU OpenCV. |

---

## 2. Baseline Diagnostic Measurements (`artifacts/baseline_diagnostics.json`)

Measured on unmodified codebase (`cyberpowerpc` RTX 5070 12 GB + live `microdesktop:8091` BiRefNet):

| Metric | `IMG_1147.JPG` (`portrait_high`) | `IMG_1147.JPG` (`portrait_isolated`) | `studio_sculpture.png` (`sample_sculpture`) |
|---|---:|---:|---:|
| **Selected Engine / Mode** | `depth_pro` / `distributed_parallel` | `depth_pro` / `distributed_parallel` | `moge2` / `local_gpu` |
| **Total Wall Time (ms)** | **18,599.58 ms** | 3,827.88 ms | 14,608.23 ms |
| **Peak CUDA VRAM (GB)** | 2.017 GB | 2.018 GB | 2.645 GB |
| **Unique `float32` Depth (Face ROI)** | **1,020** | **1,020** | 112,083 |
| **Unique `float32` Depth (FG ROI)** | 3,512 | 3,512 | 283,004 |
| **Culled Faces (Reported)** | **3,465** | **3,465** | 4,738 |
| **Scene Parts / FG Components** | 2 parts / 1 fg | 1 part / 1 fg | 2 parts / 1 fg |
| **Depth-to-Matte Edge IoU (tol 2px)** | **0.2392** | **0.2392** | N/A |
| **Depth-to-Matte Hausdorff (p95 / max px)** | **190.15 / 417.84 px** | **190.15 / 417.84 px** | N/A |
| **Dihedral > 20° (Inner FG / Face ROI)** | 0.723% / 0.530% | 0.723% / 0.530% | 0.753% / 1.494% |
| **Stage Breakdown (`mesh_reconstruction_ms`)** | **9,815.47 ms** | 1,203.39 ms | 2,444.98 ms |
| **Stage Breakdown (`mesh_health_repair_ms`)** | 952.94 ms | 320.53 ms | 1,059.07 ms |

---

## 3. Confirmed Root Causes

1. **Facial Contour Terracing (`unique_depth_face_roi = 1,020`):**
   - `GPUDepthEstimator` (`depth_gpu.py:206-210`) runs Apple Depth Pro (`fusion_stage` and `head`) in **`torch.bfloat16`** (only 7 mantissa bits = 128 levels per power-of-2 bin). Across the smooth face ROI of `IMG_1147.JPG` (which spans a narrow disparity interval), BF16 produces only **1,020 unique float32 levels** across 206,733 pixels (~202 pixels per bin). Running `IMG_1147.JPG` with `fp16` increases unique face-box values nearly 5x (`1,427 -> 6,977`), and keeping `fusion_stage`/`head` in `float32` restores continuous sub-millimeter `float32` gradients.
2. **Depth-to-Matte Boundary Misalignment (`IoU = 0.2392`, `Hausdorff p95 = 190.15 px`):**
   - Depth Pro's predicted depth edges along hair/shoulders do not align pixel-for-pixel with `microdesktop` BiRefNet's alpha contour, and `MeshBuilder.build()` has **no joint guided depth-to-matte filter** or morphological depth-edge snapping, leaving flying/bleed pixels along low-alpha hair transitions.
3. **Unsemantic Culling & Fixed Diagonal Triangulation:**
   - `compute_ternary_discontinuity_mask` (`depth_mask.py:14-56`) operates on raw normalized depth deltas with no foreground/face protection and no relative disparity (`|∇(1/Z)|`), reporting `3,465` culled triangles on the raw candidate grid (`mesh_builder.py:2240-2247`).
   - Fixed `[v00, v10, v01] / [v01, v10, v11]` quad triangulation (`mesh_builder.py:2227-2235`) cuts diagonally across curved silhouettes regardless of local depth gradient.
   - Note on `open_boundary_edges_inside_inner_fg = 435`: inspection confirmed `oblique_synthesis` warps `fg_uvs[:, 0]` horizontally (`mesh_builder.py:2578`), so projecting final GLB `uv` back onto `fg_mask_grid` shifted outer rim vertices inward onto the eroded mask; diagnostic mapping will also track original `fg_used` grid coords cleanly.
4. **3DMM Hard Blend Cutoffs & Area-Only Normals:**
   - `head_3dmm_360.py:399-413, 646-656` lack a ≥16 px cosine-weighted feather band, and `_compute_vertex_normals` / `compute_vertex_normals_gpu` omit corner-angle weighting.
5. **18.6s High-Portrait Runtime Bottleneck (`mesh_reconstruction_ms = 9,815.5 ms`):**
   - Layer A background reconstruction adds **8.6 seconds** over isolated mode (`9,815 ms` vs `1,203 ms`):
     - `_enforce_background_lipschitz_slope_2d` (`mesh_builder.py:985-1010`) executes ~5,400 sequential Python row/column loops.
     - `_reconstruct_planar_background_depth` (`mesh_builder.py:1221-1230`) loops column-by-column calling `np.percentile`.
     - `_inpaint_single_layer_rgb` (`mesh_builder.py:1352-1368`) loops row-by-row calling `np.interp`.
     - `_try_inpaint_lama_cuda` (`mesh_builder.py:1404-1454`) cold-loads `big-lama.pt` TorchScript + copies weights CPU ↔ CUDA on every build.
   - `repair_mesh_topology` (`mesh_health.py:521-528`) runs Python vertex loops for boundary smoothing (`953 ms`).
   - `_run_depth_pro_streamed` (`depth_gpu.py:401-570`) streams submodules CPU ↔ CUDA even when RTX 5070 has >10 GB free VRAM.
