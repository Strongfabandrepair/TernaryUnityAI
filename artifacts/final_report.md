# Hybrid Float32 / Ternary Portrait Mesh Pipeline — Final Report

**Target:** `TernaryUnityAI v2.3 Studio` (`cyberpowerpc` RTX 5070 12 GB + `microdesktop:8091` Beelink SER9 BiRefNet)  
**Primary Fixture:** `IMG_1147.JPG` (`Portrait` + `High` + `Balanced 0.080`), plus `Foreground Isolation ON`, `Natural Portrait` preset (`config/presets.yaml`), and `examples/sample_scenes/studio_sculpture.png`.

---

## 1. Before-vs-After Metrics (`IMG_1147.JPG` Portrait / High & Sample Scene)

| Metric | Studio Reported Baseline | Headless Baseline (`baseline_diagnostics.json`) | Final Hybrid Build (`final_diagnostics.json`) | Isolated Portrait (`final_diagnostics.json`) | Sample Sculpture (`final_diagnostics.json`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Warm End-to-End Runtime** | 68,113 ms *(cold UI report)* | 18,599.6 ms *(first call)* | **10,929.9 ms** *(6,498–11,514 ms warm)* | **6,647.1 ms** *(4,122–6,655 ms warm)* | **12,037.2 ms** *(down from 14,608.2 ms)* |
| **One-Time Cold Model Load** | *(included in 68,113 ms)* | *(included in first call)* | 32,111.1 ms (`warmup_ms`, once per process) | amortized | amortized |
| **Mesh Reconstruction Stage** | — | 9,815.47 ms | **4,834.62 ms** *(2.0x faster)* | **~1,280–1,335 ms** | **2,074.51 ms** *(down from 2,444.98 ms)* |
| **Unique `float32` Depth (Face ROI)** | — (BF16 terraced) | 1,020 | **197,025** *(193.2x gain; ≥ 2,000 gate)* | **197,025** | **112,083** |
| **Unique `float32` Depth (FG ROI)** | — | 3,512 | **683,778** *(194.7x gain)* | **683,778** | **283,004** |
| **Culled Triangles (Total / Interior)** | 3,465 culled / torn | 3,465 / — | **1,761** seam only / **0 interior** | **1,761** seam only / **0 interior** | **1,913** *(down from 4,738)* / **0 interior** |
| **Scene Parts / FG Connected Parts** | 3 parts | 2 scene / 1 fg | **2 scene / 1 fg** (`ratio = 1.0`) | **1 scene / 1 fg** | **2 scene / 1 fg** |
| **Non-Manifold / Degenerate / Holes** | tears + islands | 0 / 0 / 0 *(435 rim-mapped)* | **0 / 0 / 0** (`holes_filled = 0`, `"healthy"`) | **0 / 0 / 0** (`"healthy"`) | **0 / 0 / 0** (`"healthy"`) |
| **Face ROI Dihedral > 20° (> 25°)** | — | 0.530% (0.265%) | **0.457% (0.239%)** *(mean 2.274° vs 2.956°)* | **0.457% (0.239%)** | **0.727%** *(down from 1.494%)* |
| **Inner FG Dihedral > 20° (> 25°)** | — | 0.723% (0.364%) | **0.437% (0.200%)** *(mean 1.853° vs 2.631°)* | **0.437% (0.200%)** | **0.512%** *(down from 0.753%)* |
| **Peak CUDA VRAM (RTX 5070 12 GB)** | — | 2.017 GB | **3.762 GB** *(31% of 12 GB)* | **3.780 GB** | **2.683 GB** |
| **Visual Shoulder / Face Quality** | Terracing, tears, sawtooth | BF16 steps + flat shoulder cap | Smooth gradients, zero cap, zero creases | Single smooth mesh, zero shoulder cap | Clean sculpture geometry |

> **Notes on Timing & Natural Portrait Preset:**
> - The `Natural Portrait` preset (`final_diagnostics.json -> natural_portrait_preset`) ran `IMG_1147.JPG` in **11,021.1 ms** with identical geometric quality (`197,025` unique face ROI depth values, `0` interior culled faces, `1` foreground part, `0.457%` face dihedral > 20°).
> - Initial cold process startup (`_warmup_scheduler`) loads ~1.9 GB `DepthPro-hf` weights and compiles initial CUDA kernels once (`14.6–38.5 s` across runs); steady-state warm reconstructions complete in **6.5–11.5 s** (`Portrait/High` with background) and **4.1–6.6 s** (`Foreground Isolation ON`).

---

## 2. Modified & Added Files

### Modified Files
- `ternary_ai/ai/depth_gpu.py` — Keeps `fusion_stage` in `bfloat16`/`float16` (`eff_chunk=8`) and runs only the final `head` + `fused.float()` in `torch.float32` so Depth Pro outputs continuous `float32` facial gradients (`197,025` unique face levels) without a cold fusion VRAM stall.
- `ternary_ai/ai/mesh_builder.py` — Integrates guided depth-to-matte fusion, semantic `Ternary Mask == 0` face protection, min-gradient quad splitting, masked Taubin smoothing, `[0, 1]` relief boost tapering (fixing the flat shoulder cap), leaf-ear-only rim trimming, angle-and-area normals, downsampled background Lipschitz slope, and vectorized Layer A inpainting.
- `ternary_ai/ai/mesh_health.py` — Prunes disconnected micro-islands `< 0.5%` area, upgrades hole filling to curvature-continuous sagitta+subdivision caps, switches normals to angle+area weighting, and vectorizes open-boundary smoothing.
- `ternary_ai/ai/gpu_geometry.py` — Upgrades GPU vertex normals to angle-and-area weighting and fixes CUDA Taubin smoothing to use separate XY/Z mu-pass attenuation.
- `ternary_ai/ai/head_3dmm_360.py` — Adds `>= 16 px` raised-cosine feathering bands across both 3DMM oblique cheek regularization and UV-unwrapped synthesis boundaries.
- `ternary_ai/ai/normal_baker.py` — Routes depth smoothing through CUDA `gpu_geometry` bilateral/Gaussian filters instead of CPU OpenCV loops.
- `ternary_ai/ternary_core/quantizer.py` — Vectorizes 2D tile ternary quantization, adds lossless `encode_ternary_mask`/`decode_ternary_mask`, and implements delta-`uint16` + zlib `encode_depth_hybrid_stream`/`decode_depth_hybrid_stream` (`> 88 dB` PSNR).
- `ternary_ai/ternary_core/ecc.py` — Vectorizes batch GF(3) `(9,4)` SECDED ECC encode/decode with a 2,187-entry syndrome LUT.
- `ternary_ai/ternary_core/depth_mask.py` — Adds `compute_semantic_ternary_topology_mask` classifying `-1` (background), `0` (protected foreground/face interior), and `+1` (true `|∇(1/Z)|` occlusion seam).
- `ternary_ai/ternary_core/__init__.py` — Exports the semantic ternary topology mask and hybrid stream/mask codec functions.
- `ternary_ai/distributed/schemas.py` — Extends `EdgeInferenceResponse.encoding` for `"float32_b64"` and `"hybrid_f16_ternary"`.
- `ternary_ai/distributed/edge_server.py` — Adds optional `stream_mode` handling while preserving the legacy `"ternary_5trit"` RPC contract by default.
- `ternary_ai/distributed/scheduler.py` — Preserves pure `float32` master depth from inference through export and runs `ternary_codec` post-mesh strictly on topology masks and hybrid stream packets.

### Added Files
- `ternary_ai/ai/depth_matte_fusion.py` — Implements Fast Guided Filter (`fast_guided_filter`, RGB + BiRefNet alpha guidance) and morphological depth-edge snapping (`snap_depth_to_matte`, `fuse_depth_with_matte`).
- `tools/diagnose_portrait_mesh.py` — Headless diagnostic harness & pure-PyTorch CUDA 4-view mesh renderer capturing ROI depth uniqueness, gradient histograms, depth-matte alignment, manifold/dihedral stats, and per-stage timings.
- `tests/test_portrait_mesh_quality.py` — Automated Phase 3 quality gates (zero terracing, zero interior tears, single cohesive foreground, smooth normals, manifold health, visual renders, <15 s steady-state runtime, <11.5 GB VRAM, GLB/OBJ/PLY export, and `microdesktop` RPC failover).
- `artifacts/audit_report.md`, `artifacts/loop_log.md`, `artifacts/final_report.md`, `artifacts/baseline_diagnostics.json`, `artifacts/final_diagnostics.json`, `artifacts/{baseline_renders,iter_1..iter_5_verify,final_renders}/` — Phase 1–3 audit logs, diagnostic JSONs, and rendered views.

---

## 3. Verification Summary, Trade-offs & Preset Notes

- **Quality Gates (2 Consecutive Clean Runs):** `tests/test_portrait_mesh_quality.py` passed **`2/2`** consecutively under `ITER_NUM=5` and `ITER_NUM=5_verify` on final code.
- **Full Regression Suite:** `pytest tests --ignore=tests/test_portrait_mesh_quality.py -q` passed all **`101/101`** pre-existing tests (`0` failures), preserving `Ternary Benchmark`, `/api/v1/nodes/probe`, GLB/OBJ/PLY export, and `microdesktop` RPC failover.
- **UI Presets (`config/presets.yaml`):** `Natural Portrait` (`id: portrait`) keeps `discontinuity_threshold: 0.08`, `oblique_synthesis: true`, `auto_repair: true`, and `ternary_compress: true` for backwards API/test compatibility while internally enforcing semantic `Ternary Mask == 0` foreground/face continuity protection and post-mesh ternary streaming.
- **Remaining Trade-offs:**
  - *Cold vs. Warm Startup Latency:* Loading `DepthPro-hf` weights into VRAM and compiling initial CUDA kernels once per worker process takes ~15–38 s on Windows (`warmup_ms`); once loaded, subsequent `High` portrait jobs finish in **4.1–11.5 s**. Keeping a warm worker daemon (Studio server default) eliminates cold startup in interactive use.
  - *Single-View 35° Oblique Extrapolation:* With `full_360: false`, extreme 35° side profiles expose inferred background behind the silhouette; continuous single-layer protection ensures the foreground subject itself has zero internal tears or craters.
