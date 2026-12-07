# API Reference — TernaryUnityAI v2.3

TernaryUnityAI v2.3 exposes four interfaces:
1. **Primary Orchestrator REST API (`/api/v1/*`)** — default `http://cyberpowerpc:8080` (interactive OpenAPI docs at `/docs`)
2. **Edge Worker REST API (`/edge/v1/*`)** — default `http://microdesktop:8091`
3. **Real-Time WebSockets (`/ws/telemetry`, `/ws/unity`)**
4. **Optional Legacy ZeroMQ REQ/REP Bridge (`tcp://*:5555`)** — opt-in via `--enable-zmq`

All request and response schemas match [`ternary_ai/distributed/schemas.py`](../ternary_ai/distributed/schemas.py), [`ternary_ai/server/app.py`](../ternary_ai/server/app.py), and [`ternary_ai/distributed/edge_server.py`](../ternary_ai/distributed/edge_server.py).

---

## 1. Primary Orchestrator REST API (`/api/v1/*`)

### Health & Cluster Topology

#### `GET /api/v1/health`
Returns service health, primary/edge status, ZMQ bridge status, and full `ClusterSnapshot`.

```bash
curl http://localhost:8080/api/v1/health
```

```json
{
  "status": "ok",
  "service": "TernaryUnityAI",
  "version": "2.0.0",
  "primary_node": "cyberpowerpc",
  "edge_available": true,
  "zmq_enabled": false,
  "cluster": {
    "timestamp": "2026-12-04T16:00:00+00:00",
    "primary_node_id": "cyberpowerpc",
    "routing_policy": "auto",
    "default_quality": "balanced",
    "edge_available": true,
    "active_jobs": 0,
    "total_jobs_completed": 4,
    "nodes": [
      {
        "node_id": "cyberpowerpc",
        "name": "cyberpowerpc (Primary)",
        "role": "primary",
        "hardware_label": "32T CPU + NVIDIA GeForce RTX 5070",
        "status": "online",
        "circuit_state": "HEALTHY",
        "active_endpoint": "local://cyberpowerpc",
        "endpoints": ["local://cyberpowerpc"],
        "rtt_ms": 0.0,
        "consecutive_failures": 0,
        "jobs_completed": 3,
        "avg_inference_ms": 12.4,
        "metrics": {
          "hostname": "cyberpowerpc",
          "cpu_percent": 14.2,
          "ram_used_gb": 16.4,
          "ram_total_gb": 31.8,
          "gpu_available": true,
          "gpu_name": "NVIDIA GeForce RTX 5070",
          "gpu_vram_used_mb": 2480.0,
          "gpu_vram_total_mb": 12227.0,
          "gpu_utilization_percent": 8.0,
          "gpu_temperature_c": 42.0,
          "gpu_compute_capability": "12.0"
        }
      }
    ]
  }
}
```

#### `GET /api/v1/nodes`
Returns the current `ClusterSnapshot` (refreshes local primary metrics on read).

#### `POST /api/v1/nodes/probe`
Actively probes all remote edge nodes (`force=true`, bypassing `OPEN` circuit cooldown), updates their status, broadcasts `cluster_snapshot` over `/ws/telemetry`, and returns the updated `ClusterSnapshot`.

```bash
curl -X POST http://localhost:8080/api/v1/nodes/probe
```

#### `GET /api/v1/models`
Lists all registered models from `MODEL_REGISTRY`, their Hugging Face repository IDs, licenses, cache status, and local disk sizes.

```bash
curl http://localhost:8080/api/v1/models
```

---

### 2D-to-3D Reconstruction & Batch Processing

#### `POST /api/v1/reconstruct`
Reconstructs an uploaded 2D image (`multipart/form-data`) into 3D PBR meshes (`.glb`, `.obj`+`.mtl`, `.ply`) and diagnostic PNG maps.

**Form Fields:**

| Field | Type | Default | Range / Choices | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | binary *(required)* | — | PNG, JPG, WebP | Input 2D image |
| `quality` | string | `"balanced"` | `fast`, `balanced`, `high`, `ultra` | Depth / synthesis tier (`ultra` = Apple Depth Pro / 8-step Hunyuan3D-2mini) |
| `scene_preset` | string | `"auto"` | `auto`, `portrait`, `landscape`, `object_360`, `general` | Task-aware SOTA model router (`auto`, `portrait`→Depth Pro, `landscape`→MoGe-2, `object_360`→Hunyuan3D-2mini Turbo) |
| `routing_policy` | string | `"auto"` | `auto`, `prefer_edge`, `local_gpu`, `local_cpu` | Distributed node routing (edge-first offload for `fast`/`balanced` + parallel edge BiRefNet) |
| `depth_scale` | float | `1.0` | `0.2` – `5.0` | Calibrated inverse-depth (`1/Z`) Z-axis relief multiplier |
| `fov_deg` | float | `55.0` | `20.0` – `120.0` | Camera vertical field-of-view (degrees) |
| `max_grid` | int | `384` | `64` – `512` | Max mesh grid dimension; when left at `384`, adapts automatically by quality (`fast=256`, `balanced=384`, `high=512`) |
| `discontinuity_threshold` | float | `0.08` | `0.005` – `0.5` | Balanced-ternary cliff culling threshold |
| `smooth_iters` | int | `2` | `0` – `10` | Selective Taubin / surface smoothing iterations |
| `isolate_foreground` | bool | `false` | `true` / `false` | Isolate foreground subject (automatically upgrades edge saliency fallback to local CUDA RMBG-1.4 when cached) |
| `fast_portrait` | bool | `false` | `true` / `false` | Route `portrait` / `ultra` jobs through `Depth-Anything-V2-Large` + parallel `microdesktop` BiRefNet instead of Apple Depth Pro to maximize VRAM headroom alongside heavy GPU workloads *(auto-triggered if free CUDA VRAM < 2,600 MB)* |
| `oblique_synthesis` | bool | `true` | `true` / `false` | 3DMM head-pose fitting + horizontal 3D arc-length UV equalization & symmetry micro-texture synthesis |
| `full_360` | bool | `false` | `true` / `false` | Synthesize watertight 360° back shell & coherent row-banded rear texture; back-face culls background plane for unobstructed 180° orbits |
| `snip_regions` | JSON string | `null` | `list[SnipRegion]` | Optional normalized `[0, 1]` user snip regions (`kind`: `rect`/`lasso`/`brush`, `mode`: `include`/`exclude`) selecting specific items to isolate or exclude |
| `snip_smart_snap` | bool | `true` | `true` / `false` | Snap snip regions tightly to object edges via RMBG-1.4 + OpenCV GrabCut + depth pruning (`false` = exact manual cutout) |
| `ternary_compress` | bool | `true` | `true` / `false` | Enable post-mesh ternary topology mask & hybrid residual stream telemetry (never degrades master `float32` geometry) |
| `ternary_ecc` | bool | `false` | `true` / `false` | Enable GF(3) SECDED single-trit correction + double-trit detection |
| `export_formats` | string | `"glb,obj,ply"` | Comma-separated `glb`, `obj`, `ply` | Output 3D formats to emit |

#### `POST /api/v1/snip/preview` & `POST /api/v1/samples/{name}/snip/preview`
Fast interactive cutout preview used by the Web Studio Snipping Tool before running 3D mesh reconstruction. Returns a PNG image showing the dimmed background and optical-brass contour around selected items, with `X-Snip-Backend`, `X-Snip-Coverage`, and `X-Snip-Ms` headers.

#### `GET /api/v1/npu/profiles`
Lists supported AMD XDNA 2 VitisAI NPU quantization profiles (`xdna2_int8_a16w8`, `xdna2_int8_a8w8`, `xdna2_bf16`, `fp16_dml`) and detected local NPU / Ryzen AI runtime environment.

**Example:**

```bash
curl -X POST http://localhost:8080/api/v1/reconstruct \
  -F "file=@examples/sample_scenes/studio_sculpture.png" \
  -F "quality=high" \
  -F "routing_policy=auto" \
  -F "isolate_foreground=true" \
  -F "ternary_compress=true" \
  -F "ternary_ecc=true" \
  -F "export_formats=glb,obj,ply"
```

**Response (`ReconstructResponse`):**

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status": "completed",
  "created_at": "2026-12-04T16:05:10+00:00",
  "completed_at": "2026-12-04T16:05:11+00:00",
  "source_name": "studio_sculpture.png",
  "quality": "high",
  "routing_policy": "auto",
  "execution_mode": "distributed_parallel",
  "nodes_used": ["cyberpowerpc", "microdesktop"],
  "failover_triggered": false,
  "failover_reason": null,
  "total_ms": 612.4,
  "stages": [
    {
      "stage": "depth_estimation",
      "node_id": "cyberpowerpc",
      "backend": "pytorch-cuda",
      "duration_ms": 48.2,
      "detail": "depth-v2-large-hf"
    },
    {
      "stage": "foreground_segmentation",
      "node_id": "microdesktop",
      "backend": "edge:depth-saliency-fallback",
      "duration_ms": 19.5,
      "detail": "parallel edge assist"
    },
    {
      "stage": "ternary_codec",
      "node_id": "cyberpowerpc",
      "backend": "TernaryCore-5trit",
      "duration_ms": 4.1,
      "detail": "19.9x / 31.2 dB"
    },
    {
      "stage": "mesh_reconstruction",
      "node_id": "cyberpowerpc",
      "backend": "MeshBuilder-PBR",
      "duration_ms": 495.8,
      "detail": "grid=512, formats=glb,obj,ply"
    }
  ],
  "vertex_count": 141546,
  "face_count": 280692,
  "culled_faces": 3267,
  "camera_z": 1.62,
  "fov_deg": 55.0,
  "mesh_health": {
    "component_count": 2,
    "interior_hole_count": 0,
    "non_manifold_edge_count": 0,
    "degenerate_face_count": 0,
    "interior_culled_faces": 0,
    "islands_removed": 0,
    "holes_filled": 0,
    "status": "healthy"
  },
  "depth_backend": "pytorch-cuda",
  "depth_model": "depth-v2-large-hf",
  "segmentation_backend": "edge:depth-saliency-fallback",
  "ternary_codec": {
    "enabled": true,
    "ecc_enabled": true,
    "orig_bytes": 3145728,
    "packed_bytes": 157287,
    "compression_ratio": 19.99,
    "psnr_db": 31.23,
    "tile_size": 32,
    "shape": [768, 1024],
    "transport_used": false
  },
  "files": {
    "glb": "a1b2c3d4e5f6.glb",
    "obj": "a1b2c3d4e5f6.obj",
    "mtl": "a1b2c3d4e5f6.mtl",
    "ply": "a1b2c3d4e5f6.ply",
    "albedo": "albedo.png",
    "depth_colormap": "depth_colormap.png",
    "normal_map": "normal_map.png",
    "ternary_mask": "ternary_mask.png"
  },
  "urls": {
    "glb": "/api/v1/jobs/a1b2c3d4e5f6/files/a1b2c3d4e5f6.glb",
    "obj": "/api/v1/jobs/a1b2c3d4e5f6/files/a1b2c3d4e5f6.obj",
    "ply": "/api/v1/jobs/a1b2c3d4e5f6/files/a1b2c3d4e5f6.ply",
    "depth_colormap": "/api/v1/jobs/a1b2c3d4e5f6/files/depth_colormap.png",
    "normal_map": "/api/v1/jobs/a1b2c3d4e5f6/files/normal_map.png",
    "ternary_mask": "/api/v1/jobs/a1b2c3d4e5f6/files/ternary_mask.png"
  },
  "error": null
}
```

#### `POST /api/v1/batch`
Work-stealing concurrent reconstruction across multiple uploaded images (`files` multipart field, repeatable). Accepts `quality` (default `"fast"`), `routing_policy`, `depth_scale` (default `1.0`), `discontinuity_threshold` (default `0.08`), `isolate_foreground`, `ternary_compress`, and `ternary_ecc`. Returns a `BatchResult` containing `batch_id`, `total_items`, `succeeded`, `failed`, `total_ms`, `nodes_used`, `node_item_counts`, and `jobs`.

```bash
curl -X POST http://localhost:8080/api/v1/batch \
  -F "files=@examples/sample_scenes/studio_sculpture.png" \
  -F "files=@examples/sample_scenes/cyber_archway.png" \
  -F "files=@examples/sample_scenes/mountain_vista.png" \
  -F "quality=fast" \
  -F "routing_policy=auto"
```

---

### Job History & Artifact Downloads

| Method & Path | Description |
| :--- | :--- |
| `GET /api/v1/jobs` | Lists up to the 100 most recent jobs (`{"jobs": [...]}`), newest first. |
| `GET /api/v1/jobs/{job_id}` | Returns the full `ReconstructResponse` for `job_id` (`404` if not found). |
| `GET /api/v1/jobs/{job_id}/files/{filename}` | Streams any generated asset with proper MIME type (`model/gltf-binary` for `.glb`) and path-traversal protection. Supports `{job_id}.glb`, `{job_id}.obj`, and `{job_id}.ply` aliases for Unity clients. |

---

### Built-In Sample Scenes & Ternary Benchmark

| Method & Path | Description |
| :--- | :--- |
| `GET /api/v1/samples` | Lists available built-in sample scenes (`studio_sculpture`, `cyber_archway`, `mountain_vista`) with titles, subtitles, and preview URLs. |
| `GET /api/v1/samples/{name}/image` | Serves the raw sample image PNG. |
| `POST /api/v1/samples/{name}/reconstruct` | Reconstructs a sample scene directly on the server. Accepts an optional JSON body matching `ReconstructRequest`. |
| `GET /api/v1/ternary/benchmark` | Runs `run_ternary_benchmark()` (ALU ops/s, SECDED ECC verification, VM `fibonacci(20)`, 5-trit/byte codec compression & PSNR) and returns `{"status": "ok", "benchmark": {...}}`. |

```bash
# One-click sample reconstruction via JSON body
curl -X POST http://localhost:8080/api/v1/samples/cyber_archway/reconstruct \
  -H "Content-Type: application/json" \
  -d '{"quality": "balanced", "routing_policy": "auto", "ternary_compress": true}'
```

---

## 2. Edge Worker REST API (`/edge/v1/*`, port `8091`)

Served by `ternary-ai edge` on `microdesktop`. When `TERNARY_EDGE_API_KEY` (or `--api-key`) is set, `/edge/v1/*` endpoints require header `X-Ternary-Key: <secret>` (otherwise returns `401`).

#### `GET /health`
Returns live edge host telemetry (`hostname`, `cpu_percent`, `ram_used_gb`, `ram_total_gb`, `onnx_providers`, `active_onnx_provider`, `loaded_models`, `status: "ok"`, `role: "edge"`, `auth_enabled`) alongside AMD XDNA 2 runtime fields:
* `npu_profile`: Active quantization/provider profile (e.g., `"fp16_dml"`, `"xdna2_int8_a16w8"`).
* `xdna2_ready`: `true` when `VitisAIExecutionProvider` is loaded and ready inside `.venv-xdna2`.
* `vitisai_available`: `true` if `onnxruntime-vitisai` initialized cleanly.
* `ryzen_ai_install_path`: Discovered AMD Ryzen AI installation folder (e.g., `C:\Program Files\RyzenAI\1.6.1`).
* `supported_npu_profiles`: Registered NPU profile names.

#### `POST /edge/v1/depth`
Runs lightweight ONNX monocular depth estimation (`depth-v2-small-onnx`) and returns `EdgeInferenceResponse`.
* **Form fields**: `file` (image), `ternary_compress` (bool, default `false`), `ternary_ecc` (bool, default `false`), `stream_mode` (string, default `"legacy"`, or `"hybrid"`).
* **Encoding**: `"ternary_5trit"` when `ternary_compress=true` with `stream_mode="legacy"` (default backward-compatible mode), `"hybrid_f16_ternary"` (`> 88 dB` lossless-grade delta+residual stream) when `ternary_compress=true` and `stream_mode="hybrid"`, `"float32_b64"`, or `"float16_b64"` when `ternary_compress=false`.

```bash
curl -X POST http://microdesktop:8091/edge/v1/depth \
  -H "X-Ternary-Key: $TERNARY_EDGE_API_KEY" \
  -F "file=@examples/sample_scenes/studio_sculpture.png" \
  -F "ternary_compress=true"
```

#### `POST /edge/v1/segment`
Runs foreground alpha matting (`birefnet-onnx` if cached, else `depth-saliency-fallback`) and returns `EdgeInferenceResponse` with `encoding: "uint8_b64"` (0–255 grayscale alpha mask).

---

## 3. WebSocket Protocols

### `WS /ws/telemetry` (Dashboard & Monitoring)
* **Server → Client**:
  * Every `2.0s`: `{"event": "cluster_snapshot", "cluster": <ClusterSnapshot>}`
  * Real-time `JobEvent` broadcasts: `job_started`, `job_stage`, `job_completed`, `job_failed`, `batch_completed`, `node_state_changed`.
* **Client → Server**:
  * `{"command": "probe"}` — Forces immediate cluster probe and replies with a fresh `cluster_snapshot`.

### `WS /ws/unity` (Unity URP & Meta Quest 3)
* **On connect**, server immediately sends:
  ```json
  { "event": "connected", "service": "TernaryUnityAI", "version": "2.0.0", "cluster": { ... } }
  ```
* **Server → Client Broadcasts**: `job_started`, `job_completed`, `job_failed`, `node_state_changed`.
* **Client → Server Commands**:

| Command Payload | Server Response |
| :--- | :--- |
| `{"command": "ping"}` | `{"event": "pong", "version": "2.0.0"}` |
| `{"command": "status"}` *(or `"nodes"`)* | `{"event": "cluster_snapshot", "cluster": <ClusterSnapshot>}` |
| `{"command": "probe"}` | Forces remote probe and returns `cluster_snapshot` |
| `{"command": "reconstruct_sample", "sample": "studio_sculpture", "quality": "balanced", "routing_policy": "auto", "depth_scale": 1.0, "isolate_foreground": false, "ternary_compress": true}` | `{"event": "reconstruct_result", "result": <ReconstructResponse>}` |
| `{"command": "reconstruct", "image_b64": "<base64>", "source_name": "quest_cam.png", "quality": "fast", "routing_policy": "auto"}` | `{"event": "reconstruct_result", "result": <ReconstructResponse>}` |

---

## 4. Optional Legacy ZeroMQ Bridge (`tcp://*:5555`)

Enable with `ternary-ai serve --enable-zmq` (or `enable_zmq: true` in `config/cluster.yaml`). Listens on a ZeroMQ `REP` socket and accepts UTF-8 JSON objects forwarded into `DistributedScheduler`:

```json
// Ping / health check
{ "command": "ping" }

// List cluster nodes
{ "command": "nodes" }

// Reconstruct from base64 or local file path
{
  "command": "reconstruct",
  "image_b64": "<base64-png>",
  "quality": "balanced",
  "routing_policy": "auto",
  "depth_scale": 1.0,
  "discontinuity_threshold": 0.08,
  "isolate_foreground": false,
  "ternary_compress": true,
  "ternary_ecc": false
}
```
Returns `{"status": "completed", "result": <ReconstructResponse>}` (or `{"status": "error", "error": "..."}`).
