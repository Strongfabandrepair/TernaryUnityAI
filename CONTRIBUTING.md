# Contributing to TernaryUnityAI

Thank you for your interest in contributing to **TernaryUnityAI v2.0**! Whether you are improving the Balanced Ternary Core, optimizing ONNX / PyTorch inference, extending the Web Studio UI, or polishing Meta Quest 3 URP shaders, this guide will help you get started smoothly.

---

## 1. Development Environment Setup

1. **Fork & Clone**:
   ```powershell
   git clone https://github.com/<your-username>/TernaryUnityAI.git
   cd TernaryUnityAI
   ```
2. **Create an Isolated Python 3.12 Virtual Environment** (never mix `onnxruntime` and `onnxruntime-directml` in the same venv):
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python .\.venv\Scripts\python.exe -r requirements-gpu.txt
   uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]" --no-deps
   ```
   *(If you do not have an NVIDIA GPU, install CPU PyTorch instead of `cu128`.)*
3. **Verify Your Environment**:
   ```powershell
   .\.venv\Scripts\python.exe -m ternary_ai doctor
   ```

---

## 2. Running Tests & Linting

Run the full pytest suite before opening a pull request:

```powershell
# Run all tests (TernaryCore, AI Pipeline, Distributed Server & Scheduler)
.\.venv\Scripts\python.exe -m pytest -v

# Run individual test modules
.\.venv\Scripts\python.exe -m pytest tests/test_ternary_core.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_ai_pipeline.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_distributed.py -v
```

Lint and format Python code with **Ruff** (configured in `pyproject.toml`, line length `100`, target Python `3.12`):

```powershell
.\.venv\Scripts\ruff.exe check ternary_ai tests
```

---

## 3. Code & Security Conventions

### Python (`ternary_ai/`)
* Use `from __future__ import annotations`, full type hints, and Pydantic v2 models for API schemas.
* Keep `ternary_ai/ternary_core/` self-contained with zero heavy ML/FastAPI imports so it remains independently testable and fast.
* **Cluster RPC Proxy Safety**: All `httpx.AsyncClient` instances communicating with LAN or Tailscale cluster peers **must** set `trust_env=False` so local outbound proxies never hijack node-to-node traffic.
* **No Secrets or Personal IPs**: Never commit API keys, tokens, `.env` files, `config/cluster.yaml`, or private LAN IP addresses. Use `TERNARY_*` environment variables and `config/cluster.example.yaml`.
* **No Binary Blobs or Model Weights**: Keep `models/`, `outputs/`, `.venv/`, and Unity `Library/`/`Temp/` out of git (enforced by `.gitignore`).

### Unity C# (`UnityProject/Assets/Scripts/`)
* Place scripts inside `namespace TernaryUnityAI` with clean XML docstrings.
* Support both glTFast and `#if TERNARY_NO_GLTFAST` fallback paths when modifying mesh loading.
* Avoid per-frame heap allocations in XR update loops (`ClusterHudOverlay.cs` uses reusable `StringBuilder` + `TMP_Text.SetText`).
* Keep API payloads strictly aligned with `ternary_ai/distributed/schemas.py` and `ternary_ai/server/app.py`.

### URP HLSL Shaders (`UnityProject/Assets/Shaders/`)
* Target **Universal Render Pipeline (URP)** HLSL (`Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl`)—never legacy Built-in RP `CGPROGRAM`/`UnityCG.cginc`.
* Include `"RenderPipeline" = "UniversalPipeline"` and valid URP `LightMode` tags (`UniversalForward`, `SRPDefaultUnlit`, `ShadowCaster`, `DepthOnly`).
* Place **100% of material properties** inside `CBUFFER_START(UnityPerMaterial) ... CBUFFER_END` to preserve SRP Batcher compatibility.
* Include Single-Pass Instanced VR stereo macros (`UNITY_VERTEX_INPUT_INSTANCE_ID`, `UNITY_VERTEX_OUTPUT_STEREO`, `UNITY_SETUP_INSTANCE_ID`, `UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO`, `UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX`) in every shader pass so Meta Quest 3 multiview rendering never breaks.
* Guard `pow()` bases with `saturate()` to avoid NaNs on mobile Vulkan GPUs.

---

## 4. Submitting a Pull Request

1. Create a focused feature branch (`git checkout -b feat/your-feature`).
2. Add or update unit tests covering your changes.
3. Verify `pytest -v` passes with zero regressions and `git status` contains no untracked build/model/output artifacts.
4. Open a Pull Request describing the motivation, behavior changes, and verification steps performed.
