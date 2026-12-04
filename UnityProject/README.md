# TernaryUnityAI — Unity URP + Meta Quest 3 Client

This folder contains the Unity 2022.3 LTS / Unity 6 Universal Render Pipeline (URP) client for **TernaryUnityAI v2**, connecting to the distributed `cyberpowerpc` (RTX 5070) + `microdesktop` (Ryzen AI NPU/iGPU) backend for live 2D-to-3D `.glb` mesh reconstruction, stylized URP VR shaders, and Quest 3 OpenXR / XR Hands interaction.

## Requirements

- **Unity**: `2022.3.50f1` (LTS) or **Unity 6** (`6000.0+`). Packages in `Packages/manifest.json` resolve from the official Unity Registry (`com.unity.cloud.gltfast`, `com.unity.xr.openxr`, `com.unity.xr.hands`, `com.unity.render-pipelines.universal`, `com.unity.inputsystem`, `com.unity.textmeshpro`, `com.unity.timeline`, `com.unity.nuget.newtonsoft-json`).
- **Target Hardware**: PC VR / Desktop preview or **Meta Quest 3 / 3S** (Android, ARM64, Vulkan).
- **Backend Server**: Running `ternary-ai serve` on `cyberpowerpc` (default `http://cyberpowerpc:8080`, configurable over LAN or Tailscale).

## Quick Setup in Unity Editor

1. **Open Project**: Add `UnityProject/` in Unity Hub and open with Unity `2022.3.50f1` or Unity 6.
2. **Assign App Icons**:
   - In **Project Settings → Player → Icon**, assign:
     - Default Icon: `Assets/Icons/TernaryUnityAI_Icon_512.png`
     - Secondary / Adaptive Icon layer: `Assets/Icons/TernaryUnityAI_Icon_256.png`
3. **Configure URP & Quest 3 XR**:
   - **Project Settings → Graphics**: Assign a URP Pipeline Asset (Linear color space, HDR off for Quest 3 performance, MSAA 4x, SRP Batcher enabled). Enable *Depth Texture* on the URP Asset if you want soft geometry depth-fade on `HolographicURP.shader`.
   - **Project Settings → XR Plug-in Management**:
     - Enable **OpenXR** for both Desktop and Android tabs.
     - Under **OpenXR → Features**, enable **Meta Quest Support**, **Hand Tracking Subsystem**, **Meta Hand Tracking Aim**, and **Oculus Touch Controller Profile**.
     - Set **Stereo Rendering Mode** to **Single Pass Instanced / Multiview**.
   - **Project Settings → Player → Android**:
     - Graphics API: **Vulkan** (primary), **Linear** color space, **IL2CPP** scripting backend, **ARM64** target architecture.
     - Set *Active Input Handling* to **Input System Package (New)** (or *Both*).
4. **Scene Wiring**:
   - Create an empty GameObject `TernaryClusterManager` and attach `TernaryApiClient` (`TernaryUnityAI` namespace). Set `Server Base Url` to your `cyberpowerpc` LAN or Tailscale address (e.g., `http://cyberpowerpc:8080`).
   - Create a `MeshStage` GameObject (positioned ~1.5 m in front of the XR Origin at eye level) and attach `DistributedMeshLoader`, `DepthAnimator`, and `QuestXRController`.
   - Assign materials using `TernaryUnityAI/HolographicURP` and `TernaryUnityAI/ToonURP` to `DistributedMeshLoader` for live shader switching (PBR ↔ Holographic ↔ Toon).
   - Create a World-Space Canvas (`~1.2 m` distance, `0.001` scale) with TextMeshProUGUI fields and attach `ClusterHudOverlay` linked to `TernaryApiClient`.

## Included Assets

| Path | Description |
| --- | --- |
| `Packages/manifest.json` | Clean URP + OpenXR + XR Hands + glTFast + InputSystem + TMP + Newtonsoft manifest |
| `Assets/Shaders/HolographicURP.shader` | URP HLSL hologram shader with Fresnel rim, scanlines, chromatic pulse, soft depth-fade, SRP Batcher & Single-Pass Instanced VR stereo |
| `Assets/Shaders/ToonURP.shader` | URP HLSL cel-shaded shader with `GetMainLight()`, `SampleSH()` ambient, safe specular, rim glow, SRPDefaultUnlit ink outline & VR stereo |
| `Assets/Scripts/TernaryApiClient.cs` | Async `UnityWebRequest` REST client + native `ClientWebSocket` (`/ws/unity`) with routing policy & quality presets |
| `Assets/Scripts/DistributedMeshLoader.cs` | Runtime `.glb` importer via `GLTFast.GltfImport` with procedural depth-mesh fallback, material switcher & VR auto-centering |
| `Assets/Scripts/DepthAnimator.cs` | Procedural orbit, Vertigo dolly-zoom, parallax breathing, and Unity Timeline (`PlayableDirector`) hook |
| `Assets/Scripts/QuestXRController.cs` | Quest 3 OpenXR controller + XR Hands pinch-rotate/scale, grab-reposition, trigger actions, snap-turn & comfort vignette |
| `Assets/Scripts/ClusterHudOverlay.cs` | Zero-GC-allocation VR World-Space HUD displaying `cyberpowerpc` RTX 5070 + `microdesktop` NPU status, latency & ternary compression ratio |
| `Assets/Icons/TernaryUnityAI_Icon_512.png` | Primary 512×512 app icon slot |
| `Assets/Icons/TernaryUnityAI_Icon_256.png` | Secondary 256×256 app icon slot |
