"""Task-aware automatic scene classifier and heterogeneous model router.

Inspects image geometry, portrait/skin cues, horizon/landscape structure, user
snipping masks, and hardware health across ``cyberpowerpc`` (RTX 5070 12 GB) and
``microdesktop`` (Beelink SER9 Ryzen AI / Radeon 890M DirectML) to pick the
best-suited model for the task at hand:

- **Full 360° Isolated Object / Snipped Prop** -> ``Hunyuan3D-2mini Turbo`` (RTX 5070)
  paired with ``BiRefNet ONNX FP16`` cutout on ``microdesktop``.
- **Landscape / Architecture / Open-World Scene** -> ``Microsoft MoGe-2``
  (``Ruicheng/moge-2-vitl-normal``: metric 3D + native normals + exact camera FOV).
- **Portrait / Person / Fine Hair & Edges** -> ``Apple Depth Pro``
  (``apple/DepthPro-hf``: 1536x1536 metric depth + auto FOV) + parallel ``BiRefNet`` on ``microdesktop``.
- **Fast / Balanced Multitasking (`auto` / `prefer_edge`)** -> ``microdesktop`` DirectML
  (``depth-v2-base-onnx`` for Balanced, ``depth-v2-small-onnx`` for Fast) + ``BiRefNet ONNX``
  so ``cyberpowerpc``'s RTX 5070 stays free for multitasking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .depth_gpu import to_rgb_uint8

ScenePreset = Literal["auto", "portrait", "landscape", "object_360", "general"]
EngineChoice = Literal[
    "edge_onnx_small",
    "edge_onnx_base",
    "depth_v2_gpu",
    "depth_pro",
    "moge2",
    "hunyuan3d_360",
    "local_cpu_onnx",
]


@dataclass(frozen=True)
class RoutingDecision:
    """Transparent routing decision returned with every reconstruction job."""

    requested_scene: ScenePreset
    detected_scene: Literal["portrait", "landscape", "object_360", "general"]
    engine: EngineChoice
    model_label: str
    primary_node: str
    edge_assist: bool
    reason: str


def detect_scene_type(
    rgb: np.ndarray,
    *,
    isolate_foreground: bool = False,
    full_360: bool = False,
    has_snips: bool = False,
) -> tuple[Literal["portrait", "landscape", "object_360", "general"], str]:
    """Fast (<12 ms) heuristic scene classifier using color, skin, sky, and framing cues."""
    img = to_rgb_uint8(rgb)
    h, w = img.shape[:2]

    # Explicit 360° isolated object / snipped prop signal
    if full_360 and (isolate_foreground or has_snips):
        return (
            "object_360",
            "Full 360° + isolated/snipped subject detected — routed to watertight 360° synthesis",
        )

    # Downsample to max 160px for instant <5ms feature inspection
    step_y = max(1, h // 128)
    step_x = max(1, w // 128)
    small = img[::step_y, ::step_x].astype(np.float32) / 255.0
    sh, sw = small.shape[:2]
    r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]

    # 1. Portrait / face-skin presence in upper-middle crop (matches human headshots & 3/4 portraits)
    # Use a fast (~4 ms) OpenCV Haar frontal-face check when available, combined with skin locus
    # (excluding high-saturation sunset/terrain orange bands so landscapes route cleanly to MoGe-2).
    y0, y1 = int(sh * 0.06), max(int(sh * 0.62), 1)
    x0, x1 = int(sw * 0.18), max(int(sw * 0.82), 1)
    rc, gc, bc = r[y0:y1, x0:x1], g[y0:y1, x0:x1], b[y0:y1, x0:x1]
    cb = -0.168736 * rc - 0.331264 * gc + 0.5 * bc + 0.5
    cr = 0.5 * rc - 0.418688 * gc - 0.081312 * bc + 0.5
    sat = np.maximum(np.maximum(rc, gc), bc) - np.minimum(np.minimum(rc, gc), bc)
    skin_mask = (
        (cb >= 0.31)
        & (cb <= 0.49)
        & (cr >= 0.52)
        & (cr <= 0.67)
        & (rc > 0.22)
        & (sat < 0.48)
    )
    skin_ratio = float(skin_mask.mean()) if skin_mask.size else 0.0

    # 2. Landscape / architecture cues: wide aspect OR bright sky/horizon top band
    top_band = small[: max(1, sh // 4), :, :]
    top_luma = float((0.299 * top_band[:, :, 0] + 0.587 * top_band[:, :, 1] + 0.114 * top_band[:, :, 2]).mean())
    bot_band = small[int(sh * 0.65) :, :, :]
    bot_luma = float((0.299 * bot_band[:, :, 0] + 0.587 * bot_band[:, :, 1] + 0.114 * bot_band[:, :, 2]).mean())
    sky_blue_ratio = float(
        ((top_band[:, :, 2] > top_band[:, :, 0] + 0.04) & (top_band[:, :, 2] > 0.42)).mean()
    )
    sunset_sky_ratio = float(
        ((top_band[:, :, 0] > top_band[:, :, 2] + 0.12) & (top_luma > bot_luma + 0.08)).mean()
    )
    # Real sunsets span the top-left & top-right corners (a portrait forehead stays centered)
    corner_w = max(1, sw // 5)
    top_corners = np.concatenate([top_band[:, :corner_w, :], top_band[:, -corner_w:, :]], axis=1)
    sunset_corners = float((top_corners[:, :, 0] > top_corners[:, :, 2] + 0.12).mean())
    if sunset_corners < 0.35:
        sunset_sky_ratio = 0.0

    face_detected = False
    try:
        import cv2

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(cascade_path)
        if not clf.empty():
            gray = cv2.cvtColor((small * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(18, 18))
            face_detected = len(faces) > 0
    except Exception:
        face_detected = False

    # Border uniformity check (studio product shot on clean backdrop)
    border = np.concatenate(
        [small[0, :, :], small[-1, :, :], small[:, 0, :], small[:, -1, :]], axis=0
    )
    border_std = float(border.std())
    aspect = w / max(float(h), 1.0)

    if face_detected or (aspect <= 1.05 and skin_ratio >= 0.12 and sunset_sky_ratio < 0.25 and sky_blue_ratio < 0.25):
        return (
            "portrait",
            f"Human portrait/subject detected ({'face' if face_detected else f'skin {skin_ratio:.0%}'}) — prioritizing sharp hair/face boundaries",
        )

    if isolate_foreground and border_std < 0.11 and full_360:
        return (
            "object_360",
            "Clean isolated object framing detected — routed to generative 360° mesh",
        )

    if (aspect >= 1.25 and not face_detected) or (
        (sky_blue_ratio >= 0.22 or sunset_sky_ratio >= 0.25) and top_luma > bot_luma + 0.06
    ):
        return (
            "landscape",
            "Wide scene / landscape / architectural framing detected — prioritizing metric geometry & surface normals",
        )

    return (
        "general",
        "General 3D scene framing detected — balanced depth + layered relief",
    )


def decide_model_routing(
    rgb: np.ndarray,
    *,
    scene_preset: ScenePreset = "auto",
    quality: str = "balanced",
    routing_policy: str = "auto",
    isolate_foreground: bool = False,
    full_360: bool = False,
    has_snips: bool = False,
    edge_healthy: bool = False,
    moge2_available: bool = False,
    gen3d_available: bool = False,
    depth_pro_available: bool = True,
    fast_portrait: bool = False,
    low_vram_guard: bool = False,
    primary_node_id: str = "cyberpowerpc",
    edge_node_id: str = "microdesktop",
) -> RoutingDecision:
    """Choose the optimal model and compute node for the exact scene & hardware state."""
    if scene_preset == "auto":
        detected, scene_reason = detect_scene_type(
            rgb,
            isolate_foreground=isolate_foreground,
            full_360=full_360,
            has_snips=has_snips,
        )
    else:
        detected = scene_preset  # type: ignore[assignment]
        scene_reason = f"User selected '{scene_preset}' scene mode"

    # 1. Local CPU override
    if routing_policy == "local_cpu":
        return RoutingDecision(
            requested_scene=scene_preset,
            detected_scene=detected,
            engine="local_cpu_onnx",
            model_label="Depth-Anything-V2-Small ONNX (CPU)",
            primary_node=primary_node_id,
            edge_assist=False,
            reason=f"{scene_reason}; policy forced local CPU",
        )

    # 2. Explicit or auto True 360° Generative Isolated Object (Hunyuan3D-2mini Turbo on RTX 5070)
    want_gen3d = (
        detected == "object_360"
        and gen3d_available
        and routing_policy != "prefer_edge"
        and (
            scene_preset == "object_360"
            or (full_360 and (isolate_foreground or has_snips) and quality in ("high", "ultra"))
        )
    )
    if want_gen3d:
        return RoutingDecision(
            requested_scene=scene_preset,
            detected_scene="object_360",
            engine="hunyuan3d_360",
            model_label="Hunyuan3D-2mini Turbo (True 360° Mesh)",
            primary_node=primary_node_id,
            edge_assist=edge_healthy and routing_policy == "auto",
            reason=(
                f"{scene_reason} → Hunyuan3D-2mini Turbo on {primary_node_id} RTX 5070"
                + (f" + BiRefNet cutout on {edge_node_id}" if (edge_healthy and routing_policy == "auto") else "")
            ),
        )

    # 3. Edge-first multitasking offload for Fast & Balanced (or Prefer Edge)
    # Note: if user explicitly picked Landscape or Portrait at High/Ultra, we run SOTA GPU models below.
    if routing_policy == "prefer_edge" or (
        routing_policy == "auto"
        and quality in ("fast", "balanced")
        and scene_preset not in ("landscape", "object_360")
    ):
        if edge_healthy:
            if quality == "fast":
                return RoutingDecision(
                    requested_scene=scene_preset,
                    detected_scene=detected,
                    engine="edge_onnx_small",
                    model_label="Depth-Anything-V2-Small ONNX FP16 (Edge)",
                    primary_node=edge_node_id,
                    edge_assist=True,
                    reason=f"Fast tier offloaded to {edge_node_id} DirectML so {primary_node_id} stays free",
                )
            want_seg = bool(isolate_foreground or full_360 or has_snips)
            seg_note = "Base ONNX + BiRefNet" if want_seg else "Base ONNX"
            return RoutingDecision(
                requested_scene=scene_preset,
                detected_scene=detected,
                engine="edge_onnx_base",
                model_label="Depth-Anything-V2-Base ONNX FP16 (Edge)",
                primary_node=edge_node_id,
                edge_assist=True,
                reason=f"Balanced tier offloaded to {edge_node_id} DirectML ({seg_note}) so {primary_node_id} stays free",
            )

    # 4. Landscape / Architecture / Open-World -> Microsoft MoGe-2 (Metric 3D + Native Normals + FOV)
    if detected == "landscape" and moge2_available and (quality in ("high", "ultra") or scene_preset == "landscape"):
        edge_seg = bool(edge_healthy and routing_policy == "auto" and (isolate_foreground or full_360 or has_snips))
        return RoutingDecision(
            requested_scene=scene_preset,
            detected_scene="landscape",
            engine="moge2",
            model_label="Microsoft MoGe-2 ViT-L (Metric + Normals)",
            primary_node=primary_node_id,
            edge_assist=edge_seg,
            reason=(
                f"{scene_reason} → Microsoft MoGe-2 (metric 3D + native surface normals + camera FOV) on {primary_node_id}"
                + (f" + parallel BiRefNet on {edge_node_id}" if edge_seg else "")
            ),
        )

    # 5. Ultra OR Portrait at High/Ultra -> Apple Depth Pro (1536px metric depth + auto FOV + sharp hair)
    # Honor explicit fast_portrait toggle or automatic low-VRAM headroom guard by falling back
    # to Depth-Anything-V2-Large (~1.5 GB VRAM) so concurrent GPU apps never hit VRAM ceiling.
    bypass_depth_pro = bool(fast_portrait or low_vram_guard)
    if depth_pro_available and not bypass_depth_pro and (quality == "ultra" or (detected == "portrait" and quality == "high")):
        parallel_edge = bool(
            edge_healthy
            and routing_policy == "auto"
            and (detected == "portrait" or isolate_foreground or full_360 or has_snips)
        )
        return RoutingDecision(
            requested_scene=scene_preset,
            detected_scene=detected,
            engine="depth_pro",
            model_label="Apple Depth Pro (1536px Metric + Auto FOV)",
            primary_node=primary_node_id,
            edge_assist=parallel_edge,
            reason=(
                f"{scene_reason} → Apple Depth Pro on {primary_node_id} RTX 5070"
                + (f" + parallel BiRefNet on {edge_node_id}" if parallel_edge else "")
            ),
        )

    # 6. General GPU fallback (or Fast-Portrait / Low-VRAM guard) -> Depth-Anything-V2
    tier_label = {"fast": "Small", "balanced": "Base", "high": "Large", "ultra": "Large"}.get(quality, "Base")
    edge_seg = bool(
        edge_healthy
        and routing_policy == "auto"
        and (detected == "portrait" or isolate_foreground or full_360 or has_snips)
    )
    fallback_note = ""
    if bypass_depth_pro and (quality == "ultra" or detected == "portrait"):
        if fast_portrait and low_vram_guard:
            fallback_note = " (fast-portrait low-VRAM mode + auto low-VRAM headroom guard)"
        elif fast_portrait:
            fallback_note = " (fast-portrait low-VRAM mode)"
        else:
            fallback_note = " (auto low-VRAM headroom guard)"
    return RoutingDecision(
        requested_scene=scene_preset,
        detected_scene=detected,
        engine="depth_v2_gpu",
        model_label=f"Depth-Anything-V2-{tier_label} (CUDA)",
        primary_node=primary_node_id,
        edge_assist=edge_seg,
        reason=(
            f"{scene_reason} → Depth-Anything-V2-{tier_label} on {primary_node_id} RTX 5070{fallback_note}"
            + (f" + parallel BiRefNet on {edge_node_id}" if edge_seg else "")
        ),
    )
