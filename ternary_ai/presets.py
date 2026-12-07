"""YAML/JSON Reconstruction Preset & Custom Profile Manager for TernaryUnityAI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_ALIAS_MAP: dict[str, str] = {
    "landscape": "scene",
    "product": "prop",
    "object_360": "prop",
    "fast": "draft",
}


class PresetParams(BaseModel):
    """Validated reconstruction settings encapsulated inside a Studio preset profile."""

    scene_preset: Literal["auto", "portrait", "landscape", "object_360", "general"] = "auto"
    quality: Literal["fast", "balanced", "high", "ultra"] = "balanced"
    routing_policy: Literal["auto", "prefer_edge", "local_gpu", "local_cpu"] = "auto"
    depth_scale: float = Field(default=1.0, ge=0.2, le=5.0)
    fov_deg: float = Field(default=55.0, ge=20.0, le=120.0)
    max_grid: int = Field(default=384, ge=64, le=512)
    discontinuity_threshold: float = Field(default=0.08, ge=0.005, le=0.5)
    smooth_iters: int = Field(default=2, ge=0, le=10)
    isolate_foreground: bool = False
    fast_portrait: bool = False
    oblique_synthesis: bool = True
    full_360: bool = False
    auto_repair: bool = True
    ternary_compress: bool = True
    ternary_ecc: bool = False


class PresetProfile(BaseModel):
    """Named reconstruction profile (either built-in YAML preset or saved custom profile)."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    badge: str = Field(default="Custom", max_length=32)
    builtin: bool = False
    short_summary: str = ""
    status_hint: str = ""
    params: PresetParams = Field(default_factory=PresetParams)


class PresetDiff(BaseModel):
    """Comparison between active UI/request settings and a named preset baseline."""

    preset_id: str
    preset_name: str
    is_custom: bool
    changed_fields: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _fallback_builtins() -> list[PresetProfile]:
    return [
        PresetProfile(
            id="portrait",
            name="Natural Portrait",
            badge="Portrait",
            builtin=True,
            short_summary="Faces, headshots, and people with zero-hole sculpted relief.",
            status_hint="Portrait mode: calibrated 1.0x relief and seamless background.",
            params=PresetParams(scene_preset="portrait", quality="high", depth_scale=1.0, discontinuity_threshold=0.08),
        ),
        PresetProfile(
            id="scene",
            name="Room / Landscape",
            badge="Landscape",
            builtin=True,
            short_summary="Rooms, architecture, and wide vistas.",
            status_hint="Landscape mode: metric 3D projection.",
            params=PresetParams(scene_preset="landscape", quality="high", depth_scale=1.25, discontinuity_threshold=0.14),
        ),
        PresetProfile(
            id="prop",
            name="Isolated 3D Prop",
            badge="360° Prop",
            builtin=True,
            short_summary="Products, sculptures, or snipped items in full 360°.",
            status_hint="Isolated 360° Prop mode.",
            params=PresetParams(
                scene_preset="object_360",
                quality="high",
                depth_scale=1.05,
                discontinuity_threshold=0.06,
                isolate_foreground=True,
                full_360=True,
            ),
        ),
        PresetProfile(
            id="draft",
            name="Quick Draft",
            badge="Fast Draft",
            builtin=True,
            short_summary="Rapid edge-offloaded previews.",
            status_hint="Quick Draft mode.",
            params=PresetParams(scene_preset="auto", quality="fast", max_grid=256, discontinuity_threshold=0.10),
        ),
    ]


def _default_config_dir() -> Path:
    candidates = [
        Path(__file__).resolve().parents[1] / "config",
        Path.cwd() / "config",
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return candidates[0]


def _slugify(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip().lower()).strip("_")
    return slug[:64] or "custom_profile"


class PresetStore:
    """Manages built-in YAML presets and persistent user-defined JSON profiles."""

    def __init__(
        self,
        *,
        presets_yaml: Path | None = None,
        custom_json: Path | None = None,
    ) -> None:
        cfg_dir = _default_config_dir()
        self.presets_yaml = presets_yaml or (cfg_dir / "presets.yaml")
        self.custom_json = custom_json or (cfg_dir / "custom_presets.json")
        self._builtins: dict[str, PresetProfile] = {}
        self._customs: dict[str, PresetProfile] = {}
        self.reload()

    def reload(self) -> None:
        self._builtins.clear()
        loaded = False
        if self.presets_yaml.is_file():
            try:
                raw = yaml.safe_load(self.presets_yaml.read_text(encoding="utf-8")) or {}
                items = raw.get("presets", []) if isinstance(raw, dict) else []
                for item in items:
                    prof = PresetProfile.model_validate({**item, "builtin": True})
                    self._builtins[prof.id] = prof
                loaded = bool(self._builtins)
            except Exception:
                self._builtins.clear()
        if not loaded:
            for prof in _fallback_builtins():
                self._builtins[prof.id] = prof

        self._customs.clear()
        if self.custom_json.is_file():
            try:
                raw_c = json.loads(self.custom_json.read_text(encoding="utf-8"))
                items_c = raw_c.get("presets", []) if isinstance(raw_c, dict) else []
                for item in items_c:
                    prof = PresetProfile.model_validate({**item, "builtin": False})
                    if prof.id not in self._builtins:
                        self._customs[prof.id] = prof
            except Exception:
                self._customs.clear()

    def _persist_customs(self) -> None:
        self.custom_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"presets": [p.model_dump() for p in self._customs.values()]}
        self.custom_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_presets(self) -> list[PresetProfile]:
        return [*self._builtins.values(), *self._customs.values()]

    def get_preset(self, preset_id: str) -> PresetProfile | None:
        key = _ALIAS_MAP.get(preset_id, preset_id)
        return self._builtins.get(key) or self._customs.get(key)

    def save_custom(self, profile: PresetProfile) -> PresetProfile:
        cid = _slugify(profile.id or profile.name)
        if cid in self._builtins or cid in _ALIAS_MAP:
            raise ValueError(f"Cannot overwrite built-in preset id '{cid}'")
        clean = profile.model_copy(update={"id": cid, "builtin": False})
        self._customs[cid] = clean
        self._persist_customs()
        return clean

    def delete_custom(self, preset_id: str) -> bool:
        key = _ALIAS_MAP.get(preset_id, preset_id)
        if key in self._builtins:
            raise ValueError(f"Cannot delete built-in preset '{key}'")
        if key not in self._customs:
            return False
        del self._customs[key]
        self._persist_customs()
        return True

    def diff_params(self, preset_id: str, candidate: dict[str, Any]) -> PresetDiff:
        prof = self.get_preset(preset_id)
        if prof is None:
            raise KeyError(f"Preset '{preset_id}' not found")
        base_dict = prof.params.model_dump()
        changed: dict[str, dict[str, Any]] = {}
        for k, base_val in base_dict.items():
            if k not in candidate or candidate[k] is None:
                continue
            cand_val = candidate[k]
            if isinstance(base_val, float):
                try:
                    differs = abs(float(cand_val) - base_val) > 1e-4
                except (TypeError, ValueError):
                    differs = True
            else:
                differs = cand_val != base_val
            if differs:
                changed[k] = {"preset": base_val, "current": cand_val}
        return PresetDiff(
            preset_id=prof.id,
            preset_name=prof.name,
            is_custom=bool(changed),
            changed_fields=changed,
        )
