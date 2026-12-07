"""Modular lifecycle hook interface for the 2D-to-3D reconstruction pipeline.

Supported stages:
- ``pre_matting``: before foreground segmentation / snip refinement
- ``pre_depth``: after image decode & routing decision, before depth estimation
- ``post_mesh``: immediately after ``MeshBuilder.build`` completes
- ``pre_export``: before emitting the final response & artifact URLs
"""

from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

HookStage = Literal["pre_matting", "pre_depth", "post_mesh", "pre_export"]
VALID_HOOK_STAGES: tuple[HookStage, ...] = ("pre_matting", "pre_depth", "post_mesh", "pre_export")


@dataclass
class HookContext:
    """Mutable context passed to registered pipeline hooks for a job."""

    job_id: str
    stage: HookStage
    request: Any
    rgb: Any | None = None
    depth: Any | None = None
    alpha_mask: Any | None = None
    mesh_result: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


HookCallback = Callable[[HookContext], Any | Awaitable[Any]]


@dataclass
class RegisteredHook:
    """Metadata for one callback attached to a pipeline stage."""

    stage: HookStage
    name: str
    callback: HookCallback
    priority: int = 100
    description: str = ""
    enabled: bool = True

    def summary(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "name": self.name,
            "priority": self.priority,
            "description": self.description,
            "enabled": self.enabled,
        }


class PipelineHookRegistry:
    """Thread-safe / asyncio-friendly ordered registry of reconstruction lifecycle hooks."""

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = strict
        self._hooks: dict[HookStage, list[RegisteredHook]] = defaultdict(list)

    def register(
        self,
        stage: HookStage,
        callback: HookCallback,
        *,
        name: str | None = None,
        priority: int = 100,
        description: str = "",
    ) -> RegisteredHook:
        if stage not in VALID_HOOK_STAGES:
            raise ValueError(f"Unsupported hook stage '{stage}'. Expected one of {VALID_HOOK_STAGES}.")
        hook_name = name or getattr(callback, "__name__", f"hook_{len(self._hooks[stage])}")
        # Replace any existing hook with the same name at this stage
        self._hooks[stage] = [h for h in self._hooks[stage] if h.name != hook_name]
        entry = RegisteredHook(
            stage=stage,
            name=hook_name,
            callback=callback,
            priority=int(priority),
            description=description,
        )
        self._hooks[stage].append(entry)
        self._hooks[stage].sort(key=lambda item: (item.priority, item.name))
        return entry

    def unregister(self, stage: HookStage, name: str) -> bool:
        before = len(self._hooks[stage])
        self._hooks[stage] = [h for h in self._hooks[stage] if h.name != name]
        return len(self._hooks[stage]) < before

    def list_hooks(self, stage: HookStage | None = None) -> list[dict[str, Any]]:
        stages: tuple[HookStage, ...] = (stage,) if stage is not None else VALID_HOOK_STAGES
        out: list[dict[str, Any]] = []
        for st in stages:
            for h in self._hooks.get(st, ()):
                out.append(h.summary())
        return out

    async def run(self, stage: HookStage, ctx: HookContext) -> HookContext:
        ctx.stage = stage
        for entry in list(self._hooks.get(stage, ())):
            if not entry.enabled:
                continue
            try:
                res = entry.callback(ctx)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Lifecycle hook %s@%s failed: %s", entry.name, stage, exc)
                if self.strict:
                    raise
                ctx.warnings.append(f"Plugin hook '{entry.name}' ({stage}) warning: {exc}")
        return ctx
