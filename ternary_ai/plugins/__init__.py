"""Extensible plugin & lifecycle hook primitives for TernaryUnityAI."""

from ternary_ai.plugins.hooks import HookContext, HookStage, PipelineHookRegistry, RegisteredHook

__all__ = [
    "HookContext",
    "HookStage",
    "PipelineHookRegistry",
    "RegisteredHook",
]
