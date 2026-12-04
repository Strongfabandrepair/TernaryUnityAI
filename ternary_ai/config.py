"""Cluster configuration using Pydantic Settings with YAML + environment variable overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ClusterSettings(BaseSettings):
    """Runtime settings for the TernaryUnityAI v2 orchestrator and edge worker."""

    model_config = SettingsConfigDict(
        env_prefix="TERNARY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="0.0.0.0", description="Orchestrator bind host")
    port: int = Field(default=8080, ge=1, le=65535, description="Orchestrator HTTP/WS port")

    edge_host_lan: str | None = Field(
        default=None,
        description="Optional direct LAN hostname/IP for the remote edge worker (tried first)",
    )
    edge_host_tailscale: str = Field(
        default="microdesktop",
        description="Tailscale MagicDNS hostname/IP for the remote edge worker",
    )
    edge_port: int = Field(default=8091, ge=1, le=65535, description="Remote edge worker HTTP port")
    edge_api_key: str | None = Field(
        default=None,
        description="Optional shared API key for edge RPC (set via TERNARY_EDGE_API_KEY)",
    )

    routing_policy: Literal["auto", "prefer_edge", "local_gpu", "local_cpu"] = Field(
        default="auto",
        description="Distributed scheduler routing policy",
    )
    default_quality: Literal["fast", "balanced", "high"] = Field(
        default="balanced",
        description="Default depth & 3D reconstruction quality tier",
    )

    models_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "models",
        description="Directory for cached ONNX and Hugging Face models",
    )
    outputs_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "outputs",
        description="Directory for generated 3D meshes and preview artifacts",
    )

    enable_zmq: bool = Field(
        default=False,
        description="Enable optional legacy ZeroMQ REQ/REP bridge for older Unity scripts",
    )
    zmq_port: int = Field(default=5555, ge=1, le=65535, description="Legacy ZeroMQ bind port")

    edge_timeout_s: float = Field(
        default=2.0,
        gt=0.0,
        description="Timeout in seconds for edge node health checks and fast RPCs",
    )
    heartbeat_interval_s: float = Field(
        default=5.0,
        gt=0.1,
        description="Interval in seconds between remote node heartbeats",
    )

    @field_validator("edge_host_lan", "edge_api_key", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("models_dir", "outputs_dir", mode="before")
    @classmethod
    def _resolve_path(cls, value: Any) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @property
    def edge_endpoints(self) -> list[str]:
        """Ordered candidate edge worker base URLs (LAN first if configured, then Tailscale)."""
        endpoints: list[str] = []
        for host in (self.edge_host_lan, self.edge_host_tailscale):
            if host:
                cleaned = host.strip()
                if cleaned.startswith(("http://", "https://")):
                    url = cleaned.rstrip("/")
                else:
                    url = f"http://{cleaned}:{self.edge_port}"
                if url not in endpoints:
                    endpoints.append(url)
        return endpoints

    def ensure_directories(self) -> None:
        """Create models and outputs directories if they do not exist."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


def _discover_default_config() -> Path | None:
    env_cfg = os.environ.get("TERNARY_CONFIG")
    if env_cfg:
        return Path(env_cfg)
    candidates = [
        Path.cwd() / "config" / "cluster.yaml",
        PROJECT_ROOT / "config" / "cluster.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_settings(config_path: Path | str | None = None) -> ClusterSettings:
    """Load `ClusterSettings` from optional YAML file with `TERNARY_*` env var precedence.

    Precedence (highest to lowest):
      1. Environment variables (`TERNARY_*`)
      2. Explicit or discovered YAML configuration file
      3. Built-in defaults
    """
    yaml_data: dict[str, Any] = {}
    resolved_path: Path | None
    if config_path is not None:
        resolved_path = Path(config_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Cluster config file not found: {resolved_path}")
    else:
        resolved_path = _discover_default_config()

    if resolved_path is not None and resolved_path.is_file():
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if raw is not None:
            if not isinstance(raw, dict):
                raise ValueError(f"Expected YAML mapping in {resolved_path}, got {type(raw).__name__}")
            yaml_data = raw

    # Remove keys from yaml_data that are explicitly provided via TERNARY_* env vars
    # so environment variables always win over YAML file entries.
    env_upper = {k.upper() for k in os.environ}
    filtered_yaml = {
        key: val
        for key, val in yaml_data.items()
        if f"TERNARY_{str(key).upper()}" not in env_upper
    }
    return ClusterSettings(**filtered_yaml)
