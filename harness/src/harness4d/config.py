"""Environment- and YAML-driven configuration for Harness4D."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.yaml"
DEFAULT_PROMPTS_DIR = PACKAGE_ROOT / "prompts"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_interpolate_env(item) for item in value]
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class ModelConfig:
    name: str = ""
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 4096
    max_image_side: int = 1152


@dataclass(frozen=True)
class SandboxConfig:
    blender_bin: str = "blender"
    exec_timeout_s: float = 240.0
    max_stdout_chars: int = 4000


@dataclass(frozen=True)
class EventSamplingConfig:
    """Configurable strategy and frame counts for initial contact-sheet sampling."""

    strategy: str = "event_window"  # "event_window" | "uniform"
    base_frames: int = 12
    extra_frames: int = 4
    min_frame_gap: int | None = None
    sheet_cols: int = 4

    def __post_init__(self) -> None:
        if self.strategy not in ("event_window", "uniform"):
            raise ValueError(f"Unsupported event sampling strategy: {self.strategy!r}")
        if self.base_frames < 0 or self.extra_frames < 0:
            raise ValueError("base_frames and extra_frames must be non-negative")
        if self.base_frames + self.extra_frames < 1:
            raise ValueError("base_frames + extra_frames must be at least 1")
        if self.min_frame_gap is not None and self.min_frame_gap < 1:
            raise ValueError("min_frame_gap must be >= 1 when specified")
        if self.sheet_cols < 1:
            raise ValueError("sheet_cols must be >= 1")

    @property
    def total_frames(self) -> int:
        return self.base_frames + self.extra_frames


@dataclass(frozen=True)
class PerceptionConfig:
    enabled: bool = True
    prefer_gpu: bool = True
    max_side: int = 512
    foreground_mode: str = "auto"  # "auto" | "uniform_bg" | "salient" | "motion"
    event_sampling: EventSamplingConfig = field(default_factory=EventSamplingConfig)
    max_frames_per_request: int = 32
    enable_on_demand_track: bool = True

    def __post_init__(self) -> None:
        if self.foreground_mode not in ("auto", "uniform_bg", "salient", "motion"):
            raise ValueError(f"Unsupported foreground_mode: {self.foreground_mode!r}")
        if self.max_side < 32:
            raise ValueError("max_side must be >= 32")
        if self.max_frames_per_request < 1:
            raise ValueError("max_frames_per_request must be >= 1")


@dataclass(frozen=True)
class VerificationConfig:
    enabled: bool = True
    no_render: bool = False
    resolution_px: int = 360
    max_eval_frames: int = 48
    penetration_threshold_m: float = 0.005
    check_solid_containment: bool = True
    require_opaque_rgb_world: bool = True
    audit_visual: bool = True
    boundary_contrast_min_dl: float = 5.0
    boundary_contrast_min_dc: float = 8.0
    max_low_contrast_rate: float = 0.18
    support_name_tokens: tuple[str, ...] = (
        "floor",
        "ground",
        "ground_plane",
        "support_plane",
        "backdrop",
        "background",
        "bg",
    )
    enable_entity_lock: bool = True
    entity_lock_threshold: float = 0.22
    timeout_s: float = 180.0


@dataclass(frozen=True)
class LoopConfig:
    max_turns: int = 12
    cost_limit_usd: float = 0.0
    require_verified_sha_for_done: bool = True
    prompt_template: str = "system.md.j2"


@dataclass(frozen=True)
class HarnessConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)


@dataclass(frozen=True)
class RuntimePaths:
    cache_dir: Path
    hf_home: Path
    torch_home: Path
    blender_bin: str


def resolve_blender_bin(configured: str | None = None) -> str:
    candidates = [
        configured or "",
        os.environ.get("BLENDER_BIN", ""),
        shutil.which(configured) if configured else "",
        shutil.which("blender") or "",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return configured or "blender"


def resolve_runtime_paths(blender_bin: str | None = None) -> RuntimePaths:
    cache_dir = Path(os.environ.get("HARNESS4D_CACHE", str(Path.cwd() / "cache"))).expanduser().resolve()
    hf_home = Path(os.environ.get("HF_HOME", str(cache_dir / "hf"))).expanduser().resolve()
    torch_home = Path(os.environ.get("TORCH_HOME", str(cache_dir / "torch"))).expanduser().resolve()
    return RuntimePaths(
        cache_dir=cache_dir,
        hf_home=hf_home,
        torch_home=torch_home,
        blender_bin=resolve_blender_bin(blender_bin),
    )


def build_headless_blender_env(blender_bin: str | None = None) -> dict[str, str]:
    """Build subprocess environment variables for headless Blender execution."""
    paths = resolve_runtime_paths(blender_bin)
    env = os.environ.copy()
    env["BLENDER_BIN"] = paths.blender_bin
    env.setdefault("HF_HOME", str(paths.hf_home))
    env.setdefault("TORCH_HOME", str(paths.torch_home))
    return env


def load_config(path: str | Path | None = None) -> HarnessConfig:
    """Load HarnessConfig from YAML, merging cleanly over package defaults."""
    raw: dict[str, Any] = {}
    if DEFAULT_CONFIG_PATH.is_file():
        raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if path is not None:
        user_raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        raw = _deep_merge(raw, user_raw)
    data = _interpolate_env(raw)

    perc_data = dict(data.get("perception", {}))
    ev_data = dict(perc_data.pop("event_sampling", {}))
    ver_data = dict(data.get("verification", {}))
    if "support_name_tokens" in ver_data:
        ver_data["support_name_tokens"] = tuple(str(t) for t in ver_data["support_name_tokens"])

    return HarnessConfig(
        model=ModelConfig(**data.get("model", {})),
        sandbox=SandboxConfig(**data.get("sandbox", {})),
        perception=PerceptionConfig(event_sampling=EventSamplingConfig(**ev_data), **perc_data),
        verification=VerificationConfig(**ver_data),
        loop=LoopConfig(**data.get("loop", {})),
    )
