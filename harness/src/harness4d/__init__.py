"""Harness4D: Minimal, general-purpose 4D perception and physical verification harness."""

from .config import (
    EventSamplingConfig,
    HarnessConfig,
    LoopConfig,
    ModelConfig,
    PerceptionConfig,
    RuntimePaths,
    SandboxConfig,
    VerificationConfig,
    build_headless_blender_env,
    load_config,
    resolve_runtime_paths,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EventSamplingConfig",
    "HarnessConfig",
    "LoopConfig",
    "ModelConfig",
    "PerceptionConfig",
    "RuntimePaths",
    "SandboxConfig",
    "VerificationConfig",
    "build_headless_blender_env",
    "load_config",
    "resolve_runtime_paths",
]
