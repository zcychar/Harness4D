"""Minimal sandbox execution protocol and local workspace runner."""

from __future__ import annotations

import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import build_headless_blender_env, resolve_blender_bin


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str


class Sandbox(Protocol):
    local_root: Path

    def exec(self, command: str, timeout: float = 240.0) -> ExecResult: ...


class LocalSandbox:
    """Stateless subprocess sandbox scoped to a workspace directory.

    Provides the standard layout expected by the agent prompt (`video/`, `ref_4d/`,
    `scratch/`, `output/`) and places a `blender_run` launcher on `PATH`.
    For untrusted LLM outputs, wrap command execution in a container implementing `Sandbox`.
    """

    def __init__(self, workspace_root: str | Path, *, video_path: Path | None = None, blender_bin: str | None = None) -> None:
        self.local_root = Path(workspace_root).resolve()
        for sub in ("video", "ref_4d", "scratch", "output", ".bin"):
            (self.local_root / sub).mkdir(parents=True, exist_ok=True)
        if video_path is not None and video_path.is_file():
            dst = self.local_root / "video" / "video.mp4"
            if dst.resolve() != video_path.resolve():
                shutil.copy2(video_path, dst)

        self._blender_bin = resolve_blender_bin(blender_bin)
        shim = self.local_root / ".bin" / "blender_run"
        shim.write_text(
            f'#!/usr/bin/env sh\nexec "{self._blender_bin}" --background -noaudio --factory-startup "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)

        self._env = build_headless_blender_env(self._blender_bin)
        self._env["HARNESS4D_WORKSPACE"] = str(self.local_root)
        self._env["HARNESS4D_REF_DIR"] = str(self.local_root / "ref_4d")
        self._env["PATH"] = f"{self.local_root / '.bin'}:{self._env.get('PATH', '')}"

    def exec(self, command: str, timeout: float = 240.0) -> ExecResult:
        rewritten = command.replace("/workspace/", f"{self.local_root}/").replace("/workspace", str(self.local_root))
        try:
            proc = subprocess.run(
                ["bash", "-lc", rewritten],
                cwd=self.local_root,
                env=self._env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                returncode=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"Command timed out after {timeout:.1f}s.",
            )
