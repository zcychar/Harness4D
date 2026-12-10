"""Syntax check and headless Blender regression tests for `blender_audit.py` and `minimal_check`."""

from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

from harness4d.check import run_check4d
from harness4d.config import PACKAGE_ROOT, resolve_runtime_paths

PATHS = resolve_runtime_paths()
HAS_BLENDER = Path(PATHS.blender_bin).is_file() or (shutil.which(PATHS.blender_bin) is not None)


def test_standalone_blender_scripts_parse() -> None:
    for rel in (
        "src/harness4d/blender_audit.py",
        "src/harness4d/ref4d_io.py",
        "examples/minimal_check/generate_samples.py",
    ):
        src = (PACKAGE_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel)


@pytest.mark.blender
@pytest.mark.skipif(not HAS_BLENDER, reason="Headless Blender executable not installed.")
def test_minimal_check_samples_end_to_end(tmp_path: Path) -> None:
    gen_script = PACKAGE_ROOT / "examples" / "minimal_check" / "generate_samples.py"
    blends_dir = tmp_path / "blends"
    proc = subprocess.run(
        [PATHS.blender_bin, "--background", "-noaudio", "--factory-startup", "--python", str(gen_script), "--", "--out", str(blends_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    clean = run_check4d(blends_dir / "clean.blend", tmp_path / "out_clean", no_render=True)
    assert clean["status"] == "clean"

    pen = run_check4d(blends_dir / "penetrating.blend", tmp_path / "out_pen", no_render=True)
    assert any(e["kind"] == "SURFACE_PENETRATION" for e in pen["exceptions"])

    cont = run_check4d(blends_dir / "contained.blend", tmp_path / "out_cont", no_render=True)
    assert any(e["kind"] == "SOLID_CONTAINMENT" for e in cont["exceptions"])

    hollow = run_check4d(blends_dir / "hollow_valid.blend", tmp_path / "out_hollow", no_render=True)
    assert hollow["status"] == "clean"
