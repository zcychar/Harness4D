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
        [
            PATHS.blender_bin,
            "--background",
            "-noaudio",
            "--factory-startup",
            "--python",
            str(gen_script),
            "--",
            "--out",
            str(blends_dir),
        ],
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


@pytest.mark.blender
@pytest.mark.skipif(not HAS_BLENDER, reason="Headless Blender executable not installed.")
def test_only_coincident_seams_and_negative_single_shells_are_repaired(tmp_path: Path) -> None:
    from harness4d.check import prepare_contact_geometry

    script = tmp_path / "fixture.py"
    path = tmp_path / "parent.blend"
    script.write_text(
        """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
def mesh(name, faces, seam=False):
    points = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
    if seam:
        points.append(points[0])
        faces = [(4,2,1)] + faces[1:]
    data = bpy.data.meshes.new(name)
    data.from_pydata(points, [], faces)
    data.update()
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, data))
faces = [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
mesh("seam", faces, True)
mesh("inward", [f[::-1] for f in faces])
mesh("open", faces[1:])
mesh("closed", faces)
bpy.ops.wm.save_as_mainfile(filepath="""
        + repr(str(path))
        + ")"
    )
    subprocess.run(
        [PATHS.blender_bin, "--background", "--factory-startup", "--python-exit-code", "2", "--python", str(script)],
        check=True,
        capture_output=True,
    )
    before = path.read_bytes()
    groups = [["seam"], ["inward"], ["open"], ["closed"]]
    result = prepare_contact_geometry(path, tmp_path / "prep", dict(groups=groups))
    records = result["records"]
    assert records["seam"]["welded"] == 1
    assert records["inward"]["reversed"]
    assert not records["open"]["changed"] and not records["closed"]["changed"]
    unchanged = prepare_contact_geometry(tmp_path / "prep/result.blend", tmp_path / "repeat", dict(groups=groups))
    assert unchanged["parent_sha256"] == unchanged["blend_sha256"]
    assert path.read_bytes() == before
