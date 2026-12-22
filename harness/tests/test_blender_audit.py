"""Syntax check and headless Blender regression tests for `blender_audit.py` and `minimal_check`."""

from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

from harness4d.check import compare_payload_motion, run_check4d, run_interaction_pass, summarize_interactions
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
def test_supported_transport_releases_a_keyed_body_between_open_pads(tmp_path: Path) -> None:
    pytest.importorskip("manifold3d")
    from harness4d.check import validate_pickup, validate_supported_transport

    path = tmp_path / "slide.blend"
    script = tmp_path / "slide.py"
    script.write_text(
        """import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 9
scene.render.fps = 24
for name, x in [('block', 0.), ('left', -.075), ('right', .075)]:
    bpy.ops.mesh.primitive_cube_add(size=.04, location=(x, 0., .02))
    obj = bpy.context.object
    obj.name = name
    for frame, y in ((1, 0.), (9, .06)):
        obj.location.y = y
        obj.keyframe_insert(data_path='location', frame=frame)
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
""",
        encoding="utf-8",
    )
    subprocess.run([
        PATHS.blender_bin, "-b", "-t", "1", "--factory-startup", "--disable-autoexec",
        "--python-exit-code", "2", "-P", str(script), "--", str(path),
    ], check=True)
    spec = dict(groups=[["block"], ["left", "right"]], grasps=[["block", "left", "right"]], windows=[list(range(2, 10))])
    original = validate_pickup(path, tmp_path, spec, context=True, floor_z=0.0)
    assert original["records"][0]["status"] == "unavailable"
    for mounted in [False, True]:
        record = validate_supported_transport(path, tmp_path / str(mounted), spec, floor_z=0.0, overlap_limit_mm3=10,
                                              mounted=mounted)
        row = record["records"][0]
        assert row["travel_window"]["truncated"] and row["travel_window"]["rise_mm"] < 0.1
        assert row["travel_window"]["travel_mm"] > 45 and row["max_drift_mm"] > 40
        assert row["travel_result"]["measured"] and row["travel_result"]["carried"] is False
        assert row["verified_pickup"] is row["seated_pickup"] is row["passed"] is None
        assert (tmp_path / str(mounted) / "transport.json").is_file()
    assert (tmp_path / "pickup.json").is_file()


@pytest.mark.blender
@pytest.mark.skipif(not HAS_BLENDER, reason="Headless Blender executable not installed.")
def test_merged_islands_are_a_review_hint_and_not_a_pickup(tmp_path: Path) -> None:
    path = tmp_path / "assembly.blend"
    script = tmp_path / "assembly.py"
    script.write_text(
        """import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
links = []
for x, dims in [(-.025, (.018, .018, .18)), (.025, (.018, .018, .18)), (0., (.044, .030, .028))]:
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0., .25))
    obj=bpy.context.object
    obj.scale=dims
    links.append(obj)
for o in links:
    o.select_set(True)
bpy.ops.object.join()
bpy.context.object.name='assembly'
bpy.ops.mesh.primitive_cube_add(size=.1, location=(1., 0., 0.))
bpy.context.object.name='far'
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
    )
    subprocess.run(
        [
            PATHS.blender_bin,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "-P",
            str(script),
            "--",
            str(path),
        ],
        check=True,
    )
    data = run_interaction_pass(path, tmp_path / "check", dict(groups=[["assembly"], ["far"]], grasps=[]))
    assert not data["crossings"] and not data["linked_surfaces"]
    assert not data["contacts"] and not data["probes"]
    (pair,) = data["link_checks"]
    assert pair["internal"] == dict(observed=3, crossing=0, windows=[])
    (shared,) = pair["shared_islands"]
    assert shared["windows"] == [[1, 3]] and shared["crossing"] == 3
    assert not summarize_interactions(data)["internal_conflict"]


@pytest.mark.blender
@pytest.mark.skipif(not HAS_BLENDER, reason="Headless Blender executable not installed.")
def test_opposing_faces_inside_one_assembly(tmp_path: Path) -> None:
    path = tmp_path / "internal.blend"
    script = tmp_path / "internal.py"
    script.write_text(
        """import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 2
for name, pos in [('target', (0., 1., 0.)), ('a', (0., 0., 0.)), ('b', (-.04, .006, .002))]:
    bpy.ops.mesh.primitive_cube_add(size=.016, location=pos)
    bpy.context.object.name = name
pad = scene.objects['b']
for f,x in [(1,-.04),(2,.04)]:
    pad.location.x=x
    pad.keyframe_insert(data_path='location', frame=f)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            PATHS.blender_bin,
            "-b",
            "-t",
            "1",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "-P",
            str(script),
            "--",
            str(path),
        ],
        check=True,
    )
    spec = dict(groups=[["target"], ["a", "b"]], grasps=[["target", "a", "b"]], windows=[[]], floor_z=0.0)
    data = run_interaction_pass(path, tmp_path / "audit", spec, substeps=2, rotation_audit=True)
    assert len(data["payload_motion"]["target"]["centers_mm"]) == 3
    assert compare_payload_motion(data, data, limit_mm=0.0)["passed"]
    summary = summarize_interactions(data)
    assert summary["floor_sweep"]["deep"] == 3
    assert summary["floor_sweep"]["actors"]["target"]["min_mm"] == pytest.approx(-8.0)
    assert not summary["floor_sweep"]["clear"]
    assert data["pad_intersections"] == [dict(pair=["a", "b"], ticks=[1])]
    assert summary["internal_conflict"] and not summary["crossings"]
    if data.get("swept"):
        assert data["rotation"]["clear"] and data["rotation"]["intervals"] == 1
    else:
        assert not data["rotation"]["clear"] and "Missing ipctk" in data["rotation"]["unknown"]
    checked = run_check4d(
        path,
        tmp_path / "frozen",
        no_render=True,
        interaction_contract=spec,
        interaction_substeps=2,
        motion_reference=data,
        motion_budget_mm=0.0,
    )
    frozen = checked["interaction"]["frozen_motion"]
    assert frozen["animation_passed"]
    assert frozen["replays"]["direct"]["passed"] is None
    assert not frozen["passed"] and checked["status"] != "clean"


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
    assert len(clean["sampled_frames"]) == clean["num_frames"]
    assert clean["group_coverage"]["matched"]["evaluated"] == clean["num_frames"]
    assert clean["group_coverage"]["matched"]["crossings"] == 0

    pen = run_check4d(blends_dir / "penetrating.blend", tmp_path / "out_pen", no_render=True)
    assert any(e["kind"] == "SURFACE_PENETRATION" for e in pen["exceptions"])
    assert "contact_sheet_path" not in pen
    from harness4d.check import _attach_contact_views

    _attach_contact_views(pen, {}, blends_dir / "penetrating.blend", tmp_path / "out_pen", PATHS.blender_bin, 60)
    assert pen["interaction"]["contact_view"]["available"]
    assert Path(pen["contact_sheet_path"]).is_file()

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


@pytest.mark.blender
@pytest.mark.skipif(not HAS_BLENDER, reason="Headless Blender executable not installed.")
def test_rigid_packing_preserves_ground_and_leaves_valid_contact(tmp_path: Path) -> None:
    import hashlib

    from harness4d.check import prepare_contact_geometry

    script = tmp_path / "packing.py"
    path = tmp_path / "fixture.blend"
    script.write_text(
        """import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
for name, pos, size in [
    ("base", (0,0,-.01), (.35,.35,.02)),
    ("a", (-.024,0,.025), (.05,.05,.05)),
    ("b", (.020,0,.02), (.04,.04,.04)),
]:
    bpy.ops.mesh.primitive_cube_add(size=1,location=pos)
    o=bpy.context.object
    o.name=name
    o.dimensions=size
bpy.ops.wm.save_as_mainfile(filepath="""
        + repr(str(path))
        + ")"
    )
    subprocess.run(
        [PATHS.blender_bin, "--background", "--factory-startup", "--python-exit-code", "2", "--python", str(script)],
        check=True,
        capture_output=True,
    )
    samples = [[t, [["a", "base"], ["a", "b"]]] for t in range(3)]
    replay = dict(
        blend_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), start=1, samples=3, substeps=1, events=samples
    )
    result = prepare_contact_geometry(
        path, tmp_path / "output", dict(groups=[["base"], ["a"], ["b"]]), layout_from=replay
    )
    accepted = [r for r in result["records"].values() if r["changed"]]
    assert len(accepted) == 1
    pair = accepted[0]
    assert pair["pair"] == ["a", "b"] and pair["mode"] == "tangent"
    assert all(t[2] == 0.0 for t in pair["offsets"])
    assert all("base" in t["after"] for t in pair["supports"])
