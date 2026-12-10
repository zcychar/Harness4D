"""Generate three tiny synthetic `.blend` scenes for verifying `harness4d check` offline.

Run inside Blender:
    blender --background -noaudio --factory-startup --python harness/examples/minimal_check/generate_samples.py -- --out /tmp/h4d_demo
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy


def _parse_out_dir() -> Path:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    if "--out" in extra:
        return Path(extra[extra.index("--out") + 1]).resolve()
    return Path("./demo_blends").resolve()


def _reset_scene(frame_end: int = 8) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = frame_end
    scene.render.film_transparent = False
    world = bpy.data.worlds.new("World")
    world.use_nodes = False
    world.color = (0.18, 0.20, 0.24)
    scene.world = world

    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -2.0, 0.8)
    cam.rotation_euler = (1.2, 0.0, 0.0)
    scene.camera = cam
    return scene


def _add_cube(coll_name: str, obj_name: str, location: tuple[float, float, float], size: float) -> bpy.types.Object:
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = obj_name
    for old_coll in list(obj.users_collection):
        old_coll.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def main() -> None:
    out_dir = _parse_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean separated entities
    _reset_scene()
    _add_cube("Entity_A", "Cube_A", (-0.30, 0.0, 0.20), 0.25)
    _add_cube("Entity_B", "Cube_B", (0.30, 0.0, 0.20), 0.25)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "clean.blend"))

    # 2. Overlapping penetrating entities
    _reset_scene()
    _add_cube("Entity_A", "Cube_A", (-0.06, 0.0, 0.20), 0.25)
    _add_cube("Entity_B", "Cube_B", (0.06, 0.0, 0.20), 0.25)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "penetrating.blend"))

    # 3. Closed-solid containment (small entity completely enclosed without crossing walls)
    _reset_scene()
    _add_cube("Outer_Solid", "Outer_Box", (0.0, 0.0, 0.30), 0.50)
    _add_cube("Inner_Object", "Inner_Cube", (0.0, 0.0, 0.30), 0.12)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "contained.blend"))

    # 4. Hollow walled shell enclosing an inner object (valid even ray parity)
    _reset_scene()
    outer = _add_cube("Outer_Hollow", "Hollow_Box", (0.0, 0.0, 0.30), 0.50)
    mod = outer.modifiers.new("Wall", type="SOLIDIFY")
    mod.thickness = 0.02
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    top_face = max(outer.data.polygons, key=lambda p: p.center.z)
    top_face.select = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="ONLY_FACE")
    bpy.ops.object.mode_set(mode="OBJECT")
    _add_cube("Inner_Object", "Inner_Cube", (0.0, 0.0, 0.20), 0.12)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "hollow_valid.blend"))

    print(f"Wrote 4 demo scenes to {out_dir}")


if __name__ == "__main__":
    main()
