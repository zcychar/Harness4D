"""Headless Blender full-timeline physical & orthographic/camera inspection script.

Executed inside Blender (`blender --background scene.blend --python blender_check_4d.py -- ...`).
Implements universal, zero-dataset-heuristic solid mechanics checks across `[frame_start..frame_end]`:
1. Collection-aware `EntityGroup` discovery: exempts static multi-primitive assembly seams within
   a group while automatically checking moving/articulated sub-parts within a group.
2. Surface penetration (`BVHTree.overlap` + true bilateral/interior depth, distinguishing `<5mm`
   grazing contact from real interpenetration, working on both closed solids and thin sheets).
3. Topological 6-ray Jordan-Brouwer parity check (`SOLID_CONTAINMENT`): catches modeling a hollow
   cup/box as a closed solid cylinder around an inner object, while cleanly passing hollow `Solidify`
   open cups and closed hollow boxes (`2` wall hits = even parity).
4. Pairwise contact schedule, support-plane penetration, velocity/rotation spikes, and mesh volume
   conservation ratio `V(t) / V(t0)`.
5. Fast event-frame `Camera` (transparent RGBA) + `Plan (+Z)` + `Side (-Y)` renders with exact
   orthographic projection metadata for 1-pixel accurate trajectory overlay on the host.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from functools import cached_property
from itertools import combinations, product
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

# Six slightly jittered unit directions to avoid exact triangle-edge degeneracy in parity raycasts
_RAY_DIRS = [
    mathutils.Vector((1.0, 0.0013, 0.0021)).normalized(),
    mathutils.Vector((-1.0, -0.0017, 0.0011)).normalized(),
    mathutils.Vector((0.0019, 1.0, -0.0013)).normalized(),
    mathutils.Vector((-0.0011, -1.0, 0.0023)).normalized(),
    mathutils.Vector((0.0015, 0.0021, 1.0)).normalized(),
    mathutils.Vector((-0.0023, 0.0013, -1.0)).normalized(),
]

_DEFAULT_BG_TOKENS = {
    "floor",
    "ground",
    "ground_plane",
    "support_plane",
    "backdrop",
    "background",
    "bg",
}
_BG_EXACT_TOKENS = set(_DEFAULT_BG_TOKENS)


def _parse_cli_args() -> dict[str, str]:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    out: dict[str, str] = {}
    i = 0
    while i < len(extra):
        if extra[i].startswith("--") and i + 1 < len(extra):
            out[extra[i][2:]] = extra[i + 1]
            i += 2
        elif extra[i].startswith("--"):
            out[extra[i][2:]] = "1"
            i += 1
        else:
            i += 1
    return out


def _is_support_or_bg_name(name: str) -> bool:
    low = name.lower().strip()
    if low in _BG_EXACT_TOKENS:
        return True
    parts = [p for p in low.replace("-", "_").replace(".", "_").split("_") if p]
    return any(p in _BG_EXACT_TOKENS for p in parts)


def _discover_entity_groups(scene: bpy.types.Scene) -> tuple[dict[str, list[bpy.types.Object]], list[bpy.types.Object]]:
    """Group foreground meshes by top-level child `Collection` (or parent root), separating support meshes."""
    support_objs: list[bpy.types.Object] = []
    groups: dict[str, list[bpy.types.Object]] = {}
    assigned: set[str] = set()

    # 1. Inspect direct child collections of scene.collection
    for coll in scene.collection.children:
        if coll.hide_render:
            continue
        c_meshes = [o for o in coll.all_objects if o.type == "MESH" and not o.hide_render]
        if not c_meshes:
            continue
        if _is_support_or_bg_name(coll.name):
            for o in c_meshes:
                if o.name not in assigned:
                    support_objs.append(o)
                    assigned.add(o.name)
        else:
            grp_list: list[bpy.types.Object] = []
            for o in c_meshes:
                if o.name in assigned:
                    continue
                if _is_support_or_bg_name(o.name):
                    support_objs.append(o)
                else:
                    grp_list.append(o)
                assigned.add(o.name)
            if grp_list:
                groups[coll.name] = grp_list

    # 2. Remaining meshes directly linked under scene.collection -> group by parent root
    for o in scene.collection.objects:
        if o.type != "MESH" or o.hide_render or o.name in assigned:
            continue
        assigned.add(o.name)
        root = o
        while root.parent is not None:
            root = root.parent
        if _is_support_or_bg_name(o.name) or _is_support_or_bg_name(root.name):
            support_objs.append(o)
        else:
            groups.setdefault(root.name, []).append(o)

    return groups, support_objs


def _bbox_intersects(a: tuple[float, ...], b: tuple[float, ...], margin: float = 0.0) -> bool:
    return (
        a[0] - margin <= b[1] + margin
        and a[1] + margin >= b[0] - margin
        and a[2] - margin <= b[3] + margin
        and a[3] + margin >= b[2] - margin
        and a[4] - margin <= b[5] + margin
        and a[5] + margin >= b[4] - margin
    )


def _bbox_gap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dx = max(0.0, max(a[0] - b[1], b[0] - a[1]))
    dy = max(0.0, max(a[2] - b[3], b[2] - a[3]))
    dz = max(0.0, max(a[4] - b[5], b[4] - a[5]))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _count_ray_crossings(bvh: BVHTree, origin: mathutils.Vector, direction: mathutils.Vector) -> int:
    """Count distinct surface crossings from `origin` to infinity along `direction`."""
    hits = 0
    curr = origin.copy()
    last_hit: mathutils.Vector | None = None
    for _ in range(16):
        loc, _norm, _idx, _dist = bvh.ray_cast(curr, direction, 50.0)
        if loc is None:
            break
        if last_hit is None or (loc - last_hit).length > 2e-4:
            hits += 1
            last_hit = loc.copy()
        curr = loc + direction * 3e-4
    return hits


def _is_point_inside_closed_solid(bvh: BVHTree, pt: mathutils.Vector) -> bool:
    """Topological Jordan-Brouwer parity check: odd crossing count in >= 5 of 6 directions."""
    odd_dirs = 0
    for d in _RAY_DIRS:
        if (_count_ray_crossings(bvh, pt, d) % 2) == 1:
            odd_dirs += 1
    return odd_dirs >= 5


def _estimate_mesh_pair_penetration(
    m_a: dict,
    m_b: dict,
    seam_exempt_center: mathutils.Vector | None = None,
    seam_exempt_radius: float = 0.0,
    penetration_threshold_m: float = 0.005,
    check_solid_containment: bool = True,
) -> tuple[str | None, float, list[float] | None]:
    """Evaluate exact interaction between two evaluated world-space meshes `m_a` and `m_b`.

    Returns `(kind, depth_m, peak_xyz)` where `kind` is `"SURFACE_PENETRATION"`, `"SOLID_CONTAINMENT"`, or `None`.
    """
    if not _bbox_intersects(m_a["bbox"], m_b["bbox"], margin=0.0):
        return None, 0.0, None

    bvh_a: BVHTree = m_a["bvh"]
    bvh_b: BVHTree = m_b["bvh"]
    overlaps = bvh_a.overlap(bvh_b)

    if overlaps:
        # Filter out static hinge-seam triangles if checking articulated siblings
        if seam_exempt_center is not None and seam_exempt_radius > 0.0:
            filtered = []
            fc_a = m_a["face_centers"]
            for ia, ib in overlaps:
                if (fc_a[ia] - seam_exempt_center).length > seam_exempt_radius:
                    filtered.append((ia, ib))
            overlaps = filtered
            if not overlaps:
                return None, 0.0, None

        fc_a = m_a["face_centers"]
        fc_b = m_b["face_centers"]
        fn_a = m_a["face_normals"]

        ov_pts_a = [fc_a[ia] for ia, _ in overlaps[:128]]
        ov_center = sum(ov_pts_a, mathutils.Vector((0.0, 0.0, 0.0))) / float(len(ov_pts_a))

        # 1) Check true volumetric interior depth of vertices of smaller mesh inside larger mesh
        small, large = (m_a, m_b) if m_a["diag"] <= m_b["diag"] else (m_b, m_a)
        max_interior_depth = 0.0
        deepest_pt = ov_center
        for v in small["sample_verts"]:
            if not _bbox_intersects((v.x, v.x, v.y, v.y, v.z, v.z), large["bbox"], margin=0.0):
                continue
            if _is_point_inside_closed_solid(large["bvh"], v):
                loc, _, _, dist = large["bvh"].find_nearest(v)
                if loc is not None and dist > max_interior_depth:
                    max_interior_depth = float(dist)
                    deepest_pt = v

        # 2) Thin-sheet / open-mesh bilateral crossing fallback (e.g. solid crossing a thin sheet)
        if max_interior_depth < penetration_threshold_m:
            ref_idx_a = overlaps[0][0]
            plane_pt = fc_a[ref_idx_a]
            plane_n = fn_a[ref_idx_a]
            if plane_n.length > 0.5:
                # Measure how far vertices of B protrude onto BOTH sides of A's intersected local surface patch
                patch_r = max(0.05, 0.5 * min(m_a["diag"], m_b["diag"]))
                max_pos = 0.0
                max_neg = 0.0
                for vb in m_b["sample_verts"]:
                    rel = vb - plane_pt
                    if (rel - plane_n * rel.dot(plane_n)).length <= patch_r:
                        sd = float(rel.dot(plane_n))
                        if sd > max_pos:
                            max_pos = sd
                        elif -sd > max_neg:
                            max_neg = -sd
                bilateral_depth = min(max_pos, max_neg)
                if bilateral_depth > max_interior_depth:
                    max_interior_depth = bilateral_depth

            # Also check overlap-zone 3D span if two closed solids cross deeply without sampled vertex hit
            if len(overlaps) >= 4:
                xs = [p.x for p in ov_pts_a] + [fc_b[ib].x for _, ib in overlaps[:128]]
                ys = [p.y for p in ov_pts_a] + [fc_b[ib].y for _, ib in overlaps[:128]]
                zs = [p.z for p in ov_pts_a] + [fc_b[ib].z for _, ib in overlaps[:128]]
                ov_minor = min(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
                max_interior_depth = max(max_interior_depth, float(ov_minor))

        if max_interior_depth > penetration_threshold_m:
            return "SURFACE_PENETRATION", float(max_interior_depth), [round(float(c), 4) for c in deepest_pt]
        return None, 0.0, None

    if not check_solid_containment:
        return None, 0.0, None

    # No surface triangles crossed -> test whether smaller mesh is completely enclosed inside closed solid larger mesh!
    small, large = (m_a, m_b) if m_a["diag"] <= m_b["diag"] else (m_b, m_a)
    test_pts = [small["centroid"]] + small["sample_verts"][:4]
    inside_hits = sum(1 for pt in test_pts if _is_point_inside_closed_solid(large["bvh"], pt))
    if inside_hits >= max(2, (len(test_pts) + 1) // 2):
        loc, _, _, dist = large["bvh"].find_nearest(small["centroid"])
        depth_est = float(dist) if loc is not None else 0.05
        return "SOLID_CONTAINMENT", depth_est, [round(float(c), 4) for c in small["centroid"]]

    return None, 0.0, None


def _compress_frame_intervals(frames: list[int]) -> list[list[int]]:
    if not frames:
        return []
    s_f = sorted(set(frames))
    out = [[s_f[0], s_f[0]]]
    for f in s_f[1:]:
        if f <= out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _render_with_fallback(scene: bpy.types.Scene, filepath: Path) -> str:
    """Render `scene` to `filepath`, using deterministic multi-threaded CPU Cycles when headless."""
    import os

    scene.render.filepath = str(filepath)
    has_display = bool(os.environ.get("DISPLAY"))
    engines = (
        ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES", "BLENDER_WORKBENCH"]
        if has_display
        else ["CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"]
    )
    last_err = ""
    for eng in engines:
        try:
            scene.render.engine = eng
            if eng == "CYCLES":
                scene.cycles.device = "CPU"
                scene.cycles.samples = 12
                scene.cycles.use_denoising = False
                scene.cycles.max_bounces = 3
                scene.render.threads_mode = "FIXED"
                scene.render.threads = 8
            bpy.ops.render.render(write_still=True)
            if filepath.is_file() or filepath.with_suffix(".png").is_file():
                return eng
        except Exception as exc:
            last_err = str(exc)
            continue
    raise RuntimeError(f"All Blender render engines failed: {last_err}")


def run_check() -> None:
    global _BG_EXACT_TOKENS
    args = _parse_cli_args()
    out_dir = Path(args.get("out-dir", "/tmp/check4d_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    res_px = int(args.get("resolution", "360"))
    max_eval_frames = max(1, int(args.get("max-eval-frames", "48")))
    penetration_threshold_m = float(args.get("penetration-threshold", "0.005"))
    check_solid_containment = args.get("check-containment", "1") != "0"
    support_tokens_json = args.get("support-tokens", "")
    if support_tokens_json:
        _BG_EXACT_TOKENS = {str(tok).lower().strip() for tok in json.loads(support_tokens_json) if str(tok).strip()}
    else:
        _BG_EXACT_TOKENS = set(_DEFAULT_BG_TOKENS)
    cam_w = int(args.get("cam-w", str(res_px)))
    cam_h = int(args.get("cam-h", str(res_px)))
    no_render = args.get("no-render", "0") == "1"
    ref_bounds_json = args.get("ref-bounds", "")

    scene = bpy.context.scene
    f_start = int(scene.frame_start)
    f_end = max(f_start, int(scene.frame_end))
    span_total = f_end - f_start + 1
    if span_total > max_eval_frames and max_eval_frames > 1:
        denom = float(max_eval_frames - 1)
        all_frames = sorted({f_start + int(round(i * (span_total - 1) / denom)) for i in range(max_eval_frames)})
    else:
        all_frames = list(range(f_start, f_end + 1))

    # Cap excessive subdivision modifiers so BVH evaluation stays fast
    for o in scene.objects:
        if o.type == "MESH":
            for mod in o.modifiers:
                if mod.type == "SUBSURF":
                    mod.levels = min(int(mod.levels), 1)
                    mod.render_levels = min(int(mod.render_levels), 1)

    # Ensure lighting exists for renders
    if not any(o.type == "LIGHT" for o in scene.objects):
        ld = bpy.data.lights.new("Check4D_KeySun", type="SUN")
        ld.energy = 3.0
        lo = bpy.data.objects.new("Check4D_KeySun", ld)
        scene.collection.objects.link(lo)
        lo.location = (2.0, -2.5, 4.0)
        lo.rotation_euler = (math.radians(35.0), math.radians(15.0), math.radians(-25.0))

    from bpy_extras.object_utils import world_to_camera_view

    groups, support_objs = _discover_entity_groups(scene)
    group_member_names = {g: [o.name for o in objs] for g, objs in groups.items()}
    projected: dict[str, dict[int, list[float]]] = {g: {} for g in groups}
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # Detect which intra-group mesh pairs move relative to each other across the timeline
    intra_Check_pairs: dict[str, list[tuple[str, str, mathutils.Vector | None]]] = {}
    for gname, objs in groups.items():
        if len(objs) < 2:
            continue
        scene.frame_set(f_start)
        depsgraph.update()
        init_mats = {o.name: o.evaluated_get(depsgraph).matrix_world.copy() for o in objs}
        moving_pairs: set[tuple[str, str]] = set()

        probe_frames = sorted(
            list({f_start, (f_start + f_end) // 2, f_end} | set(all_frames[:: max(1, len(all_frames) // 8)]))
        )
        for pf in probe_frames:
            scene.frame_set(pf)
            depsgraph.update()
            cur_mats = {o.name: o.evaluated_get(depsgraph).matrix_world.copy() for o in objs}
            for i in range(len(objs)):
                for j in range(i + 1, len(objs)):
                    n1, n2 = objs[i].name, objs[j].name
                    rel0 = init_mats[n1].inverted_safe() @ init_mats[n2]
                    relt = cur_mats[n1].inverted_safe() @ cur_mats[n2]
                    dt = (relt.translation - rel0.translation).length
                    dq = rel0.to_quaternion().rotation_difference(relt.to_quaternion()).angle
                    if dt > 0.005 or math.degrees(dq) > 3.0:
                        moving_pairs.add((n1, n2))

        if moving_pairs:
            # Record initial shared contact/hinge center at f_start to exempt the hinge knuckle itself
            scene.frame_set(f_start)
            depsgraph.update()
            pair_specs = []
            for n1, n2 in sorted(moving_pairs):
                o1 = scene.objects[n1].evaluated_get(depsgraph)
                o2 = scene.objects[n2].evaluated_get(depsgraph)
                c1 = [o1.matrix_world @ mathutils.Vector(c) for c in o1.bound_box]
                c2 = [o2.matrix_world @ mathutils.Vector(c) for c in o2.bound_box]
                b1 = (
                    min(p.x for p in c1),
                    max(p.x for p in c1),
                    min(p.y for p in c1),
                    max(p.y for p in c1),
                    min(p.z for p in c1),
                    max(p.z for p in c1),
                )
                b2 = (
                    min(p.x for p in c2),
                    max(p.x for p in c2),
                    min(p.y for p in c2),
                    max(p.y for p in c2),
                    min(p.z for p in c2),
                    max(p.z for p in c2),
                )
                if _bbox_intersects(b1, b2, margin=0.01):
                    hx = 0.5 * (max(b1[0], b2[0]) + min(b1[1], b2[1]))
                    hy = 0.5 * (max(b1[2], b2[2]) + min(b1[3], b2[3]))
                    hz = 0.5 * (max(b1[4], b2[4]) + min(b1[5], b2[5]))
                    seam_pt = mathutils.Vector((hx, hy, hz))
                else:
                    seam_pt = None
                pair_specs.append((n1, n2, seam_pt))
            intra_Check_pairs[gname] = pair_specs

    # Full-timeline sweep across every frame
    pair_events: dict[str, dict] = {}
    contact_frames_map: dict[str, list[int]] = {}
    support_pen_map: dict[str, dict] = {}
    group_trajectories: dict[str, list[list[float]]] = {g: [] for g in groups}
    group_volumes: dict[str, list[float]] = {g: [] for g in groups}
    group_rotations: dict[str, list[mathutils.Quaternion]] = {g: [] for g in groups}
    all_world_pts_min = [999.0, 999.0, 999.0]
    all_world_pts_max = [-999.0, -999.0, -999.0]
    frames_with_any_violation: set[int] = set()
    per_frame_max_pen: dict[int, float] = {}

    for f in all_frames:
        scene.frame_set(f)
        depsgraph.update()

        # Evaluate support plane Z if support objects exist
        sup_z: float | None = None
        for so in support_objs:
            eso = so.evaluated_get(depsgraph)
            corners = [eso.matrix_world @ mathutils.Vector(c) for c in eso.bound_box]
            if corners:
                top_z = max(p.z for p in corners)
                sup_z = top_z if sup_z is None else max(sup_z, top_z)

        if scene.camera is not None:
            for gkey, names in group_member_names.items():
                corners = []
                for obj_name in names:
                    eval_ob = scene.objects[obj_name].evaluated_get(depsgraph)
                    if not eval_ob.hide_render:
                        corners.extend(eval_ob.matrix_world @ mathutils.Vector(pt) for pt in eval_ob.bound_box)
                if corners:
                    center = mathutils.Vector(
                        [(min(c[i] for c in corners) + max(c[i] for c in corners)) * 0.5 for i in range(3)]
                    )
                    proj_pt = world_to_camera_view(scene, scene.camera, center)
                    if proj_pt.z > 0:
                        projected[gkey][f] = [float(proj_pt.x), 1.0 - float(proj_pt.y)]

        mesh_cache: dict[str, dict] = {}
        grp_bounds: dict[str, tuple[float, ...]] = {}

        for gname, objs in groups.items():
            g_xmin, g_xmax = 999.0, -999.0
            g_ymin, g_ymax = 999.0, -999.0
            g_zmin, g_zmax = 999.0, -999.0
            g_vol = 0.0
            lead_quat = mathutils.Quaternion()

            for idx_o, o in enumerate(objs):
                eo = o.evaluated_get(depsgraph)
                if idx_o == 0:
                    lead_quat = eo.matrix_world.to_quaternion()
                me = None
                try:
                    me = eo.to_mesh()
                except Exception:
                    me = None
                if me is None or len(me.polygons) == 0:
                    if me is not None:
                        eo.to_mesh_clear()
                    continue

                bm = bmesh.new()
                # Copy vertices/polygons explicitly to avoid evaluated custom-data crashes on Blender 5.x.
                verts = [tuple(v.co) for v in me.vertices]
                polys = [tuple(p.vertices) for p in me.polygons]
                for v_co in verts:
                    bm.verts.new(v_co)
                bm.verts.ensure_lookup_table()
                for poly_ids in polys:
                    bm.faces.new([bm.verts[idx] for idx in poly_ids])
                bm.normal_update()
                eo.to_mesh_clear()
                bm.transform(eo.matrix_world)
                bmesh.ops.triangulate(bm, faces=bm.faces[:])
                bm.faces.ensure_lookup_table()
                bm.verts.ensure_lookup_table()

                if len(bm.faces) == 0 or len(bm.verts) == 0:
                    bm.free()
                    continue

                verts_v = [v.co.copy() for v in bm.verts]
                xs = [v.x for v in verts_v]
                ys = [v.y for v in verts_v]
                zs = [v.z for v in verts_v]
                bbox = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
                diag = math.sqrt((bbox[1] - bbox[0]) ** 2 + (bbox[3] - bbox[2]) ** 2 + (bbox[5] - bbox[4]) ** 2)
                centroid = mathutils.Vector(
                    ((bbox[0] + bbox[1]) * 0.5, (bbox[2] + bbox[3]) * 0.5, (bbox[4] + bbox[5]) * 0.5)
                )

                stride = max(1, len(verts_v) // 48)
                sample_verts = verts_v[::stride][:48]
                face_centers = [fa.calc_center_median() for fa in bm.faces]
                face_normals = [fa.normal.copy() for fa in bm.faces]
                bvh = BVHTree.FromBMesh(bm)
                try:
                    vol = abs(float(bm.calc_volume(signed=False)))
                except Exception:
                    vol = 0.0
                bm.free()

                g_vol += vol
                g_xmin, g_xmax = min(g_xmin, bbox[0]), max(g_xmax, bbox[1])
                g_ymin, g_ymax = min(g_ymin, bbox[2]), max(g_ymax, bbox[3])
                g_zmin, g_zmax = min(g_zmin, bbox[4]), max(g_zmax, bbox[5])

                mesh_cache[o.name] = {
                    "group": gname,
                    "bbox": bbox,
                    "diag": max(diag, 1e-4),
                    "centroid": centroid,
                    "sample_verts": sample_verts,
                    "face_centers": face_centers,
                    "face_normals": face_normals,
                    "bvh": bvh,
                }

            if g_xmin <= g_xmax:
                grp_bounds[gname] = (g_xmin, g_xmax, g_ymin, g_ymax, g_zmin, g_zmax)
                gc = [(g_xmin + g_xmax) * 0.5, (g_ymin + g_ymax) * 0.5, (g_zmin + g_zmax) * 0.5]
                group_trajectories[gname].append([round(c, 4) for c in gc])
                group_volumes[gname].append(g_vol)
                group_rotations[gname].append(lead_quat)
                for ax_i, (vmin, vmax) in enumerate(((g_xmin, g_xmax), (g_ymin, g_ymax), (g_zmin, g_zmax))):
                    all_world_pts_min[ax_i] = min(all_world_pts_min[ax_i], vmin)
                    all_world_pts_max[ax_i] = max(all_world_pts_max[ax_i], vmax)

                if sup_z is not None and g_zmin < sup_z - 0.006:
                    pen_d = float(sup_z - g_zmin)
                    rec = support_pen_map.setdefault(
                        gname, {"group": gname, "frames": [], "max_depth_m": 0.0, "peak_frame": f}
                    )
                    rec["frames"].append(f)
                    if pen_d > rec["max_depth_m"]:
                        rec["max_depth_m"] = pen_d
                        rec["peak_frame"] = f
                    frames_with_any_violation.add(f)

        # 1) Check distinct EntityGroups against each other
        g_names = sorted(grp_bounds.keys())
        for i in range(len(g_names)):
            for j in range(i + 1, len(g_names)):
                ga, gb = g_names[i], g_names[j]
                ba, bb = grp_bounds[ga], grp_bounds[gb]
                gap_ab = _bbox_gap(ba, bb)
                if gap_ab <= 0.008:
                    # Verify near surface contact via BVH nearest query
                    min_surf_d = gap_ab
                    if gap_ab == 0.0:
                        min_surf_d = 999.0
                        for oa in groups[ga]:
                            if oa.name not in mesh_cache:
                                continue
                            for ob in groups[gb]:
                                if ob.name not in mesh_cache:
                                    continue
                                for sv in mesh_cache[oa.name]["sample_verts"][:16]:
                                    loc, _, _, d_near = mesh_cache[ob.name]["bvh"].find_nearest(sv)
                                    if loc is not None and d_near < min_surf_d:
                                        min_surf_d = float(d_near)
                    if min_surf_d <= 0.008:
                        contact_frames_map.setdefault(f"{ga} <-> {gb}", []).append(f)

                if not _bbox_intersects(ba, bb, margin=0.0):
                    continue

                best_kind = None
                best_depth = 0.0
                best_xyz = None
                for oa in groups[ga]:
                    if oa.name not in mesh_cache:
                        continue
                    for ob in groups[gb]:
                        if ob.name not in mesh_cache:
                            continue
                        kind, depth, p_xyz = _estimate_mesh_pair_penetration(
                            mesh_cache[oa.name],
                            mesh_cache[ob.name],
                            penetration_threshold_m=penetration_threshold_m,
                            check_solid_containment=check_solid_containment,
                        )
                        if kind is not None and (
                            best_kind is None or depth > best_depth or kind == "SOLID_CONTAINMENT"
                        ):
                            best_kind = kind
                            best_depth = max(best_depth, depth)
                            best_xyz = p_xyz

                if best_kind is not None:
                    key = f"{ga} <-> {gb} [{best_kind}]"
                    ev = pair_events.setdefault(
                        key,
                        {
                            "kind": best_kind,
                            "pair": [ga, gb],
                            "frames": [],
                            "max_depth_m": 0.0,
                            "peak_frame": f,
                            "peak_xyz": best_xyz,
                        },
                    )
                    ev["frames"].append(f)
                    if best_depth >= ev["max_depth_m"]:
                        ev["max_depth_m"] = best_depth
                        ev["peak_frame"] = f
                        ev["peak_xyz"] = best_xyz
                    frames_with_any_violation.add(f)
                    per_frame_max_pen[f] = max(per_frame_max_pen.get(f, 0.0), best_depth)

        # 2) Check moving/articulated sub-parts within the same EntityGroup
        for gname, specs in intra_Check_pairs.items():
            for n1, n2, seam_pt in specs:
                if n1 not in mesh_cache or n2 not in mesh_cache:
                    continue
                kind, depth, p_xyz = _estimate_mesh_pair_penetration(
                    mesh_cache[n1],
                    mesh_cache[n2],
                    seam_exempt_center=seam_pt,
                    seam_exempt_radius=0.015,
                    penetration_threshold_m=penetration_threshold_m,
                    check_solid_containment=False,
                )
                if kind == "SURFACE_PENETRATION" and depth > 0.008:
                    key = f"{gname}:{n1} <-> {gname}:{n2} [ARTICULATED_SELF_PENETRATION]"
                    ev = pair_events.setdefault(
                        key,
                        {
                            "kind": "ARTICULATED_SELF_PENETRATION",
                            "pair": [f"{gname}/{n1}", f"{gname}/{n2}"],
                            "frames": [],
                            "max_depth_m": 0.0,
                            "peak_frame": f,
                            "peak_xyz": p_xyz,
                        },
                    )
                    ev["frames"].append(f)
                    if depth >= ev["max_depth_m"]:
                        ev["max_depth_m"] = depth
                        ev["peak_frame"] = f
                        ev["peak_xyz"] = p_xyz
                    frames_with_any_violation.add(f)
                    per_frame_max_pen[f] = max(per_frame_max_pen.get(f, 0.0), depth)

    # 3) Kinematic jumps & volume conservation diagnostics
    kinematic_anomalies: list[dict] = []
    volume_anomalies: list[dict] = []
    peak_motion_frame = (f_start + f_end) // 2
    max_step_global = 0.0

    for gname, traj in group_trajectories.items():
        if len(traj) >= 2:
            steps = [math.dist(traj[i], traj[i + 1]) for i in range(len(traj) - 1)]
            peak_i = max(range(len(steps)), key=lambda idx: steps[idx])
            if steps[peak_i] > max_step_global:
                max_step_global = steps[peak_i]
                peak_motion_frame = all_frames[min(peak_i + 1, len(all_frames) - 1)]
            if steps[peak_i] > 0.25:
                kinematic_anomalies.append(
                    {
                        "group": gname,
                        "kind": "VELOCITY_TELEPORT_SPIKE",
                        "frame": all_frames[peak_i + 1],
                        "step_displacement_m": round(steps[peak_i], 4),
                    }
                )
            rots = group_rotations[gname]
            ang_steps = [math.degrees(rots[i].rotation_difference(rots[i + 1]).angle) for i in range(len(rots) - 1)]
            max_ang_i = max(range(len(ang_steps)), key=lambda idx: ang_steps[idx])
            if ang_steps[max_ang_i] > 65.0:
                kinematic_anomalies.append(
                    {
                        "group": gname,
                        "kind": "ROTATION_FLIP_SPIKE",
                        "frame": all_frames[max_ang_i + 1],
                        "step_angle_deg": round(ang_steps[max_ang_i], 1),
                    }
                )

        vols = group_volumes[gname]
        if vols and vols[0] > 1e-6:
            ratios = [v / vols[0] for v in vols if v > 0]
            if ratios:
                min_r, max_r = min(ratios), max(ratios)
                if min_r < 0.68 or max_r > 1.38:
                    volume_anomalies.append(
                        {
                            "group": gname,
                            "min_volume_ratio": round(min_r, 3),
                            "max_volume_ratio": round(max_r, 3),
                        }
                    )

    # Compile sorted exceptions list
    exceptions: list[dict] = []
    for ev in sorted(
        pair_events.values(), key=lambda x: (-10.0 if x["kind"] == "SOLID_CONTAINMENT" else 0.0, -x["max_depth_m"])
    ):
        exceptions.append(
            {
                "kind": ev["kind"],
                "pair": ev["pair"],
                "intervals": _compress_frame_intervals(ev["frames"]),
                "num_frames": len(ev["frames"]),
                "peak_frame": ev["peak_frame"],
                "max_depth_m": round(ev["max_depth_m"], 4),
                "peak_xyz": ev["peak_xyz"],
            }
        )
    for sp in support_pen_map.values():
        exceptions.append(
            {
                "kind": "SUPPORT_PENETRATION",
                "pair": [sp["group"], "SupportSurface"],
                "intervals": _compress_frame_intervals(sp["frames"]),
                "num_frames": len(sp["frames"]),
                "peak_frame": sp["peak_frame"],
                "max_depth_m": round(sp["max_depth_m"], 4),
                "peak_xyz": None,
            }
        )

    contact_schedule = [
        {"pair": k, "intervals": _compress_frame_intervals(v)} for k, v in sorted(contact_frames_map.items())
    ]

    # Choose up to 4 diagnostic frames (start, worst exception / peak motion, mid/second event, end)
    diag_candidates = [f_start]
    if per_frame_max_pen:
        worst_f = max(per_frame_max_pen.keys(), key=lambda k: per_frame_max_pen[k])
        diag_candidates.append(worst_f)
    diag_candidates.append(peak_motion_frame)
    diag_candidates.append((f_start + f_end) // 2)
    diag_candidates.append(f_end)

    diag_frames: list[int] = []
    for cf in diag_candidates:
        if cf not in diag_frames:
            diag_frames.append(cf)
    diag_frames = sorted(diag_frames[:4])

    # Auto-frame orthographic Plan (+Z) & Side (-Y) cameras over union of scene + optional ref_4d bounds
    if all_world_pts_min[0] > all_world_pts_max[0]:
        all_world_pts_min = [-0.4, -0.4, 0.0]
        all_world_pts_max = [0.4, 0.4, 0.5]
    if ref_bounds_json:
        try:
            rb = json.loads(ref_bounds_json)
            for i in range(3):
                all_world_pts_min[i] = min(all_world_pts_min[i], float(rb["min"][i]))
                all_world_pts_max[i] = max(all_world_pts_max[i], float(rb["max"][i]))
        except Exception:
            pass

    cx = 0.5 * (all_world_pts_min[0] + all_world_pts_max[0])
    cy = 0.5 * (all_world_pts_min[1] + all_world_pts_max[1])
    cz = 0.5 * (all_world_pts_min[2] + all_world_pts_max[2])
    span_max = max(
        0.55,
        (all_world_pts_max[0] - all_world_pts_min[0]) * 1.35,
        (all_world_pts_max[1] - all_world_pts_min[1]) * 1.35,
        (all_world_pts_max[2] - all_world_pts_min[2]) * 1.35,
    )
    ortho_scale = float(min(max(span_max, 0.55), 8.0))

    render_engine_used = "skipped"
    if not no_render:
        orig_cam = scene.camera
        orig_transparent = scene.render.film_transparent
        scene.render.resolution_x = res_px
        scene.render.resolution_y = res_px
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"

        # Temporary ortho cameras
        cam_plan_d = bpy.data.cameras.new("Check4D_PlanCam")
        cam_plan_d.type = "ORTHO"
        cam_plan_d.ortho_scale = ortho_scale
        cam_plan = bpy.data.objects.new("Check4D_PlanCam", cam_plan_d)
        scene.collection.objects.link(cam_plan)
        cam_plan.location = (cx, cy, cz + 4.0)
        cam_plan.rotation_euler = (0.0, 0.0, 0.0)

        cam_side_d = bpy.data.cameras.new("Check4D_SideCam")
        cam_side_d.type = "ORTHO"
        cam_side_d.ortho_scale = ortho_scale
        cam_side = bpy.data.objects.new("Check4D_SideCam", cam_side_d)
        scene.collection.objects.link(cam_side)
        cam_side.location = (cx, cy - 4.0, cz)
        cam_side.rotation_euler = (math.radians(90.0), 0.0, 0.0)

        # Render main camera RGBA at each diagnostic frame matching source video aspect ratio.
        # Temporarily hide large support/floor meshes during the foreground RGBA silhouette pass so
        # `cam_f*.png` alpha isolates the foreground interacting objects (not an infinite floor plane).
        saved_sup_hide = {so.name: bool(so.hide_render) for so in support_objs}
        for so in support_objs:
            so.hide_render = True

        scene.render.resolution_x = cam_w
        scene.render.resolution_y = cam_h
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.camera = orig_cam or cam_side
        for df in diag_frames:
            scene.frame_set(df)
            render_engine_used = _render_with_fallback(scene, out_dir / f"cam_f{df:04d}.png")

        for so in support_objs:
            so.hide_render = saved_sup_hide.get(so.name, False)

        # Render opaque scene-background RGB frames so silhouette contrast is audited against actual scene background.
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"
        for df in diag_frames:
            scene.frame_set(df)
            _render_with_fallback(scene, out_dir / f"cam_rgb_f{df:04d}.png")
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"

        # Also probe whether support objects cover a huge fraction of main camera view at start frame
        support_camera_coverage = 0.0
        if support_objs and orig_cam is not None:
            saved_fg_hide = {o.name: bool(o.hide_render) for objs in groups.values() for o in objs}
            for objs in groups.values():
                for o in objs:
                    o.hide_render = True
            scene.frame_set(f_start)
            sup_probe_png = out_dir / "sup_cam_probe.png"
            try:
                _render_with_fallback(scene, sup_probe_png)
                if sup_probe_png.is_file():
                    img_bl = bpy.data.images.load(str(sup_probe_png))
                    pxs = list(img_bl.pixels)
                    alphas = pxs[3::4]
                    if alphas:
                        support_camera_coverage = sum(1 for a in alphas if a > 0.08) / float(len(alphas))
                    bpy.data.images.remove(img_bl)
                    sup_probe_png.unlink(missing_ok=True)
            except Exception:
                pass
            for objs in groups.values():
                for o in objs:
                    o.hide_render = saved_fg_hide.get(o.name, False)

        # Render square Plan (+Z) & Side (-Y) at primary mid/worst diagnostic frame
        scene.render.resolution_x = res_px
        scene.render.resolution_y = res_px
        mid_diag = diag_frames[len(diag_frames) // 2]
        scene.frame_set(mid_diag)
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"
        scene.camera = cam_plan
        _render_with_fallback(scene, out_dir / "ortho_plan.png")
        scene.camera = cam_side
        _render_with_fallback(scene, out_dir / "ortho_side.png")

        scene.camera = orig_cam
        scene.render.film_transparent = orig_transparent
    else:
        support_camera_coverage = 0.0

    n_total_f = max(1, len(all_frames))
    violation_rate = float(len(frames_with_any_violation)) / float(n_total_f)
    solid_containment_frames = sorted(
        {f_i for ev in pair_events.values() if ev["kind"] == "SOLID_CONTAINMENT" for f_i in ev["frames"]}
    )
    moving_groups = [
        g for g, tr in group_trajectories.items() if len(tr) >= 2 and max(math.dist(tr[0], p) for p in tr[1:]) > 0.015
    ]

    payload = {
        "interaction_contract": scene.get("interaction_contract"),
        "film_transparent": bool(scene.render.film_transparent),
        "projected": {g: [v.get(t, [None, None]) for t in all_frames] for g, v in projected.items()},
        "frame_range": [f_start, f_end],
        "sampled_frames": all_frames,
        "num_frames": len(all_frames),
        "has_camera": scene.camera is not None,
        "entity_groups": {g: [o.name for o in objs] for g, objs in groups.items()},
        "support_objects": [o.name for o in support_objs],
        "support_camera_coverage": round(float(support_camera_coverage), 4),
        "moving_groups": moving_groups,
        "violation_frame_rate": round(violation_rate, 4),
        "solid_containment_frame_rate": round(float(len(solid_containment_frames)) / float(n_total_f), 4),
        "exceptions": exceptions,
        "contact_schedule": contact_schedule,
        "kinematic_anomalies": kinematic_anomalies,
        "volume_anomalies": volume_anomalies,
        "group_trajectories": group_trajectories,
        "diagnostic_frames": diag_frames,
        "ortho_projection": {
            "center_xyz": [round(cx, 4), round(cy, 4), round(cz, 4)],
            "ortho_scale": round(ortho_scale, 4),
            "resolution_px": res_px,
        },
        "render_engine": render_engine_used,
        "status": (
            "empty_scene"
            if len(groups) == 0
            else (
                "needs_refinement"
                if (violation_rate > 0.10 or any(e["kind"] == "SOLID_CONTAINMENT" for e in exceptions))
                else "clean"
            )
        ),
    }
    (out_dir / "raw_check.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        "CHECK4D_OK "
        + json.dumps({"status": payload["status"], "violation_frame_rate": payload["violation_frame_rate"]})
    )


class _SweepBuffer:
    """Bounded chunks of moving surface pairs. Use swept AABBs only to prove separation."""

    def __init__(self, out, group, pairs):
        self.out = out
        self.pairs = pairs
        self.group = group
        self.previous = None
        self.layout = None
        self.buffer = []
        self.unknown = []

    def flush(self):
        if not self.buffer:
            return
        ticks, x = zip(*self.buffer)
        np.savez(self.out / f"sweep{ticks[0]}.npz", ticks=ticks, x=x, patch=self.patch, faces=self.faces)
        self.buffer = []

    def add(self, j, meshes, hits):
        if hits:
            self.previous = None
            return
        points = np.vstack([s.xyz for s in meshes.values()])
        bounds = {k: (s.lo, s.hi) for k, s in meshes.items()}
        layout = []
        for s in meshes.values():
            loops = np.empty(len(s.mesh.loops), dtype=np.int32)
            s.mesh.loops.foreach_get("vertex_index", loops)
            sizes = np.empty(len(s.mesh.polygons), dtype=np.int32)
            s.mesh.polygons.foreach_get("loop_total", sizes)
            layout.append((len(s.xyz), loops.tobytes(), sizes.tobytes()))
        if layout != self.layout:
            self.flush()
            if self.previous is not None:
                self.unknown.append(j - 1)
            self.previous = None
            self.layout = layout
            self.patch = np.repeat(list(self.group.values()), [len(o.xyz) for o in meshes.values()]).astype(np.int32)
            start = 0
            faces = []
            for s in meshes.values():
                faces.append(np.asarray(s.faces, dtype=np.int32).reshape(-1, 3) + start)
                start += len(s.xyz)
            self.faces = np.vstack(faces)
        if self.previous is not None:
            prev, box = self.previous
            lo = {k: np.minimum(box[k][0], bounds[k][0]) for k in meshes}
            hi = {k: np.maximum(box[k][1], bounds[k][1]) for k in meshes}
            if any(np.all(hi[a] >= lo[b]) and np.all(hi[b] >= lo[a]) for a, b in self.pairs):
                self.buffer.append((j - 1, (prev, points)))
                if len(self.buffer) * points.nbytes >= 16000000 or len(self.buffer) >= 128:
                    self.flush()
        self.previous = points, bounds


class _Surface:
    """Lazily build the triangle index after rejecting separated bounding boxes."""

    def __init__(self, obj, graph):
        obj = obj.evaluated_get(graph)
        mesh = obj.data
        p = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", p.ravel())
        matrix = np.asarray(obj.matrix_world)
        self.xyz = p @ matrix[:3, :3].T + matrix[:3, 3]
        self.lo = self.xyz.min(0)
        self.hi = self.xyz.max(0)
        self.center = self.xyz.mean(0)
        self.size = float(np.linalg.norm(self.hi - self.lo))
        self.mesh = mesh
        self._bvh = None

    @classmethod
    def fragment(cls, xyz, indices, faces):
        """A disconnected island with a local index buffer and an independent BVH."""
        fragment = cls.__new__(cls)
        fragment.xyz = xyz[indices]
        fragment.faces = faces
        fragment.lo = fragment.xyz.min(0)
        fragment.hi = fragment.xyz.max(0)
        fragment.center = fragment.xyz.mean(0)
        fragment.size = float(np.linalg.norm(fragment.hi - fragment.lo))
        fragment._bvh = None
        return fragment

    @cached_property
    def faces(self):
        self.mesh.calc_loop_triangles()
        faces = np.empty((len(self.mesh.loop_triangles), 3), dtype=np.int32)
        self.mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        return faces.tolist()

    def tree(self, offset=None):
        if offset is not None:
            return BVHTree.FromPolygons((self.xyz + offset).tolist(), self.faces, all_triangles=True)
        if self._bvh is None:
            self._bvh = BVHTree.FromPolygons(self.xyz.tolist(), self.faces, all_triangles=True)
        return self._bvh

    def intersects(self, other):
        if np.any(self.hi < other.lo) or np.any(other.hi < self.lo):
            return False
        return bool(self.tree().overlap(other.tree()))

    def snapshot(self):
        return (self.xyz.copy(), self.faces)


def _clearance(body, pad):
    """Bidirectional vertex-surface distance upper bound; a crossing never counts as contact."""
    if body.intersects(pad):
        return -1.0, None
    best = float("inf")
    delta = None
    for a, b, sign in [(pad, body, 1), (body, pad, -1)]:
        tree = b.tree()
        for point in a.xyz:
            target, _, _, dist = tree.find_nearest(point)
            if target is not None and dist < best:
                best = dist
                delta = sign * (np.asarray(target) - point)
    if delta is None:
        raise ValueError("Contact surfaces require nonempty faces")
    return float(best), delta


def _pad_offset(body, pad, other, measure, tolerance):
    gap, direction = measure
    limit = min(0.25 * pad.size, 0.065 * body.size)
    if 0 <= gap <= 0.1 * tolerance:
        return np.zeros(3)
    if gap > 0:
        if gap > limit:
            return np.zeros(3)
        vector = direction * (1 - 0.05 * tolerance / gap)
        if not pad.tree(vector).overlap(body.tree()):
            return vector
        return np.zeros(3)
    # Search for the smallest separating adjustment along the opposed axis.
    axis = pad.center - other.center
    axis /= max(np.linalg.norm(axis), 1e-10)
    solutions = []
    for sign in (-1, 1):
        v = sign * axis
        if pad.tree(v * limit).overlap(body.tree()):
            continue
        lo, hi = 0.0, limit
        for _ in range(10):
            mid = (lo + hi) / 2
            if pad.tree(v * mid).overlap(body.tree()):
                lo = mid
            else:
                hi = mid
        solutions.append(v * min(limit, hi + 0.05 * tolerance))
    return min(solutions, key=np.linalg.norm, default=np.zeros(3))


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError("Ambiguous closing axis")
    return v / length


def _turn(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _rigid(rotation, origin, shift):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = origin + shift - rotation @ origin
    return t


def _apply_pose(t, points):
    return points @ t[:3, :3].T + t[:3, 3]


def _hinge_model(parts, pair, up):
    """Find a shared pivot from the mid-plane, partition the two mechanical links."""
    a, b = [parts[n] for n in pair]
    span = b.center - a.center
    close = _unit(span - up * np.dot(span, up))
    mid = (a.center + b.center) / 2
    rest = [n for n in parts if n not in pair]

    # A pivot must lie above the pads, near the closure mid-plane. Prefer central pins to long links.
    def cost(n):
        v = parts[n]
        delta = v.center - mid
        return (abs(np.dot(delta, close)) + 0.4 * v.size) / max(1.0e-8, np.dot(delta, up))

    pivots = [n for n in rest if np.dot(parts[n].center - mid, up) > 0]
    if not pivots:
        raise ValueError("Cannot locate hinge")
    pin = min(pivots, key=cost)
    center = parts[pin].center
    pivot = center - close * np.dot(center - mid, close)
    # Infer the line of rotation in the approach plane.
    axis = _unit(np.cross(up, close))
    sides = [[pair[0]], [pair[1]]]
    costs = {}
    for name in rest:
        if name == pin:
            continue
        v = parts[name].xyz
        # Assign by the nearest vertex to the two contact surfaces, not by mesh order.
        dist = [min(t.tree().find_nearest(x)[3] for x in v) for t in (a, b)]
        costs[name] = dist[0] - dist[1]
    if len(costs) == 2:
        # Matching is one-to-one when the only extra members are a pair of arms.
        for side, name in enumerate(sorted(costs, key=costs.get)):
            sides[side].append(name)
    else:
        for name, difference in costs.items():
            sides[int(difference > 0)].append(name)
    return pivot, axis, close, sides, pin


def _fit_pinch(body, parts, pair, up, depth, gap, compliance=0.0, swivel=False):
    """Solve opposing contact via bounded hinge rotations at one candidate axial depth.
    Search the exterior branch only. Never reshape the payload or enlarge collision geometry.
    """
    pivot, axis, close, links, pin = _hinge_model(parts, pair, up)
    center = body.center
    height = np.ptp(body.xyz @ up)
    top = max((body.xyz - center) @ up)
    mid = np.mean([parts[n].center for n in pair], 0)
    long_pad = min(parts[n].size for n in pair) > body.size
    if long_pad:
        # A spring bridge allows small lateral flex at the link attachments.
        tip = np.mean([parts[n].xyz[np.argmin(parts[n].xyz @ up)] for n in pair], 0)
        shift = close * np.dot(center - mid, close) + up * (top - depth * height - (tip - center) @ up)
    else:
        shift = center - mid + up * (top - depth * height)
        # Opening a pivoted arm also lifts its tip. Couple pivot elevation to opening angle.
        lever = max((pivot - mid) @ up, 1e-8)
        span = np.ptp(body.xyz @ close)
        opening = np.clip((0.43 * span) / lever, 0, 0.82)
        shift -= up * lever * (1 - np.sqrt(1 - opening * opening))
    if np.linalg.norm(shift) > 0.65 * body.size:
        return None
    trans = {pin: _rigid(np.eye(3), pivot, shift)}
    stats = []
    for j, link in enumerate(links):
        pad = parts[link[0]]
        sign = 2 * j - 1
        reach = (pivot - pad.center) @ up
        if reach <= 0:
            return None

        def pose(angle):
            rot = _turn(axis, -sign * angle * (1 - compliance))
            link_pose = _rigid(rot, pivot, shift + sign * close * angle * reach * compliance)
            if swivel:
                # A self-aligning shoe swivels about its own center. The lever stays on its pin.
                return link_pose @ _rigid(rot.T, pad.center, np.zeros(3))
            return link_pose

        def hits(angle):
            pts = _apply_pose(pose(angle), pad.xyz)
            return BVHTree.FromPolygons(pts.tolist(), pad.faces, all_triangles=True).overlap(body.tree())

        hi = 0.98 if not long_pad else 0.065
        if hits(hi):
            return None
        # Approach from the exterior; stop at the first wall, including thin skins.
        for lo in np.linspace(hi, -0.32 if not long_pad else -0.065, 141)[1:]:
            if hits(lo):
                break
            hi = lo
        else:
            return None
        for _ in range(16):
            m = (lo + hi) / 2
            if hits(m):
                lo = m
            else:
                hi = m
        # Account for lever arm at the *actual* surface contact, rather than its centroid.
        contact = hits(lo)[0][0]
        point = pad.xyz[pad.faces[contact]].mean(0)
        arm = max(0.2 * reach, abs((point - pivot) @ up) * (1 - compliance) + reach * compliance)
        angle = hi + gap / arm
        t = pose(angle)
        if hits(angle):
            return None
        trans[link[0]] = t
        for name in link[1:]:
            trans[name] = _rigid(
                _turn(axis, -sign * angle * (1 - compliance)), pivot, shift + sign * close * angle * reach * compliance
            )
        tip = _apply_pose(t, pad.xyz)
        nearest = min((body.tree().find_nearest(x)[3], i) for i, x in enumerate(tip))[1]
        point = pad.xyz[nearest]
        stats.append(
            dict(
                angle_deg=float(np.degrees(-sign * angle * (1 - compliance))),
                point=_apply_pose(t, point).tolist(),
                swivel=swivel,
                link=link,
                flex=float(angle * reach * compliance),
            )
        )
    return trans, dict(
        pivot=(pivot + shift).tolist(),
        axis=axis.tolist(),
        pin=pin,
        contacts=stats,
        offset=shift.tolist(),
        depth=depth,
        compliance=compliance,
    )


def _lift_path(snapshot, units, steps=36, travel=0.03, carry=0.0):
    """Standardized stop-to-stop lift from rest. No warm start, spring, or binding constraint."""
    path = []
    for t in np.linspace(0, 1, steps + 1):

        def ramp(t):
            return (10 - 15 * t + 6 * t * t) * t**3

        h = ramp(min(1.0, t * 2) if carry else t)
        offset = np.array([carry * ramp(max(0.0, t * 2 - 1)), 0.0, travel * h]) / units
        path.append([(p.mean(0) + offset, np.eye(3)) for p, _ in snapshot])
    return path


def _grip_options(scene, contract, units):
    """Generate poses on a single median observation per declaration, never on a motion score."""
    graph = bpy.context.evaluated_depsgraph_get()
    plans = []
    for grip, window in zip(contract["grasps"], contract["windows"], strict=True):
        if not window:
            plans.append([])
            continue
        body, left, right = grip
        names = next(g for g in contract["groups"] if left in g)
        if right not in names or body in names:
            raise ValueError("Expected a distinct two-link assembly")
        anchor = sorted(window)[len(window) // 2]
        scene.frame_set(anchor)
        v = _Surface(scene.objects[body], graph)
        parts = {n: _Surface(scene.objects[n], graph) for n in names}
        up = _unit(-np.asarray(scene.gravity))
        long_pad = min(parts[n].size for n in (left, right)) > v.size
        options = []
        for depth in (0.075, 0.17, 0.27, 0.38, 0.54):
            for flex, swivel in [(0.0, False), (0.8, False)] if long_pad else [(0.0, False), (0.0, True)]:
                for margin in (0.000045, 0.00012, 0.00019):
                    fit = _fit_pinch(v, parts, (left, right), up, depth, margin / units, flex, swivel)
                    if fit is None:
                        continue
                    transforms, info = fit
                    state = [v.snapshot()] + [
                        (_apply_pose(transforms[n], parts[n].xyz), parts[n].faces) for n in (left, right)
                    ]
                    # Require resolvable physical contacts, and check the rest of the linkage as well.
                    interfering = []
                    for n, obj in parts.items():
                        if n in (left, right):
                            continue
                        pts = _apply_pose(transforms[n], obj.xyz)
                        if BVHTree.FromPolygons(pts.tolist(), obj.faces, all_triangles=True).overlap(v.tree()):
                            interfering.append(n)
                    info.update(anchor=anchor, gap_mm=margin * 1000, interfering=interfering)
                    options.append((info, transforms, state))
        plans.append(options)
    return plans


def _screen_grips(plans, units):
    """Independent slow closure validation. No source-view or evaluation-window scores used."""
    records = []
    for options in plans:
        scores = []
        for info, transforms, state in options:
            path = _lift_path(state, units, steps=24, travel=0.02)
            score = _hold_probe(state, units, path)["max_drift_mm"]
            entry = dict(info=info, transforms={n: t.tolist() for n, t in transforms.items()}, drift=score)
            scores.append(entry)
        records.append(scores)
    return records


def _pose_corr(names, body, reference, selected):
    """An authored rigid assembly is carried in the coordinate frame of the contact patch.
    Measure the target pose, but never author keys, constraints, or forces on it.
    """
    now = np.array(body.matrix_world)
    rel = now @ np.linalg.inv(reference[None])
    if not np.allclose(rel[:3, :3].T @ rel[:3, :3], np.eye(3), atol=1e-4):
        raise ValueError("Nonrigid contact frame")
    return {n: rel @ np.array(selected["transforms"][n]) @ reference[n] for n in names}


def _pick_grip(options):
    admitted = [s for s in options if s["drift"] <= 2 and not s["info"]["interfering"]]

    def penalty(s):
        info = s["info"]
        angle = sum(abs(d["angle_deg"]) for d in info["contacts"])
        return s["drift"] + 0.015 * angle + 20 * np.linalg.norm(info["offset"])

    return min(admitted, key=penalty, default=None)


def _move_links(scene, contract, records):
    """Write a copy of the actuator tracks. Preserve every unrelated object's own animation."""
    graph = bpy.context.evaluated_depsgraph_get()
    lo, hi = scene.frame_start, scene.frame_end
    schedule = {}
    report = []
    for grip, window, options in zip(contract["grasps"], contract["windows"], records, strict=True):
        body, left, right = grip
        names = next(g for g in contract["groups"] if left in g)
        choice = _pick_grip(options)
        summary = dict(grasp=grip, options=len(options), chosen=choice, frames=0)
        report.append(summary)
        if choice is None:
            summary["reason"] = "no supportable clear linkage"
            continue
        scene.frame_set(choice["info"]["anchor"])
        ref = {n: np.array(scene.objects[n].matrix_world) for n in names}
        ref[None] = np.array(scene.objects[body].matrix_world)
        for f in range(max(lo, min(window) - 4), min(hi, max(window) + 4) + 1):
            near = min(abs(f - g) for g in window)
            if near > 4:
                continue
            scene.frame_set(f)
            obj = scene.objects[body]
            target = _pose_corr(names, obj, ref, choice)
            # Never bridge a transfer where the arm has already left this object.
            reach = min(
                np.linalg.norm(target[n][:3, 3] - np.array(scene.objects[n].matrix_world.translation))
                for n in (left, right)
            )
            if reach > _Surface(obj, graph).size * 0.8:
                continue
            alpha = (1 + math.cos(near * math.pi / 5)) / 2
            key = (left, right, f)
            rank = (near, reach)
            if key in schedule and schedule[key][0] <= rank:
                continue
            schedule[key] = (rank, target, alpha, summary)
    changes = {}
    for (_, _, f), (_, target, alpha, summary) in schedule.items():
        scene.frame_set(f)
        for n, m in target.items():
            obj = scene.objects[n]
            if obj.constraints or obj.parent_type != "OBJECT" or (obj.parent and obj.parent.name in target):
                raise ValueError("Unsupported constrained or nested actuator")
            world = obj.matrix_world.lerp(mathutils.Matrix(m), alpha)
            basis = (
                world if not obj.parent else (obj.parent.matrix_world @ obj.matrix_parent_inverse).inverted() @ world
            )
            changes.setdefault(n, {})[f] = basis
        summary["frames"] += 1
    _bake_basis_tracks(scene, changes)
    return report


def _bake_basis_tracks(scene, changes):
    if not changes:
        scene.frame_set(scene.frame_start)
        return
    lo, hi = scene.frame_start, scene.frame_end
    # Sample before writing to preserve original poses outside all contact windows.
    tracks = {n: [] for n in changes}
    for f in range(lo, hi + 1):
        scene.frame_set(f)
        for n in tracks:
            obj = scene.objects[n]
            if obj.delta_location.length > 1e-7:
                raise ValueError("Bake delta translation before link fitting")
            tracks[n].append(changes[n].get(f, obj.matrix_basis.copy()))
    for n, track in tracks.items():
        obj = scene.objects[n]
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data.action = obj.animation_data.action.copy()
        obj.rotation_mode = "QUATERNION"
        last = None
        for f, m in enumerate(track, lo):
            p, q, scale = m.decompose()
            if last is not None:
                q.make_compatible(last)
            last = q.copy()
            obj.location = p
            obj.rotation_quaternion = q
            obj.keyframe_insert(data_path="location", frame=f)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=f)
    scene.frame_set(lo)


def _moving_probe(scene, graph, grasp, window, units):
    """Sample a contiguous authored hold. Fit each observed transform before running a free payload."""
    frames = sorted(set(window))
    runs = np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1)
    longest = max(runs, key=len)
    fps = scene.render.fps / scene.render.fps_base
    if len(longest) < 2:
        return None
    # Use only the available interval; do not extrapolate beyond release.
    count = min(12, int(48 * (len(longest) - 1) / fps))
    if count < 2:
        return None
    t0 = float(longest[0] + longest[-1]) / 2 - 0.5 * count * fps / 48
    sequence = []
    worst = 0.0
    for j in range(count + 1):
        t = t0 + j * fps / 48
        scene.frame_set(int(np.floor(t)), subframe=float(t % 1))
        surfaces = [_Surface(scene.objects[n], graph) for n in grasp]
        if j == 0:
            snapshot = [s.snapshot() for s in surfaces]
        poses = []
        for s, (points, _) in zip(surfaces, snapshot, strict=True):
            if s.xyz.shape != points.shape:
                return None
            x = points - points.mean(0)
            y = s.xyz - s.center
            u, _, vt = np.linalg.svd(x.T @ y)
            u[:, 2] *= np.linalg.det(u @ vt)
            rot = u @ vt
            worst = max(worst, float(np.linalg.norm(x @ rot - y, axis=1).max()) * units * 1000)
            poses.append((s.center, rot.T))
        sequence.append(poses)
    return dict(snapshot=snapshot, sequence=sequence, start=t0, max_shape_error_mm=worst)


def _run_probes(snapshots, grips, windows, scene, graph, units):
    # Native physics resets Blender; collect every evaluated surface before that reset.
    recordings = {i: _moving_probe(scene, graph, grips[i], windows[i], units) for i in snapshots}
    tests = []
    for i, (_, f, state) in snapshots.items():
        test = dict(grasp=i, frame=f, **_hold_probe(state, units))
        record = recordings[i]
        if record is None:
            test["moving"] = {"status": "insufficient_interval_or_topology_change"}
        elif record["max_shape_error_mm"] > 0.5:
            test["moving"] = {"status": "nonrigid", "max_shape_error_mm": record["max_shape_error_mm"]}
        else:
            test["moving"] = dict(
                status="evaluated",
                start=record["start"],
                max_shape_error_mm=record["max_shape_error_mm"],
                **_hold_probe(record["snapshot"], units, record["sequence"]),
            )
        tests.append(test)
    return tests


def _install_mounts(actors, names, groups, drives):
    """Drive hidden kinematic mounts. Only the two visible fingers are constrained."""
    owner = {n: i for i, g in enumerate(groups) for n in g}
    assert owner[names[1]] == owner[names[2]] != owner[names[0]]
    # Keep both fingers in contact with the payload, each other, and the external scene.
    # Other parts of their original assembly follow their source motion.
    for j, actor in enumerate(actors):
        if j in (1, 2):
            layers = (1,)
        elif owner[names[j]] == owner[names[1]]:
            layers = (0,)
        else:
            layers = (0, 1)
        actor.rigid_body.collision_collections = tuple(i in layers for i in range(20))
    for j in (1, 2):
        finger = actors[j]
        bpy.ops.mesh.primitive_cube_add(size=0.001, location=finger.location.copy())
        drive = bpy.context.object
        drive.rotation_mode = "QUATERNION"
        drive.animation_data_create()
        drive.animation_data.action = finger.animation_data.action
        if hasattr(drive.animation_data, "action_slot"):
            drive.animation_data.action_slot = finger.animation_data.action_slot
        finger.animation_data_clear()
        bpy.ops.rigidbody.object_add()
        control = drive.rigid_body
        control.type = "PASSIVE"
        control.kinematic = True
        control.collision_shape = "BOX"
        control.collision_collections = tuple(i == 19 for i in range(20))
        control.use_margin = True
        control.collision_margin = 0.0
        rb = finger.rigid_body
        rb.type = "ACTIVE"
        rb.kinematic = False
        rb.use_deactivation = False
        rb.mass = 0.12
        rb.linear_damping = 0.0
        rb.angular_damping = 0.0
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=finger.location.copy())
        joint = bpy.context.object
        bpy.ops.rigidbody.constraint_add()
        link = joint.rigid_body_constraint
        link.type = "FIXED"
        link.object1 = drive
        link.object2 = finger
        link.disable_collisions = True
        drives.append(drive)


def _read_poses(objects):
    transforms = []
    for actor in objects:
        mat = actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
        transforms.append(dict(xyz=list(mat.translation), quat=list(mat.to_quaternion())))
    return transforms


def _mount_path(path, meta, low, units):
    """Inverse one-step response of a moving anchor plus tangential slip feedback."""
    rate = meta["rate"]
    frame = 1000 * units
    pts = np.array([[v[0] for v in row] for row in path]) * frame
    command = pts.copy()
    if low is not None:
        ratio = rate / 960
        for t in range(1, len(path)):
            command[t, 1:3] = (pts[t, 1:3] + ratio * command[t - 1, 1:3]) / (1 + ratio)
        # Calibrate only on the independent low-frequency arm, never on test residuals.
        if low["mount_test"]["on_time"] and low["max_drift_mm"] < 6.0:
            pos = np.asarray([[v["xyz"] for v in row] for row in low["poses"]]) * 100
            ctrl = np.asarray([[v["xyz"] for v in row] for row in low["controls"]]) * 100
            err = np.asarray(low["reference_mm"]) - pos[:, 0] + np.mean(pos[:, 1:3] - ctrl, axis=1)
            start = low["first"]
            slip = err[start:]
            normal = ctrl[start:, 1] - ctrl[start:, 0]
            length = np.linalg.norm(normal, axis=1, keepdims=True)
            if min(length[:, 0]) < 1.0e-6:
                raise ValueError("Coincident attachment centers")
            normal /= length
            slip = slip - (slip * normal).sum(1)[:, None] * normal
            if len(slip) > 2048:
                raise ValueError("Calibration horizon too long")
            D = np.diff(np.eye(len(slip)), n=2, axis=0)
            signal = np.linalg.solve(np.eye(len(slip)) + 9.0 * D.T @ D, slip)
            signal *= np.minimum(1.0, 3.0 / np.maximum(np.linalg.norm(signal, axis=1, keepdims=True), 1e-6))
            times = (np.arange(len(path)) - meta["first"]) / rate
            grid = np.arange(len(slip)) / low["rate"]
            if abs(grid[-1] - times[-1]) > 1e-6:
                raise ValueError("Calibration duration mismatch")
            interp = np.stack([np.interp(times, grid, y) for y in signal.T], axis=1)
            gain = np.clip((times + 0.08) / 0.08, 0.0, 1.0)
            gain = gain**2 * (3 - 2 * gain)
            command[:, 1:3] += (gain[:, None] * interp)[:, None, :]
    return [
        [((command[j, b] / frame if low is not None and b in (1, 2) else p), q) for b, (p, q) in enumerate(step)]
        for j, step in enumerate(path)
    ]


def _support_span_mm(snapshot, track, units):
    """Enclose the workspace about the load's initial origin, including rotations."""
    positions = np.array([[pose[0] for pose in step] for step in track])
    radius = np.array([np.linalg.norm(x - x.mean(0), axis=1).max() for x, _ in snapshot])
    distance = np.abs(positions[:, :, :2] - snapshot[0][0].mean(0)[:2]) + radius[None, :, None]
    return (distance.max((0, 1)) * 2.24 + 0.01 / units) * units * 1000


def _floor_clearance(state, actual, rotations, floor_mm):
    """Signed lowest vertex above the declared plane, independent of finite slab overlap."""
    probes = []
    for index, (vertices, _) in enumerate(state[:3]):
        # Match single-precision coordinates imported by Blender in the scaled world.
        verts = np.asarray(vertices, np.float32).astype(float) * 100
        lo = actual[:, index, 2] - floor_mm + np.min(rotations[:, index, 2] @ verts.T, axis=1)
        probes.append(dict(min_mm=float(lo.min()), step=int(np.argmin(lo)), below=int(np.sum(lo < -0.5))))
    return dict(level_mm=float(floor_mm), tolerance_mm=0.5, actors=probes, clear=all(not p["below"] for p in probes))


def _hold_probe(snapshot, units, sequence=None, trace=None, *, rate=48, support=None, support_span_mm=None, mount=None):
    """Isolated gravity test, no payload driver, optional explicit initial support, no stabilizer."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = rate
    bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    if sequence is not None and len(sequence) > world.point_cache.frame_end:
        scene.frame_end = len(sequence)
        world.point_cache.frame_end = len(sequence)
    world.substeps_per_frame = 960 // rate
    world.solver_iterations = 40
    world.use_split_impulse = True
    scale = 10 * units
    scene.gravity = (0, 0, -98.1)
    origin = snapshot[0][0].mean(0)
    actors = []
    for index, (xyz, faces) in enumerate(snapshot):
        center = xyz.mean(0)
        me = bpy.data.meshes.new("probe")
        me.from_pydata(((xyz - center) * scale).tolist(), [], faces)
        me.update()
        obj = bpy.data.objects.new("probe", me)
        scene.collection.objects.link(obj)
        obj.location = (center - origin) * scale
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.rigidbody.object_add()
        rb = obj.rigid_body
        rb.type = "ACTIVE" if index == 0 else "PASSIVE"
        rb.collision_shape = "MESH"
        rb.mass = 0.06
        rb.friction = 0.8
        rb.restitution = 0
        rb.use_margin = True
        rb.collision_margin = 0.0015
        rb.use_deactivation = False
        if sequence is not None and index > 0:
            rb.kinematic = True
            obj.rotation_mode = "QUATERNION"
            for step, poses in enumerate(sequence, 1):
                p, rot = poses[index]
                obj.location = (p - origin) * scale
                q = mathutils.Matrix(rot).to_quaternion()
                q.make_compatible(obj.rotation_quaternion)
                obj.rotation_quaternion = q
                obj.keyframe_insert(data_path="location", frame=step)
                obj.keyframe_insert(data_path="rotation_quaternion", frame=step)
            obj.location = (center - origin) * scale
            obj.rotation_quaternion = (1, 0, 0, 0)
        actors.append(obj)
    drives = []
    if mount is not None:
        _install_mounts(actors, mount["names"], mount["groups"], drives)
    if support is not None:
        pos = (np.array([origin[0], origin[1], support]) - origin) * scale
        pos[2] -= 0.05
        bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
        slab = bpy.context.object
        span = np.ptp(snapshot[0][0], axis=0) * scale * 1.12
        if support_span_mm is not None:
            span = support_span_mm * 0.01
        slab.dimensions = (span[0], span[1], 0.1)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bpy.ops.rigidbody.object_add()
        slab.rigid_body.type = "PASSIVE"
        slab.rigid_body.collision_shape = "BOX"
        slab.rigid_body.friction = 0.8
        if mount is not None:
            slab.rigid_body.collision_collections = tuple(i in (0, 1) for i in range(20))
        slab.rigid_body.use_margin = True
        slab.rigid_body.collision_margin = 0.0015
    positions = []
    steps = 12 if sequence is None else len(sequence) - 1
    for frame in range(1, steps + 2):
        scene.frame_set(frame)
        obj = actors[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
        if mount is not None:
            mount["controls"].append(_read_poses(drives))
        positions.append(np.array(obj.matrix_world.translation))
        if trace is not None:
            trace.append(_read_poses(actors))
    reference = positions[0] if sequence is None else np.array([(p[0][0] - origin) * scale for p in sequence])
    drift = np.linalg.norm(np.array(positions) - reference, axis=1) * 100
    return dict(
        duration_s=steps / rate,
        max_drift_mm=float(max(drift)),
        held=bool(max(drift) <= 2),
        engine=bpy.app.version_string,
    )


def _initial_support(scene, graph, body, names, others, units, floor):
    """Find a surface below the centre line, close to the object's lower extent."""
    eps = 0.001 / units
    low = body.lo[2]
    origin = body.center.copy()
    origin[2] = low + 2 * eps
    options = []
    for name in others:
        if name in names:
            continue
        surface = _Surface(scene.objects[name], graph)
        point, normal, _, _ = surface.tree().ray_cast(origin, (0, 0, -1), 3.01 * eps)
        if point is not None and abs(point.z - low) <= eps and normal.z > 0.95:
            options.append((abs(low - point.z), name, point.z))
    if options:
        _, name, height = min(options)
        return name, float(height)
    if floor is not None and abs(floor - low) <= eps:
        return None, float(floor)
    raise ValueError("Missing initial support")


def _travel_window(target_mm, first, pre_frames):
    """A supported motion can start already closed or stay low. Never infer a pickup."""
    if not 0 <= first < len(target_mm) or not np.isfinite(target_mm).all():
        raise ValueError("Invalid transport samples")
    movement = target_mm[first:] - target_mm[first]
    distance = np.linalg.norm(movement, axis=1)
    peak = int(distance.argmax())
    if distance[peak] < 10:
        raise ValueError("Less than 10 mm of transport in the declared interval")
    return dict(
        peak=first + peak,
        travel_mm=float(distance[peak]),
        rise_mm=float(movement[:, 2].max()),
        approach_frames=pre_frames,
        truncated=pre_frames < 3,
    )


def _pickup_record(scene, graph, grip, span, population, data):
    units = scene.unit_settings.scale_length
    rate = data["rate"]
    fps = scene.render.fps / scene.render.fps_base
    div = round(rate / fps)
    if div < 1 or abs(div * fps - rate) > 1.0e-5:
        raise ValueError("Replay frequency must be a multiple of native frame rate")
    start, end = int(span[0]), int(span[-1])
    begin = max(scene.frame_start, start - round(0.37 * fps))
    travel = data.get("transport_only", False)
    if len(span) < 3 or (not travel and start - begin < 3):
        raise ValueError("Insufficient pre-contact or carry frames")
    scene.frame_set(begin)
    names = list(grip)
    if data["context"]:
        names.extend(n for n in population if n not in grip)
    actors = [scene.objects[n] for n in names]
    parts = [_Surface(obj, graph) for obj in actors]
    support, plane = _initial_support(scene, graph, parts[0], grip, population, units, data["floor"])
    gaps = [_clearance(parts[0], pad)[0] for pad in parts[1:3]]
    centers = np.array([p.center for p in parts])
    initial = np.array([np.linalg.inv(np.array(o.matrix_world)) for o in actors])
    state = [p.snapshot() for p in parts]
    snapshots = []
    first = (start - begin) * div
    worst = 0.0
    for j in range((end - begin) * div + 1):
        scene.frame_set(begin + j // div, subframe=(j % div) / div)
        transforms = np.array([np.array(obj.matrix_world) for obj in actors]) @ initial
        rots = transforms[:, :3, :3]
        if not np.allclose(rots.swapaxes(1, 2) @ rots, np.eye(3), atol=0.0003) or np.min(np.linalg.det(rots)) < 0:
            raise ValueError("Nonrigid transform")
        positions = (rots @ centers[:, :, None])[:, :, 0] + transforms[:, :3, 3]
        for i, obj in enumerate(actors):
            current = _Surface(obj, graph)
            xyz, faces = state[i]
            if xyz.shape != current.xyz.shape or current.faces != faces:
                raise ValueError("Changing topology")
            delta = _apply_pose(transforms[i], xyz) - current.xyz
            worst = max(worst, float(np.max(np.linalg.norm(delta, axis=1))) * units * 1000)
        snapshots.append(list(zip(positions, rots, strict=True)))
    if worst > 0.05:
        raise ValueError("Geometry is not rigid")
    target = np.array([step[0][0] for step in snapshots])
    lift = (target[:, 2] - target[0, 2]) * (1000 * units)
    # The last native frame interval may already interpolate the lift. Check up to its left boundary.
    if not travel and (np.max(np.abs(lift[: first - div + 1])) > 2 or np.max(lift) < 10):
        raise ValueError("No supported pickup with at least 10 mm lift")
    proxy = not data["context"] or support is None
    meta = dict(
        begin=begin,
        start=start,
        end=end,
        rate=rate,
        roles=names,
        initial_support=support,
        support_proxy=proxy,
        initial_height=float(plane),
        initial_gaps_mm=[float(g * units * 1000) if g >= 0 else None for g in gaps],
        started_open=bool(min(gaps) * units * 1000 > 0.30),
        max_shape_error_mm=worst,
        peak_target_mm=float(lift.max()),
        first=first,
        peak=int(np.argmax(lift)),
    )
    if travel:
        meta["travel_window"] = _travel_window(target * (1000 * units), first, start - begin)
        meta["peak"] = meta["travel_window"]["peak"]
    if data.get("mount", {}).get("calibration") and data["context"]:
        # Still at the end of the author-specified transfer. Identify the actual
        # surface here; the initial support can belong to a different part.
        end_body = _Surface(actors[0], graph)
        try:
            obstacle, z = _initial_support(scene, graph, end_body, grip, population, units, data["floor"])
        except ValueError:
            pass
        else:
            # A moving support cannot be treated as a fixed height.
            still = True
            if obstacle is not None:
                index = names.index(obstacle)
                p, r = snapshots[-1][index]
                still = all(
                    np.linalg.norm(row[index][0] - p) * units < 1e-5 and np.allclose(row[index][1], r, atol=1e-5)
                    for row in snapshots[-round(rate * 0.35) :]
                )
            if still:
                meta["landing"] = dict(
                    surface=obstacle,
                    z_mm=float(z - state[0][0].mean(0)[2]) * (units * 1000),
                    goal_mm=float(end_body.lo[2] - z) * (units * 1000),
                )
    # Other geometry can support the load initially without supporting its entire motion.
    if data["context"] and data["floor"] is not None:
        return meta, state, snapshots, data["floor"]
    return meta, state, snapshots, plane if proxy else None


def _brake_mounts(commands, rate, units, duration, stop, offset):
    """Apply the same C2 vertical correction to the two drives. Preserve the load."""
    trial = [list(row) for row in commands]
    u = np.clip(1 - (stop - np.arange(len(trial), dtype=float)) / (duration * rate), 0, 1)
    weights = u**3 * (10 - 15 * u + 6 * u**2)
    for i in np.flatnonzero(weights > 0):
        correction = np.array([0.0, 0.0, offset * weights[i] / (1000 * units)])
        for j in (1, 2):
            p, rot = trial[i][j]
            trial[i][j] = p + correction, rot
    return trial


def _placement_control(state, units, path, commands, meta, trace, support, span, mount):
    """Test bounded drive changes in the same world, without steering the payload."""
    landing = meta["landing"]
    rate = meta["rate"]
    motion = np.array([step[0][0] for step in path])
    ref = (motion - motion[0]) * 1000 * units
    z = ref[:, 2] - ref[-1, 2]
    if max(z) < 10:
        return
    last = int(np.flatnonzero(z >= 3)[-1])
    if len(z) - last > 0.35 * rate or np.linalg.norm(ref[last, :2] - ref[-1, :2]) > 10 or min(z[last:]) < -0.2:
        return
    vertices = state[0][0]
    x = np.asarray((vertices - vertices.mean(0)) * (10 * units), np.float32).astype(float) * 100
    intended = np.array([v[0][1] for v in path])

    def assess(trial):
        act = np.array([b[0]["xyz"] for b in trial]) * 100
        rot = np.array([np.array(mathutils.Quaternion(t[0]["quat"]).to_matrix()) for t in trial])
        error = np.linalg.norm((act - ref)[meta["first"] :], axis=1)
        turn = np.rad2deg(np.arccos(np.clip((np.sum(rot * intended, axis=(1, 2)) - 1) * 0.5, -1, 1)))
        distance = act[last:, 2] + (rot[last:, 2] @ x.T).min(1) - landing["z_mm"]
        near = distance < 0.3
        return dict(
            contact=last + int(np.argmax(near)) if near.any() else len(trial) - 1,
            minimum=float(distance.min()),
            final=float(distance[-1]),
            error=float(error.max()),
            angle=float(turn[meta["first"] :].max()),
        )

    def valid(d):
        return d["minimum"] >= 0 and d["final"] <= 0.5 and d["error"] <= 2 and d["angle"] <= 6

    initial = assess(trace)
    tests = [dict(offset=0.0, **initial)]
    landing.update(probes=tests, chosen=0, clear=valid(initial))
    if valid(initial) or initial["error"] > 3 or initial["angle"] > 6:
        return
    speed = abs(z[last] - z[last + 1]) * rate
    duration = float(np.clip(16 / max(speed, 0.01), 0.075, 0.18))
    best = None
    # Distinguish first contact from the end of the carry. Fixed budget per timing.
    for seconds, stop in ((duration, initial["contact"]), (0.18, len(commands) - 1)):
        offset, previous = 0.0, initial
        lower, upper = -2.0, 2.0
        for _ in range(3):
            if previous["minimum"] < 0:
                lower = offset
                step = 0.30 - previous["minimum"]
            else:
                upper = offset
                step = 0.23 - previous["final"]
            offset += step
            if not lower < offset < upper:
                offset = 0.5 * (lower + upper)
            proposal = _brake_mounts(commands, rate, units, seconds, stop, offset)
            test_mount = dict(mount, controls=[])
            measured = []
            _hold_probe(
                state, units, proposal, measured, rate=rate, support=support, support_span_mm=span, mount=test_mount
            )
            previous = assess(measured)
            tests.append(dict(offset=offset, end=stop, duration=seconds, **previous))
            if valid(previous):
                if best is None or abs(offset) < best[0]:
                    best = abs(offset), proposal, test_mount["controls"], measured, len(tests) - 1
                break
    if best is not None:
        _, schedule, controls, replay, selected = best
        commands[:] = schedule
        mount["controls"] = controls
        trace[:] = replay
        landing.update(chosen=selected, clear=True)


def _pickup_metrics(target, actual, intended_rot, actual_rot, first, peak):
    shift = np.linalg.norm(actual - target, axis=2)
    cos = (np.einsum("ijkl,ijkl->ij", intended_rot, actual_rot) - 1) * 0.5
    angle = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
    drift = float(shift[first:, 0].max())
    turn = float(angle[first:, 0].max())
    expected = float(target[peak, 0, 2])
    achieved = float(actual[peak, 0, 2])
    jaw = float(shift[:, 1:].max())
    rotation = float(angle[:, 1:].max())
    executed = jaw <= 0.01 and rotation <= 0.1
    lifted = expected >= 10 and abs(achieved - expected) <= 0.2 * expected
    return dict(
        driver_error_mm=jaw,
        driver_error_deg=rotation,
        status="evaluated" if executed else "driver_mismatch",
        peak_actual_mm=achieved,
        on_time=lifted and executed,
        max_drift_mm=drift,
        max_angle_deg=turn,
        full_drift_mm=float(shift[:, 0].max()),
        passed=lifted and executed and drift <= 2 and turn <= 6,
    )


def _add_entry(scene, graph, grip, data, meta, state, path, support):
    """Synthesize a separate start pose, before the unmodified original commands."""
    if meta["started_open"] or support is None or not data["context"] or data["floor"] is None:
        raise ValueError("Need an initially closed, supported grasp")
    group = next(g for g in data["contract"]["groups"] if grip[1] in g)
    if len(group) != 5 or grip[0] in group or grip[2] not in group:
        raise ValueError("Expected paired pads, two links and a pivot")
    scale = 1000 * scene.unit_settings.scale_length
    scene.frame_set(meta["begin"])
    parts = {name: _Surface(scene.objects[name], graph) for name in group}
    body = _Surface(scene.objects[grip[0]], graph)
    up = _unit(-np.asarray(scene.gravity))
    _, axis, close, sides, pin = _hinge_model(parts, grip[1:3], up)
    pivot = parts[pin].center
    release = 2.0
    angles = []
    for name, side in zip(grip[1:3], (-1.0, 1.0), strict=True):
        arm = parts[name].center - pivot
        lever = np.cross(axis, arm) @ close * scale
        if abs(lever) < 10:
            raise ValueError("Indeterminate contact lever")
        sign = np.sign(lever) * side
        lo, hi = 0.0, 0.12
        for _ in range(15):
            q = (lo + hi) / 2
            radial = (_turn(axis, sign * q) - np.eye(3)) @ arm
            if radial @ close * scale * side < release:
                lo = q
            else:
                hi = q
        if hi >= 0.11999:
            raise ValueError("Insufficient opening range")
        angles.append(float(hi * sign))

    def ease(t):
        t = max(0.0, min(1.0, t))
        return t**3 * (10 - 15 * t + 6 * t * t)

    names = meta["roles"]
    count = meta["rate"] // 2
    prefix = []
    gaps = []
    height = 0.0
    for step in range(count):
        t = step / count
        opening = 1.0 - ease((t - 0.52) / 0.40)
        turns = {pin: np.eye(3)}
        for side, angle in zip(sides, angles, strict=True):
            for name in side:
                turns[name] = _turn(axis, angle * opening)
        if step == 0:
            bottom = min((_apply_pose(_rigid(turns[n], pivot, np.zeros(3)), parts[n].xyz) @ up).min() for n in group)
            height = max(0.0, max(body.xyz @ up) - bottom + release / scale)
            if height > 0.5 * body.size:
                raise ValueError("Unbounded entry height")
        dz = up * height * (1.0 - ease(t / 0.5))
        poses = list(path[0])
        for name, U in turns.items():
            j = names.index(name)
            p, r = path[0][j]
            poses[j] = ((p - pivot) @ U.T + pivot + dz, U @ r)
            if j in (1, 2) and not step:
                pts, faces = state[j]
                posed = (pts - pts.mean(0)) @ poses[j][1].T + poses[j][0]
                other = _Surface.fragment(posed, slice(None), faces)
                gaps.append((j, float(_actual_gap(body, other) * scale)))
        prefix.append(poses)
    initial = [gap for _, gap in sorted(gaps)]
    if len(initial) != 2 or not np.isfinite(initial).all() or min(initial) < release - 0.001:
        raise ValueError("Failed to separate both surfaces")

    # Bake the open world pose before adding rigid bodies. No first-frame reset impulse.
    sequence = prefix + path
    for name in group:
        j = names.index(name)
        p0, r0 = sequence[0][j]
        x, f = state[j]
        state[j] = ((x - x.mean(0)) @ r0.T + p0, f)
        for row in sequence:
            p, r = row[j]
            row[j] = p, r @ r0.T
    meta.update(
        initial_gaps_mm=initial,
        started_open=True,
        synthetic_entry=dict(
            samples=count, seconds=count / meta["rate"], height_mm=height * scale, angle_deg=np.rad2deg(angles).tolist()
        ),
    )
    meta["first"] += count
    meta["peak"] += count
    return meta, state, sequence, support


def _entry_drive(path, meta, groups, plan, units):
    """Translate the whole mechanism, never the load. Return the pre-braking commands otherwise."""
    if not plan:
        return path
    stop, offset = plan["stop"], plan["offset_mm"]
    if not meta["first"] < stop < len(path) or not 0 < offset <= 2.0:
        raise ValueError("Invalid landing correction")
    names = meta["roles"]
    group = next(g for g in groups if names[1] in g)
    if names[0] in group or names[2] not in group:
        raise ValueError("Invalid drive group")
    ids = [i for i, n in enumerate(names) if n in group]
    u = np.clip(1 - (stop - np.arange(len(path))) / (0.18 * meta["rate"]), 0.0, 1.0)
    weights = u**3 * (10 - 15 * u + 6 * u * u)
    trial = [list(row) for row in path]
    for t in np.flatnonzero(weights > 0):
        for i in ids:
            p, r = path[t][i]
            trial[t][i] = p + np.array([0.0, 0.0, offset * weights[t] / (1000 * units)]), r
    meta["entry_brake"] = plan
    return trial


def _pickup_replay(scene, data):
    contract = data["contract"]
    graph = bpy.context.evaluated_depsgraph_get()
    units = scene.unit_settings.scale_length
    if not np.allclose(_unit(-np.array(scene.gravity)), [0, 0, 1], atol=1.0e-4):
        raise ValueError("Only Z-up scenes supported")
    population = sum(contract["groups"], [])
    route = data.get("mount")
    entry = route.get("entry") if route else None
    jobs = []
    records = []
    for i, (names, frames) in enumerate(zip(contract["grasps"], contract["windows"], strict=True)):
        if not frames:
            records.append(dict(grasp=i, status="unobserved"))
            continue
        if min(frames) < scene.frame_start or max(frames) > scene.frame_end:
            raise ValueError("Contact window outside the scene")
        for j, span in enumerate(np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1)):
            row = dict(grasp=i, interval=j, start=int(span[0]), end=int(span[-1]))
            records.append(row)
            if route is not None and [i, j] not in route["intervals"]:
                row.update(status="ineligible", reason="No observed supported closure for these two links")
                continue
            try:
                job = _pickup_record(scene, graph, names, span, population, data)
                if entry is not None:
                    job = _add_entry(scene, graph, names, data, *job)
            except ValueError as exc:
                row.update(status="unavailable", reason=str(exc))
            else:
                jobs.append((row, job))
    for row, (meta, state, path, support) in jobs:
        trace = []
        mount = None
        commands = path
        if route is not None:
            mount = dict(names=meta["roles"], groups=contract["groups"], controls=[])
            low = route.get("calibration")
            if low is not None:
                item = next(
                    (r for r in low if r["grasp"] == row["grasp"] and r.get("interval") == row["interval"]), None
                )
                if not item or not item.get("controls"):
                    row.update(status="unavailable", reason="No calibration trace")
                    continue
                low = item
            # Establish the joints at rest. Retain every extra step in the contact audit.
            path = [path[0]] * 4 + path
            meta["first"] += 4
            meta["peak"] += 4
            if "travel_window" in meta:
                meta["travel_window"]["peak"] = meta["peak"]
            row["settling"] = 4
            commands = _mount_path(path, meta, low, units)
            if entry is not None:
                key = f"{row['grasp']}/{row['interval']}"
                commands = _entry_drive(path, meta, contract["groups"], entry.get(key), units)
        workspace = data["context"] and data["floor"] is not None
        floor_span = _support_span_mm(state, commands, units) if workspace else None
        _hold_probe(
            state, units, commands, trace, rate=meta["rate"], support=support, support_span_mm=floor_span, mount=mount
        )
        if mount is not None and "landing" in meta:
            _placement_control(state, units, path, commands, meta, trace, support, floor_span, mount)
        points = np.array([[p[0] for p in step] for step in path])
        target = (points - points[0, 0]) * (1000 * units)
        actual = np.array([[pose["xyz"] for pose in step] for step in trace]) * 100
        ref = np.array([[p[1] for p in step] for step in path])
        rot = np.array([[np.array(mathutils.Quaternion(p["quat"]).to_matrix()) for p in step] for step in trace])
        summary = _pickup_metrics(target, actual, ref, rot, meta["first"], meta["peak"])
        row.update(meta, **summary)
        if "travel_window" in meta:
            # The peak index refers to total displacement. Vertical pickup
            # criteria have no interpretation on this diagnostic.
            row.update(passed=None, on_time=None)
        if workspace:
            local = [((x - x.mean(0)) * (10 * units), faces) for x, faces in state[:3]]
            floor_mm = (support - state[0][0].mean(0)[2]) * units * 1000
            row["floor_clearance"] = _floor_clearance(local, actual, rot, floor_mm)
            if entry is not None:
                x = np.asarray(local[0][0], np.float32).astype(float) * 100
                row["bottom_mm"] = (actual[:, 0, 2] + (rot[:, 0, 2] @ x.T).min(1) - floor_mm).tolist()
                row["desired_bottom_mm"] = (target[:, 0, 2] + (ref[:, 0, 2] @ x.T).min(1) - floor_mm).tolist()
        if mount is not None:
            ctrl = mount["controls"]
            programmed = np.array([[p[0] for p in step] for step in commands])
            programmed = (programmed - programmed[0, 0]) * (1000 * units)
            # Separately report commanded mount accuracy and actual finger tracking.
            mount_pos = actual.copy()
            mount_rot = rot.copy()
            mount_pos[:, 1:3] = 100 * np.array([[p["xyz"] for p in step] for step in ctrl])
            mount_rot[:, 1:3] = np.array(
                [[np.asarray(mathutils.Quaternion(p["quat"]).to_matrix()) for p in step] for step in ctrl]
            )
            row.update(
                controls=ctrl,
                mount_offsets=(programmed[:, 1:3] - target[:, 1:3]).tolist(),
                mount_test=_pickup_metrics(programmed, mount_pos, ref, mount_rot, meta["first"], meta["peak"]),
            )
            if "travel_window" in meta:
                row["mount_test"].update(passed=None, on_time=None)
        if data["trace"]:
            row.update(poses=trace, reference_mm=target[:, 0].tolist())
        if data.get("audit_volume"):
            # Match the local coordinates of the exact visible meshes in _hold_probe.
            row["contact_surfaces"] = [
                dict(
                    xyz_mm=(np.asarray((x - x.mean(0)) * (10 * units), np.float32).astype(float) * 100).tolist(),
                    faces=faces,
                )
                for x, faces in state
            ]
            if support is not None:
                vertices = state[0][0]
                center_z = (support - vertices.mean(0)[2]) * units * 1000 - 5
                span = np.ptp(vertices, axis=0) * units * 1000 * 1.12
                if floor_span is not None:
                    span = floor_span
                row["support_box"] = dict(
                    center_mm=[0, 0, float(center_z)], size_mm=[float(span[0]), float(span[1]), 10.0]
                )
    return dict(records=records, engine=bpy.app.version_string, context=data["context"], units=units)


def _key_pad_offsets(scene, corrections):
    for name, records in corrections.items():
        obj = scene.objects[name]
        if obj.constraints or obj.parent_type != "OBJECT":
            raise ValueError("Correction requires unconstrained object parenting")
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data.action = obj.animation_data.action.copy()
        # Maintain the original local delta outside the contact window.
        keys = []
        for f in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(f)
            local = np.asarray(obj.delta_location)
            delta = records.get(f, np.zeros(3))
            if obj.parent:
                basis = np.asarray((obj.parent.matrix_world @ obj.matrix_parent_inverse).to_3x3())
                delta = np.linalg.solve(basis, delta)
            keys.append((f, local + delta))
        for f, value in keys:
            obj.delta_location = value
            obj.keyframe_insert(data_path="delta_location", frame=f)


def _motion_curves(scene):
    seen = set()
    for obj in scene.objects:
        if obj.type in ("CAMERA", "LIGHT") or not obj.animation_data:
            continue
        action = obj.animation_data.action
        if not action or action in seen:
            continue
        seen.add(action)
        if hasattr(action, "layers"):
            curves = [
                c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves
            ]
        else:
            curves = action.fcurves
        for c in curves:
            if (
                c.data_path in {"location", "delta_location", "rotation_quaternion", "rotation_euler", "scale"}
                and len(c.keyframe_points) > 1
                and not c.modifiers
            ):
                yield c


def _component_links(xyz, faces, *, remainder=None):
    """Find an unambiguous pair of elongated islands in a larger mesh.

    Only an observation. Parallel trim and other decorative features may also match.
    """
    n = len(xyz)
    if n < 12 or n > 200000 or len(faces) < 8:
        return None
    tri = np.asarray(faces, dtype=np.int64)
    a, b = tri.reshape(-1), np.roll(tri, 1, axis=1).reshape(-1)
    labels = np.arange(n)
    while True:
        u, v = labels[a], labels[b]
        if np.array_equal(u, v):
            break
        np.minimum.at(labels, np.maximum(u, v), np.minimum(u, v))
        labels = labels[labels]
    ids, counts = np.unique(labels, return_counts=True)
    if len(ids) < 3 or len(ids) > 128:
        return None
    extent = np.linalg.norm(np.ptp(xyz, axis=0))
    if extent < 1.0e-9:
        return None
    parts = []
    for island, count in zip(ids, counts, strict=True):
        if count < 8:
            continue
        sel = np.flatnonzero(labels == island)
        x = xyz[sel]
        c = x.mean(0)
        _, s, vt = np.linalg.svd((x - c) / np.sqrt(len(x)), full_matrices=False)
        # Reject plates and thin parallel strips before matching two long links.
        if s[0] < 0.08 * extent or s[0] < 1.8 * s[1] or s[2] < 0.25 * s[1] or s[2] < 0.003 * extent:
            continue
        parts.append((sel, s, c, vt[0]))
    matches = []
    for (a, sa, ca, va), (b, sb, cb, vb) in combinations(parts, 2):
        dist = np.linalg.norm(cb - ca)
        # Open jaws are often mirrored, with strongly diverging principal axes.
        normal = (cb - ca) / max(dist, 1e-12)
        mirrored = va - 2 * (va @ normal) * normal
        if (
            abs(len(a) - len(b)) > 0.15 * max(len(a), len(b))
            or dist < 0.06 * extent
            or np.linalg.norm(sa - sb) > 0.07 * max(np.linalg.norm(sa), np.linalg.norm(sb))
            or max(abs(va @ vb), abs(mirrored @ vb)) < 0.95
            or max(abs(va @ (cb - ca)), abs(vb @ (cb - ca))) > 0.55 * dist
        ):
            continue
        pieces = []
        for indices in (a, b):
            fs = tri[labels[tri[:, 0]] == labels[indices[0]]]
            pieces.append((indices, np.searchsorted(indices, fs).tolist()))
        matches.append(pieces)
    if len(matches) != 1:
        return None
    pair = matches[0]
    if remainder is not None:
        # Keep original vertex indices. An independently moving object may
        # have been authored as another island inside this very same mesh.
        used = {labels[indices[0]] for indices, _ in pair}
        for island in ids:
            if island in used:
                continue
            fs = tri[labels[tri[:, 0]] == island]
            if len(fs):
                indices = np.flatnonzero(labels == island)
                remainder.append((indices, np.searchsorted(indices, fs).tolist()))
    return pair


def _observe_links(routers, history, meshes, group, units, frame):
    for name, (links, count, faces, others) in routers.items():
        tool = meshes[name]
        if len(tool.xyz) != count or tool.faces != faces:
            history[name]["valid"] = False
            continue
        pads = [_Surface.fragment(tool.xyz, *link) for link in links]
        rec = history[name]
        if pads[0].intersects(pads[1]):
            rec["internal"].append(int(frame))
        rec["openings_mm"].append(float(np.linalg.norm(pads[0].center - pads[1].center) * units * 1000))
        for indices, triangles in others:
            island = _Surface.fragment(tool.xyz, indices, triangles)
            if all(pad.intersects(island) for pad in pads):
                # A common attachment is also possible. Do not infer that the
                # island is a free body or count this as an external collision.
                seed = int(indices[0])
                if seed not in rec["shared"]:
                    rec["shared"][seed] = dict(
                        vertex=seed,
                        vertices=len(indices),
                        diagonal_mm=float(island.size * units * 1000),
                        frames=[],
                    )
                rec["shared"][seed]["frames"].append(int(frame))
        for target, body in meshes.items():
            if group[name] == group[target]:
                continue
            margin = 0.10 * min(body.size, tool.size)
            if any(np.any(pad.lo > body.hi + margin) or np.any(pad.hi < body.lo - margin) for pad in pads):
                continue
            gaps = [_clearance(body, p)[0] for p in pads]
            if max(gaps) > margin:
                continue
            row = rec["targets"].setdefault(target, [])
            row.append(
                [
                    int(frame),
                    *[float(g * 1000 * units) if g >= 0 else None for g in gaps],
                    (body.center * 1000 * units).tolist(),
                ]
            )


def _link_checks(history):
    """Do not let target discovery hide self-crossings and compound geometry."""

    def windows(values):
        frames = np.asarray(values, dtype=int)
        return [[int(s[0]), int(s[-1])] for s in np.split(frames, 1 + np.flatnonzero(np.diff(frames) > 1)) if s.size]

    result = []
    for name, rec in history.items():
        if not rec["valid"] or not rec["openings_mm"]:
            continue
        shared = []
        for witness in rec.get("shared", {}).values():
            item = witness.copy()
            frames = item.pop("frames")
            shared.append(dict(item, crossing=len(frames), windows=windows(frames)))
        result.append(
            dict(
                tool=name,
                link_vertices=rec.get("seeds", []),
                aperture_range_mm=float(np.ptp(rec["openings_mm"])),
                internal=dict(
                    observed=len(rec["openings_mm"]),
                    crossing=len(rec["internal"]),
                    windows=windows(rec["internal"]),
                ),
                shared_islands=sorted(shared, key=lambda a: (-a["diagonal_mm"], a["vertex"])),
            )
        )
    return result


def _link_evidence(history):
    """Detect co-motion and report gaps for a second pass, never grant a grasp verdict."""
    result = []
    for item in _link_checks(history):
        name = item["tool"]
        rec = history[name]
        span = item["aperture_range_mm"]
        self_check = item["internal"]
        for target, obs in rec["targets"].items():
            if len(obs) < 3:
                continue
            centers = np.array([r[-1] for r in obs])
            frames = np.asarray([r[0] for r in obs])
            speed = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            moves = int(((speed > 0.05) & (np.diff(frames) == 1)).sum())
            if moves < 2:
                continue
            gaps = np.array([[a, b] for _, a, b, _ in obs], dtype=float)
            joint = np.isfinite(gaps).all(axis=1)
            near = int(((gaps <= 2.0).all(axis=1) & joint).sum())
            if not near and joint.all():
                continue
            result.append(
                dict(
                    tool=name,
                    target=target,
                    aperture_range_mm=span,
                    internal=self_check,
                    moving_intervals=moves,
                    bilateral_near=near,
                    crossing=int((~joint).sum()),
                    observed=len(obs),
                    windows=[
                        [int(s[0]), int(s[-1])] for s in np.split(frames, 1 + np.flatnonzero(np.diff(frames) > 1))
                    ],
                    minimum_mm=[float(np.nanmin(a)) if np.isfinite(a).any() else None for a in gaps.T],
                )
            )
    return result


class _NativePaths:
    """Collect original, evaluated meshes for the optional curved-path check."""

    def __init__(self, length):
        self.length = length
        self.error = "No interval" if length < 2 else None
        self.points = {}
        self.faces = {}

    def add(self, frame, meshes, scale):
        if self.error:
            return
        if frame == 0:
            if sum(len(m.xyz) for m in meshes.values()) * self.length > 8_000_000:
                self.error = "Motion exceeds the trajectory budget"
                return
            for name, m in meshes.items():
                self.points[name] = np.empty((self.length, *m.xyz.shape), dtype=float)
                self.faces[name] = m.faces
        for name, m in meshes.items():
            if self.points[name].shape[1:] != m.xyz.shape or not m.faces or self.faces[name] != m.faces:
                self.error = f"Missing triangles or topology change on {name} at index {frame}"
                return
            self.points[name][frame] = m.xyz * scale

    def save(self, out_dir):
        if self.error:
            return self.error
        for i, name in enumerate(self.points):
            np.savez(out_dir / f"native_{i}.npz", name=name, points=self.points[name], faces=self.faces[name])
        self.points.clear()
        return None


class _DeclaredPlane:
    """One shared Z support height, only when explicitly part of the contract."""

    def __init__(self, z, units):
        if type(z) not in (int, float) or not np.isfinite(z) or not np.isfinite(units) or units <= 0:
            raise ValueError("Expected a finite support level and positive unit scale")
        self.z = z
        self.scale = units * 1000
        self.limit = 0.1
        self.samples = self.below = self.deep = 0
        self.actors = {}

    def add(self, meshes):
        if not meshes or (self.samples and self.actors.keys() != meshes.keys()):
            raise ValueError("Missing mesh in support comparison")
        low = float("inf")
        for name, obj in meshes.items():
            xyz = obj.xyz
            if not len(xyz):
                raise ValueError("Empty support geometry")
            d = float((float(xyz[:, 2].min()) - self.z) * self.scale)
            if not np.isfinite(d):
                raise ValueError("Invalid support distance")
            stats = self.actors.setdefault(name, dict(min_mm=d, minimum_tick=self.samples, below=0, deep=0))
            if d < stats["min_mm"]:
                stats.update(min_mm=d, minimum_tick=self.samples)
            stats["below"] += int(d < -self.limit)
            stats["deep"] += int(d < -1.0)
            low = min(low, d)
        self.below += int(low < -self.limit)
        self.deep += int(low < -1.0)
        self.samples += 1

    def report(self):
        return dict(
            z=self.z,
            samples=self.samples,
            limit_mm=self.limit,
            below=self.below,
            deep=self.deep,
            actors=self.actors,
            clear=self.samples > 0 and self.below == 0,
        )


def _replay(scene, contract, out_dir, substeps, propose, clock, sweep, rotation_audit=False):
    groups = contract["groups"]
    grips = contract.get("grasps", [])
    group = {n: i for i, g in enumerate(groups) for n in g}
    if len(groups) < 2 or any(not g for g in groups) or len(group) != sum(map(len, groups)):
        raise ValueError("Expected at least two disjoint, nonempty physical assemblies")
    for name in group:
        if not isinstance(name, str) or scene.objects[name].type != "MESH":
            raise ValueError("Each role must reference an existing mesh")
    for body, left, right in grips:
        if len({body, left, right}) < 3 or group[body] in (group[left], group[right]):
            raise ValueError("Expected a separate payload and two distinct contact faces")
    pairs = [(a, b) for a, b in combinations(group, 2) if group[a] != group[b]]
    start, end = scene.frame_start, scene.frame_end
    if end < start or substeps not in range(1, 129):
        raise ValueError("Invalid timeline or subdivision")
    graph = bpy.context.evaluated_depsgraph_get()
    units = scene.unit_settings.scale_length
    tolerance = 0.002 / units
    windows = contract.get("windows")
    if windows is not None and len(windows) != len(grips):
        raise ValueError("Invalid contact windows")

    def surfaces(t):
        scene.frame_set(int(np.floor(t)), subframe=float(t % 1))
        return {k: _Surface(scene.objects[k], graph) for k in group}

    def crossing(s):
        return [(a, b) for a, b in pairs if s[a].intersects(s[b])]

    events = []
    gaps = [[] for _ in grips]
    snapshots = {}
    candidates = {}
    corrections = {}
    prev = {}
    ccd = _SweepBuffer(out_dir, group, pairs) if sweep else None
    native = _NativePaths(end - start + 1) if rotation_audit else None
    pending = [[] for _ in grips]
    routers, history = {}, {}
    declared = {n for g in grips for n in g}
    # The inter-assembly test intentionally omits pairs installed on the same carrier.
    internal = {tuple(sorted((a, b))): [] for _, a, b in grips if group[a] == group[b]}
    # Preserve the authored motion separately from any later free-body trace.
    fps = float(scene.render.fps / scene.render.fps_base)
    paths = {name: dict(centers_mm=[], stable=True) for name, _, _ in grips}
    plane = _DeclaredPlane(contract["floor_z"], units) if contract.get("floor_z") is not None else None
    for j in range((end - start) * substeps + 1):
        t = start + j / substeps
        meshes = surfaces(t)
        if plane:
            plane.add(meshes)
        for name, track in paths.items():
            obj = meshes[name]
            topology = hashlib.sha256(np.ascontiguousarray(obj.faces, dtype="<i4").tobytes()).hexdigest()
            if not j:
                track.update(vertices=len(obj.xyz), topology=topology)
            if track["vertices"] != len(obj.xyz) or track["topology"] != topology:
                track["stable"] = False
            track["centers_mm"].append((obj.center * (units * 1000)).tolist())
        hits = crossing(meshes)
        for (a, b), ticks in internal.items():
            if meshes[a].intersects(meshes[b]):
                ticks.append(j)
        if ccd:
            ccd.add(j, meshes, hits)
        if native and j % substeps == 0:
            native.add(j // substeps, meshes, units * 1000)
        if hits:
            events.append([j, hits])
        if j == 0:
            for n, obj in meshes.items():
                if n in declared:
                    continue
                others = []
                parts = _component_links(obj.xyz, obj.faces, remainder=others)
                if parts is not None:
                    routers[n] = (parts, len(obj.xyz), obj.faces, others)
                    history[n] = dict(
                        valid=True,
                        openings_mm=[],
                        targets={},
                        internal=[],
                        shared={},
                        seeds=[int(indices[0]) for indices, _ in parts],
                    )
        if routers and j % substeps == 0:
            _observe_links(routers, history, meshes, group, units, start + j // substeps)
        if j % substeps or not grips:
            continue
        f = start + j // substeps
        for i, (target, left, right) in enumerate(grips):
            body, a, b = [meshes[k] for k in (target, left, right)]
            p, q = _clearance(body, a), _clearance(body, b)
            motion = 0 if i not in prev else float(np.linalg.norm(body.center - prev[i]))
            prev[i] = body.center
            near = max(p[0], q[0]) <= 0.2 * body.size
            engaged = f in windows[i] if windows is not None else near and motion > body.size * 1e-4
            if not engaged:
                continue
            pending[i].append(f)
            bilateral = all(0 <= dist <= tolerance for dist in [p[0], q[0]])
            gaps[i].append([f, p[0] * units if p[0] >= 0 else None, q[0] * units if q[0] >= 0 else None, bilateral])
            forced = contract.get("probe_frames", {}).get(str(i))
            if (forced == f) or (forced is None and (i not in snapshots or motion > snapshots[i][0])):
                snapshots[i] = (motion, f, [obj.snapshot() for obj in [body, a, b]])
            if propose:
                for name, pad, peer, measure in [(left, a, b, p), (right, b, a, q)]:
                    key = (name, f)
                    distance = max(0, p[0]) + max(0, q[0])
                    if key not in candidates or distance < candidates[key][0]:
                        candidates[key] = (distance, _pad_offset(body, pad, peer, measure, tolerance))
    if ccd:
        ccd.flush()
    path_error = native.save(out_dir) if native else None
    # Snapshot driver trajectories before changing the action in proposal mode.
    fixed = []
    if propose:
        for (name, f), (_, vec) in candidates.items():
            if np.linalg.norm(vec) > 1e-9:
                corrections.setdefault(name, {})[f] = vec
        _key_pad_offsets(scene, corrections)
        # Replace interpolation only on transient crossings, preserving frame endpoints.
        ticks = {j for j, _ in events}
        intervals = {
            j // substeps
            for j in ticks
            if j % substeps and j // substeps * substeps not in ticks and (j // substeps + 1) * substeps not in ticks
        }
        frames = np.arange(start, end + 1)
        if clock is None:
            clock = frames
        clock = np.asarray(clock, dtype=float)
        if (
            clock.shape != frames.shape
            or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0)
            or clock[0] != start
            or clock[-1] != end
        ):
            raise ValueError("Expected a monotone, endpoint-preserving time map")
        curves = list(_motion_curves(scene))
        if intervals or not np.array_equal(clock, frames):
            samples = np.linspace(start, end, (end - start) * substeps + 1)
            old_times = np.interp(samples, frames, clock)
            for curve in curves:
                values = np.array([curve.evaluate(float(t)) for t in old_times])
                for k in intervals:
                    lo = k * substeps
                    values[lo : lo + substeps + 1] = np.linspace(values[lo], values[lo + substeps], substeps + 1)
                keys = curve.keyframe_points
                keys.clear()
                keys.add(len(samples))
                keys.foreach_set("co", np.column_stack([samples, values]).astype("float32").ravel())
                for key in keys:
                    key.interpolation = "LINEAR"
                curve.update()
            fixed = sorted(start + k for k in intervals)
        scene.frame_set(start)
        dest = out_dir / "result.blend"
        if dest.resolve() == Path(bpy.data.filepath).resolve():
            raise ValueError("Cannot overwrite parent")
        bpy.ops.wm.save_as_mainfile(filepath=str(dest.resolve()), compress=True, copy=True)
    if propose:
        # The proposal has its own verification pass. Only static parent snapshots are valid here.
        tests = [dict(grasp=i, frame=f, **_hold_probe(state, units)) for i, (_, f, state) in snapshots.items()]
    else:
        tests = _run_probes(snapshots, grips, pending, scene, graph, units)
    return dict(
        samples=(end - start) * substeps + 1,
        substeps=substeps,
        start=start,
        fps=fps,
        payload_motion=paths,
        floor_sweep=plane.report() if plane else None,
        crossings=len(events),
        topology_changes=ccd.unknown if ccd else [],
        path_error=path_error,
        events=events,
        linked_surfaces=_link_evidence(history),
        link_checks=_link_checks(history),
        invalid_links=[name for name, rec in history.items() if not rec["valid"]],
        pad_intersections=[dict(pair=list(pair), ticks=ticks) for pair, ticks in internal.items()],
        windows=pending,
        contacts=gaps,
        probes=tests,
        edited_frames={k: len(v) for k, v in corrections.items()},
        linear_intervals=fixed,
    )


def _point_set_shift(a, b):
    """Symmetric displacement of the evaluated vertices, independent of indexing."""

    def directed(src, dst):
        tree = mathutils.kdtree.KDTree(len(dst))
        for index, point in enumerate(dst):
            tree.insert(point, index)
        tree.balance()
        return max(tree.find(point)[2] for point in src)

    return max(directed(a, b), directed(b, a))


def _condition_shell(obj, graph, units):
    """Weld coincident boundary vertices or flip an inverted single shell. Never cap an opening."""
    mesh = obj.data
    if mesh.shape_keys or mesh.animation_data or any(m.type not in {"BEVEL", "WEIGHTED_NORMAL"} for m in obj.modifiers):
        return dict(changed=False, reason="unsupported deformation")
    linear = np.array(obj.matrix_world)[:3, :3]
    if np.linalg.det(linear) <= 0:
        return dict(changed=False, reason="mirrored or singular transform")
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        before = len(bm.verts)
        if not bm.faces:
            return dict(changed=False, reason="empty")
        boundary = [v for v in bm.verts if v.is_boundary]
        if boundary:
            # Absolute cap of one micrometre, with a second, relative feature-size cap.
            tol = min(
                1e-6 / (units * np.linalg.norm(linear, ord=2)),
                max(obj.dimensions) * 1e-6 / np.linalg.norm(linear, ord=2),
            )
            bmesh.ops.remove_doubles(bm, verts=boundary, dist=tol)
        removed = before - len(bm.verts)
        if (
            len(bm.faces) != len(mesh.polygons)
            or any(not e.is_manifold or not e.is_contiguous for e in bm.edges)
            or any(not v.is_manifold for v in bm.verts)
        ):
            return dict(changed=False, reason="open or nonorientable")
        signed = bm.calc_volume(signed=True)
        if not removed and signed > 0:
            return dict(changed=False, reason="closed")
        todo = [next(iter(bm.verts))]
        seen = set(todo)
        while todo:
            v = todo.pop()
            for edge in v.link_edges:
                other = edge.other_vert(v)
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
        if len(seen) != len(bm.verts) or not signed:
            return dict(changed=False, reason="compound or degenerate")
        if signed < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
        original = _Surface(obj, graph)
        old_faces = len(original.faces)
        fresh = mesh.copy()
        bm.to_mesh(fresh)
        fresh.update()
        obj.data = fresh
        graph.update()
        revised = _Surface(obj, graph)
        error = _point_set_shift(original.xyz, revised.xyz) * units
        if error > 1e-6 or len(revised.faces) != old_faces:
            obj.data = mesh
            graph.update()
            bpy.data.meshes.remove(fresh)
            return dict(changed=False, reason="evaluated geometry changed", shift_mm=error * 1000)
        return dict(changed=True, welded=removed, reversed=signed < 0, shift_mm=error * 1000)
    finally:
        bm.free()


def _strict_overlap(a, b, eps):
    """Require a surface crossing and a vertex strictly inside, ignoring coplanar contact."""
    if not a.intersects(b):
        return None
    for source, target in [(a, b), (b, a)]:
        mask = np.all((source.xyz > target.lo + eps) & (source.xyz < target.hi - eps), axis=1)
        tree = target.tree()
        for v in source.xyz[mask]:
            point, normal, _, depth = tree.find_nearest(v)
            if (
                depth > eps
                and np.dot(v - point, normal) < 0
                and _is_point_inside_closed_solid(tree, mathutils.Vector(v))
            ):
                return v.tolist()
    return None


def _placed(part, offset):
    view = object.__new__(_Surface)
    view.xyz = part.xyz + offset
    view.lo, view.hi = part.lo + offset, part.hi + offset
    view.center, view.size, view.faces = part.center + offset, part.size, part.faces
    view._bvh = None
    return view


def _floor_witnesses(part, obstacles, up, scale):
    """Probe downward from the low contact patch. Track both support identity and signed gap."""
    z = part.xyz @ up
    low = part.xyz[z <= z.min() + 0.0002 / scale]
    witnesses = {}
    reach = min(0.005 / scale, part.size * 0.05)
    for name, other in obstacles.items():
        samples = low[np.all((low >= other.lo - abs(up) * reach) & (low <= other.hi + abs(up) * reach), axis=1)]
        if not len(samples):
            continue
        heights = []
        tree = other.tree()
        for p in samples[:: max(1, len(samples) // 64)]:
            loc, normal, _, d = tree.ray_cast(p + up * reach, -up, reach * 2)
            if loc is not None and np.dot(normal, up) > 0.75:
                heights.append((d - reach) * scale)
        if heights and min(heights) < 0.0005:
            witnesses[name] = min(heights)
    return witnesses


def _pack_pair(a, b, movable, other, up, scale):
    """Bounded separation with an actual near-support witness and a rigid translation per group."""
    witness = _strict_overlap(a, b, 1e-5 / scale)
    if witness is None:
        return None
    # Search centres and footprint axes, and preserve the observed bottom support.
    vec = b.center - a.center
    side = vec - np.dot(vec, up) * up
    trials = []
    patches = [_floor_witnesses(obj, other, up, scale) if can else {} for obj, can in zip([a, b], movable, strict=True)]
    radii = [a.size, b.size]
    zero = np.zeros(3)
    for small, support, sign in [(a, b, -1), (b, a, 1)]:
        idx = int(sign > 0)
        overlap = (support.xyz @ up).max() - (small.xyz @ up).min()
        if movable[idx] and 1e-5 < overlap * scale < 0.005 and overlap < 0.04 * small.size:
            shifts = [zero, zero]
            shifts[idx] = (overlap + 2e-5 / scale) * up
            if _floor_witnesses(_placed(small, shifts[idx]), {"base": support}, up, scale):
                trials.append((shifts, "normal"))
    if np.linalg.norm(side) > 1e-6 and any(patches):
        basis = _unit(side)
        across = np.cross(up, basis)
        axes = [basis * math.cos(theta) + across * math.sin(theta) for theta in np.linspace(-1.2, 1.2, 9)]
        for obj in (a, b):
            q = obj.xyz - obj.center
            planar = q - np.outer(q @ up, up)
            axes.extend(np.linalg.eigh(planar.T @ planar)[1].T[1:])
        for axis in axes:
            if axis @ side < 0:
                axis = -axis
            lo, hi = 0.0, 0.15 * sum(size for size, patch in zip(radii, patches, strict=True) if patch)
            if a.intersects(_placed(b, axis * hi)):
                continue
            for _ in range(16):
                mid = (lo + hi) / 2
                if a.intersects(_placed(b, axis * mid)):
                    lo = mid
                else:
                    hi = mid
            delta = axis * (hi + 2e-5 / scale)
            shares = [0.5, 0.35, 0.65, 0.0, 1.0] if all(patches) else [float(bool(patches[0]))]
            for share in shares:
                trials.append(([-delta * share, delta * (1 - share)], "tangent"))

    def cost(entry):
        return sum(np.dot(s, s) for s in entry[0])

    for shifts, mode in sorted(trials, key=cost):
        moved = [_placed(o, d) for o, d in zip((a, b), shifts, strict=True)]
        if moved[0].intersects(moved[1]):
            continue
        witnessed = []
        for i, (old, new, d) in enumerate(zip([a, b], moved, shifts, strict=True)):
            if not np.any(d):
                continue
            if not movable[i] or np.linalg.norm(d) > 0.15 * old.size:
                break
            now = _floor_witnesses(new, other, up, scale)
            if mode == "tangent" and (
                not patches[i] or any(n not in now or abs(now[n] - gap) > 0.0001 for n, gap in patches[i].items())
            ):
                break
            if any(
                new.intersects(obj) and (not old.intersects(obj) or _strict_overlap(new, obj, 1e-5 / scale))
                for obj in other.values()
            ):
                break
            if mode == "normal":
                key = "other member"
                previous = _floor_witnesses(old, {key: moved[1 - i]}, up, scale)
                current = _floor_witnesses(new, {key: moved[1 - i]}, up, scale)
                witnessed.append(dict(index=i, before=previous, after=current))
            else:
                witnessed.append(dict(index=i, before=patches[i], after=now))
        else:
            return dict(witness=witness, mode=mode, offsets=[s.tolist() for s in shifts], supports=witnessed)
    return None


def _fixed_layout(scene, groups, persistent):
    """Condition fixed, independent members of a shared rigid frame only."""
    scene.frame_set(scene.frame_start)
    scale = scene.unit_settings.scale_length
    graph = bpy.context.evaluated_depsgraph_get()
    idx = {n: i for i, names in enumerate(groups) for n in names}
    up = _unit(-np.asarray(scene.gravity))
    report = []
    changed = set()
    for left, right in persistent:
        if idx[left] == idx[right] or changed.intersection([left, right]):
            continue
        actors = [scene.objects[n] for n in (left, right)]

        def static(obj):
            return (
                not obj.animation_data
                and not obj.constraints
                and obj.parent_type == "OBJECT"
                and not obj.data.shape_keys
                and not obj.data.animation_data
                and all(m.type in {"BEVEL", "WEIGHTED_NORMAL"} for m in obj.modifiers)
            )

        movable = [len(groups[idx[obj.name]]) == 1 and not obj.children for obj in actors]
        if not any(movable) or not all(map(static, actors)) or actors[0].parent != actors[1].parent:
            continue
        if actors[0].parent:
            m = np.asarray(actors[0].parent.matrix_world)[:3, :3]
            if not np.allclose(m.T @ m, np.eye(3), atol=1e-5):
                continue
        a, b = [_Surface(obj, graph) for obj in actors]
        obstacles = {n: _Surface(scene.objects[n], graph) for n in idx if n not in (left, right)}
        proposal = _pack_pair(a, b, movable, obstacles, up, scale)
        if proposal is None:
            report.append(dict(pair=[left, right], changed=False))
            continue
        for actor, delta in zip(actors, proposal["offsets"], strict=True):
            if not any(delta):
                continue
            world = actor.matrix_world.copy()
            world.translation += mathutils.Vector(delta)
            actor.matrix_world = world
            changed.add(actor.name)
        graph.update()
        report.append(dict(pair=[left, right], changed=True, **proposal))
    return report


def _approach_phase(seconds):
    """Open in place before retracting. Run in reverse when descending."""

    def ramp(t):
        t = min(1.0, max(0.0, t))
        return t**3 * (10 + t * (-15 + 6 * t))

    return ramp((seconds - 0.080) / 0.11), ramp((seconds - 0.205) / 0.175), 1 - ramp((seconds - 0.38) / 0.20)


def _seating_normal(surface, direction, up, low):
    tri = surface.xyz[np.asarray(surface.faces)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    potential = ((n @ direction) > 0.985 * area) & ((tri @ up).min(1) <= low)
    if not potential.any():
        raise ValueError("No parallel contact face")
    return _unit(n[np.argmax(np.where(potential, area, 0.0))])


def _align_link_faces(body, pads, sides, pin, up, close, group, scale):
    """Plan limited, opposed adjustments. The gap is inside the combined 0.30 mm margins."""
    # Keep load-bearing contact near mid-height without obstructing initial supports.
    poses = {n: np.eye(4) for n in group}
    top = (body.xyz @ up).max()
    height = np.ptp(body.xyz @ up)
    dz = top - 0.62 * height - min((p.xyz @ up).min() for p in pads)
    if abs(dz) > 0.65 * height:
        raise ValueError("Pin shift outside stroke")
    normals = []
    for pad, sign, link in zip(pads, (-1, 1), sides, strict=True):
        normal = _seating_normal(body, sign * close, up, top)
        normals.append(normal)
        inner = _seating_normal(pad, -normal, up, top)
        axis = np.cross(inner, -normal)
        si = np.linalg.norm(axis)
        rot = np.eye(3) if si < 1e-7 else _turn(axis / si, np.arcsin(si))
        xyz = (pad.xyz - pin) @ rot.T + pin
        off = up * dz
        spacing = ((xyz + off) @ normal).min() - (body.xyz @ normal).max()
        delta = 0.25 / scale - spacing
        if abs(delta) > 0.08 * np.ptp(body.xyz @ close):
            raise ValueError("Axle displacement outside fit tolerance")
        for name in link:
            poses[name] = _rigid(rot, pin, off + normal * delta)
    if normals[0] @ normals[1] > -0.998:
        raise ValueError("Payload does not present opposing faces")
    for n in set(group) - set(sum(sides, [])):
        poses[n][:3, 3] = up * dz
    return poses


def _approach_path(scene, graph, group, grip, start, end, align):
    """Construct a pre-contact and release trajectory without changing the payload."""
    body, left, right = grip
    scene.frame_set(start)
    parts = {n: _Surface(scene.objects[n], graph) for n in group}
    pads = [parts[left], parts[right]]
    obj = scene.objects[body]
    surface = _Surface(obj, graph)
    if min(p.size for p in pads) < surface.size:
        raise ValueError("Short or separate inserts require their own linkage")
    up = _unit(-np.array(scene.gravity))
    _, axis, close, sides, key = _hinge_model(parts, (left, right), up)
    pin = parts[key].center
    fps = scene.render.fps / scene.render.fps_base
    scale = 1000 * scene.unit_settings.scale_length
    poses = {n: np.eye(4) for n in group}
    if align:
        poses = _align_link_faces(surface, pads, sides, pin, up, close, group, scale)
    width = np.ptp(surface.xyz @ close)
    length = (pin + poses[key][:3, 3] - surface.center) @ up
    if width < 1e-8 or length <= 0.5 * width:
        raise ValueError("Insufficient lever stroke")
    high = (surface.xyz @ up).max()
    depth = high - min((p.xyz @ up).min() for p in pads) - poses[key][:3, 3] @ up
    lift = max(0.35 * width, depth + 0.22 * width)
    inverse = np.linalg.inv(np.asarray(obj.matrix_world))
    base = {n: poses[n] @ np.array(scene.objects[n].matrix_world) for n in group}
    pin = pin + poses[key][:3, 3]
    tracks = {}
    margin = round(0.58 * fps)
    for f in range(max(scene.frame_start, start - margin), min(scene.frame_end, end + margin) + 1):
        step = max(0, start - f, f - end)
        opened, raised, blend = _approach_phase(step / fps)
        if blend <= 0:
            continue
        scene.frame_set(f)
        relative = np.asarray(obj.matrix_world) @ inverse
        rot = relative[:3, :3]
        if not np.allclose(rot.T @ rot, np.eye(3), atol=0.0003) or np.linalg.det(rot) < 0:
            raise ValueError("Nonrigid track")
        shift = up * (lift * raised)
        moves = {n: _rigid(np.eye(3), pin, shift) for n in group}
        for side, link in zip((-1, 1), sides, strict=True):
            angle = -side * np.arctan2(opened * 0.095 * width, length)
            for n in link:
                moves[n] = _rigid(_turn(axis, angle), pin, shift)
        row = {}
        for n in group:
            tool = scene.objects[n]
            if tool.constraints or tool.parent_type != "OBJECT" or (tool.parent and tool.parent.name in group):
                raise ValueError("Unsupported constrained or nested actuator")
            target = relative @ moves[n] @ base[n]
            m = tool.matrix_world.lerp(mathutils.Matrix(target), blend)
            if tool.parent:
                m = (tool.parent.matrix_world @ tool.matrix_parent_inverse).inverted() @ m
            row[n] = m
        tracks[f] = step, row
    info = dict(start=start, end=end, pin=key, lift_mm=float(lift * scale), reach_mm=float(length * scale))
    return tracks, info


def _stage_grip(scene, spec):
    graph = bpy.context.evaluated_depsgraph_get()
    records = {}
    schedule = {}
    for i, (grip, windows) in enumerate(zip(spec["grasps"], spec["windows"], strict=True)):
        row = {"changed": False, "spans": [], "rejected": []}
        if spec["align"]:
            row.update(clearance_mm=0.25, depth_fraction=0.62)
        records[str(i)] = row
        if not windows or i not in spec["held"]:
            row["rejected"].append("No verified static pinch")
            continue
        group = next(g for g in spec["groups"] if grip[1] in g)
        if grip[2] not in group:
            row["rejected"].append("Separate actuators")
            continue
        for w in np.split(windows, np.flatnonzero(np.diff(windows) > 1) + 1):
            if len(w) < 3:
                row["rejected"].append("Insufficient contact window")
                continue
            try:
                track, meta = _approach_path(scene, graph, group, grip, int(w[0]), int(w[-1]), spec["align"])
            except ValueError as exc:
                row["rejected"].append(str(exc))
                continue
            if any(step == 0 and schedule.get((group[0], f), (1,))[0] == 0 for f, (step, _) in track.items()):
                raise ValueError("Conflicting contact assignments")
            for f, pair in track.items():
                key = group[0], f
                if key not in schedule or pair[0] < schedule[key][0]:
                    schedule[key] = pair
            row["changed"] = True
            row["spans"].append(meta)
    changes = {}
    for (_, f), (_, values) in schedule.items():
        for n, m in values.items():
            changes.setdefault(n, {})[f] = m
    _bake_basis_tracks(scene, changes)
    return records


def _smooth_floor(minimum):
    """Smooth nonnegative height envelope, fixed endpoint positions and first differences."""
    lower = np.array(minimum, dtype=float)
    if len(lower) < 6 or (lower[[0, 1, -2, -1]] > 0).any():
        return None
    n = len(lower)
    q = np.eye(n)
    for order, weight in enumerate([2.0, 14.0, 12.0], 1):
        d = np.diff(np.eye(n), n=order, axis=0)
        q += weight * d.T @ d
    # Minimize x'Qx with x>=lower using projected Gauss-Seidel on its dual.
    h = np.linalg.inv(q[2:-2, 2:-2])
    rhs = lower[2:-2]
    z = np.zeros_like(rhs)
    x = z.copy()
    for _ in range(240):
        change = 0.0
        for j in range(len(z)):
            delta = max(-z[j], (rhs[j] - x[j]) / h[j, j])
            x += delta * h[:, j]
            z[j] += delta
            change = max(change, abs(delta))
        if change < 1.0e-9:
            break
    return np.pad(np.maximum(x, rhs), 2)


def _opening_reach(points, faces, other, normal, side, up, margin):
    """Project whole triangles clipped to the neighbour's lateral and vertical extent."""
    basis = np.stack((normal, side, up), axis=1)
    bounds = other @ basis
    lo, hi = bounds.min(0) - margin, bounds.max(0) + margin
    tri = (points @ basis)[np.asarray(faces)]
    keep = np.all((tri.max(1)[:, 1:] >= lo[1:]) & (tri.min(1)[:, 1:] <= hi[1:]), axis=1)
    outer = -np.inf
    for polygon in tri[keep]:
        ring = list(polygon)
        for dim, sign, limit in ((1, 1, lo[1]), (1, -1, hi[1]), (2, 1, lo[2]), (2, -1, hi[2])):
            if not ring:
                break
            clipped = []
            a = ring[-1]
            for b in ring:
                before = sign * (a[dim] - limit) >= 0
                after = sign * (b[dim] - limit) >= 0
                if before != after:
                    clipped.append(a + (b - a) * ((limit - a[dim]) / (b[dim] - a[dim])))
                if after:
                    clipped.append(b)
                a = b
            ring = clipped
        if ring:
            outer = max(outer, max(p[0] for p in ring))
    return outer


def _opening_displacement(names, rows, bounds, eps):
    """Closest feasible static placement subject to linear gaps and per-body budgets."""
    pos = {n: np.zeros(3) for n in names}
    if not rows:
        return pos
    # Dykstra projections prevent accumulated movement when early gaps are superseded.
    residual = np.zeros(len(rows))
    balls = {n: np.zeros(3) for n in names}
    for _ in range(256):
        old = {n: v.copy() for n, v in pos.items()}
        for i, (a, b, axis, minimum) in enumerate(rows):
            extra = max(0.0, residual[i] + (minimum - (pos[b] - pos[a]) @ axis) * 0.5)
            delta = (extra - residual[i]) * axis
            pos[a] -= delta
            pos[b] += delta
            residual[i] = extra
        for n in names:
            v = pos[n] + balls[n]
            pos[n] = v * min(1.0, bounds[n] / max(1e-15, np.linalg.norm(v)))
            balls[n] = v - pos[n]
        if max(np.linalg.norm(pos[n] - old[n]) for n in names) < eps:
            break
    return pos


def _pose_reserve(xyz, displacement, angle):
    """Conservative change in any surface point for rotations about its vertex centroid."""
    radius = np.linalg.norm(xyz - xyz.mean(axis=0), axis=1).max()
    return float(displacement + 2 * radius * np.sin(np.deg2rad(angle) / 2))


def _crossing_span(cargo, other, basis, reserve):
    """Projected bounds in a plane normal to gravity. Does not infer a collision."""
    a = cargo.xyz @ basis
    b = other.xyz @ basis
    sep = np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0))
    return bool(sep.max() < reserve)


def _free_space_tracks(scene, spec):
    """Alternate contact layout and transfer path candidates, retaining all visible meshes."""
    graph = bpy.context.evaluated_depsgraph_get()
    units = scene.unit_settings.scale_length
    scale = 1000 * units
    up = _unit(-np.array(scene.gravity))
    first, last = scene.frame_start, scene.frame_end
    fps = scene.render.fps / scene.render.fps_base
    population = sum(spec["groups"], [])
    groups = {n: group for group in spec["groups"] for n in group}
    spans = []
    for i, (names, times) in enumerate(zip(spec["grasps"], spec["windows"], strict=True)):
        body, a, b = names
        if i not in spec["held"] or not times or len(groups[body]) != 1 or b not in groups[a]:
            continue
        if scene.objects[body].parent or scene.objects[body].constraints:
            continue
        if any(scene.objects[n].parent == scene.objects[body] for n in groups[a]):
            continue
        for part in np.split(times, np.flatnonzero(np.diff(times) != 1) + 1):
            if len(part) < 6:
                continue
            lo, hi = int(part[0]), int(part[-1])
            scene.frame_set(lo)
            if min(_Surface(scene.objects[n], graph).size for n in (a, b)) < _Surface(scene.objects[body], graph).size:
                continue
            spans.append((body, a, b, lo, hi))
    if not spans:
        return {}
    payloads = list(dict.fromkeys(row[0] for row in spans))
    shift = {name: np.zeros(3) for name in payloads}
    events = []
    first_pose = {}
    bound = {}
    constraints = []
    # Only destinations that are themselves grasped may move. A fixed fixture remains fixed.
    if spec["clearance"]:
        for body, a, b, lo, hi in spans:
            for at, sign in ((lo, -1), (hi, 1)):
                scene.frame_set(at)
                pads = [_Surface(scene.objects[n], graph) for n in (a, b)]
                direction = pads[1].center - pads[0].center
                close = _unit(direction - (direction @ up) * up)
                target = _Surface(scene.objects[body], graph)
                side = _unit(np.cross(up, close))
                width = np.ptp(target.xyz @ close)
                bound[body] = min(bound.get(body, float("inf")), 0.12 * width)
                for j in range(round(0.35 * fps) + 1):
                    f = at + sign * j
                    if not first <= f <= last:
                        continue
                    scene.frame_set(f)
                    target = _Surface(scene.objects[body], graph)
                    tools = [_Surface(scene.objects[n], graph) for n in groups[a]]
                    for key in payloads:
                        if key == body:
                            continue
                        obstacle = _Surface(scene.objects[key], graph)
                        delta = obstacle.center - target.center
                        if abs(delta @ up) > 0.55 * np.ptp(target.xyz @ up):
                            continue
                        normal = close * np.sign(delta @ close)
                        edge = (obstacle.xyz @ normal).min()
                        aisle = edge - (target.xyz @ normal).max()
                        if not -0.001 / units < aisle < 0.4 * width:
                            continue
                        for tool in tools:
                            if not tool.intersects(obstacle):
                                continue
                            reach = _opening_reach(
                                tool.xyz, tool.faces, obstacle.xyz, normal, side, up, 0.00075 / units
                            )
                            required = reach - edge + 0.00075 / units
                            if required > 0:
                                constraints.append((body, key, normal, required))
        shift = _opening_displacement(payloads, constraints, bound, 1e-9 / units)
        if any((shift[right] - shift[left]) @ axis < need - 1.0e-6 / units for left, right, axis, need in constraints):
            return {"space": dict(changed=False, reason="Incompatible resting positions")}
        for body, a, b, lo, hi in spans:
            for f in (max(first, lo - 1), min(last, hi + 1)):
                scene.frame_set(f)
                target = _Surface(scene.objects[body], graph)
                fixed = {
                    n: _Surface(scene.objects[n], graph) for n in population if n not in payloads and n not in groups[a]
                }
                before = _floor_witnesses(target, fixed, up, units)
                after = _floor_witnesses(_placed(target, shift[body]), fixed, up, units)
                if before.keys() != after.keys() or any(abs(before[n] - after[n]) > 0.0001 for n in before):
                    return {"space": dict(changed=False, reason="Lost support")}
                if not before:
                    if not np.allclose(up, [0, 0, 1], atol=1e-5):
                        return {"space": dict(changed=False, reason="Unknown support")}
                    try:
                        contact = _initial_support(scene, graph, target, [], fixed, units, spec.get("floor"))
                        proposed = _initial_support(
                            scene, graph, _placed(target, shift[body]), [], fixed, units, spec.get("floor")
                        )
                    except ValueError:
                        return {"space": dict(changed=False, reason="Unknown support")}
                    if contact[0] != proposed[0] or abs(contact[1] - proposed[1]) * scale > 0.1:
                        return {"space": dict(changed=False, reason="Support changed")}
    offsets = {n: {f: q for f in range(first, last + 1)} for n, q in shift.items() if np.linalg.norm(q) > 1e-9}
    placed = bool(offsets)
    schedule = {}
    for body, a, b, lo, hi in spans:
        bend = np.zeros(hi - lo + 1)
        if spec["detour"]:
            scene.frame_set(lo)
            target = _Surface(scene.objects[body], graph)
            extent = np.ptp(target.xyz @ up)
            need = np.zeros_like(bend)
            confirmed = set()
            localized = {}
            reserve = _pose_reserve(target.xyz, spec["offset_mm"] / scale, spec["tilt_deg"])
            pad = max(0.0015 / units, reserve)
            lateral = _unit(np.cross(up, np.eye(3)[np.argmin(np.abs(up))]))
            basis = np.stack([lateral, np.cross(up, lateral)], axis=1)
            nearby = {}
            # Guard both integer endpoints of every quarter-frame swept-slab conflict.
            for tick in range(4 * (hi - lo) + 1):
                j = tick // 4
                scene.frame_set(lo + j, subframe=(tick % 4) / 4)
                raw = _Surface(scene.objects[body], graph)
                cargo = _placed(raw, shift[body])
                for n in population:
                    if n == body or n in groups[a]:
                        continue
                    other = _Surface(scene.objects[n], graph)
                    if n in shift:
                        other = _placed(other, shift[n])
                    if (cargo.center - other.center) @ up < 0:
                        continue
                    dz = (other.xyz @ up).max() - (cargo.xyz @ up).min()
                    if reserve and -pad < dz < 0.92 * extent and _crossing_span(cargo, other, basis, pad):
                        nearby.setdefault(n, []).append((j, int(tick % 4 > 0), dz + pad))
                    if not 0.00025 / units < dz < 0.92 * extent or not cargo.intersects(other):
                        continue
                    localized.setdefault(n, []).append((j, int(tick % 4 > 0), dz + 0.0015 / units))
                    if n not in confirmed and _strict_overlap(cargo, other, 0.00005 / units) is not None:
                        confirmed.add(n)
            for n, times in nearby.items():
                # Never treat intended support at departure or landing as an obstacle.
                if times[0][0] < 2 or times[-1][0] + times[-1][1] >= len(need) - 2:
                    continue
                localized[n] = times
                confirmed.add(n)
            for n in confirmed:
                for j, extra, height in localized[n]:
                    need[j : j + extra + 1] = np.maximum(need[j : j + extra + 1], height)
            if need.max() > 0:
                candidate = _smooth_floor(need)
                if candidate is not None and candidate.max() <= extent:
                    bend = candidate
                    events.append(
                        dict(
                            body=body,
                            start=lo,
                            end=hi,
                            mm=float(bend.max() * scale),
                            obstacles=sorted(confirmed),
                            reserve_mm=float(reserve * scale),
                        )
                    )
        for i, h in enumerate(bend):
            if h > 0:
                offsets.setdefault(body, {})[lo + i] = shift[body] + up * h
        margin = round(0.58 * fps)
        for f in range(max(first, lo - margin), min(last, hi + margin) + 1):
            d = max(lo - f, f - hi, 0)
            weight = _approach_phase(d / fps)[2]
            val = shift[body] * weight
            if not d:
                val = val + up * bend[f - lo]
            key = (groups[a][0], f)
            if key not in schedule or d < schedule[key][0]:
                schedule[key] = d, groups[a], val
    for (_, f), (_, names, q) in schedule.items():
        if np.linalg.norm(q) > 1e-9:
            for n in names:
                offsets.setdefault(n, {})[f] = q
    if not offsets:
        return {}
    # Separate additive track. The original translation, orientation and dimensions are kept intact.
    for n, tr in offsets.items():
        obj = scene.objects[n]
        if obj.children or obj.constraints or obj.parent_type != "OBJECT":
            raise ValueError("Cannot isolate object translation")
    resting = {n: np.array(scene.objects[n].delta_location) for n in offsets}
    for f in range(first, last + 1):
        scene.frame_set(f)
        for n, tr in offsets.items():
            obj = scene.objects[n]
            if np.linalg.norm(np.asarray(obj.delta_location) - resting[n]) > 1e-8:
                raise ValueError("Additive translation already occupied")
            q = tr.get(f, np.zeros(3))
            if obj.parent:
                q = np.linalg.solve(np.array(obj.parent.matrix_world @ obj.matrix_parent_inverse)[:3, :3], q)
            first_pose.setdefault(n, {})[f] = q + resting[n]
    for n, tr in first_pose.items():
        obj = scene.objects[n]
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data.action = obj.animation_data.action.copy()
        for f, q in tr.items():
            obj.delta_location = q
            obj.keyframe_insert(data_path="delta_location", frame=f)
    scene.frame_set(first)
    return {
        "space": dict(
            changed=True,
            placements={n: (v * scale).tolist() for n, v in shift.items()} if placed else {},
            detours=events,
        )
    }


def _blend_s(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10 + t * (-15 + 6 * t))


def _return_center(points, up, floor, tool_size, plateau=0.0):
    """Join two open configurations with eased ascent, translation and descent."""
    count = len(points)
    if count < 5:
        return None
    start, end = points[0], points[-1]
    u = np.linspace(0, 1, count)
    delta = end - start
    horiz = delta - up * (delta @ up)
    z0, z1 = start @ up, end @ up
    # Retain a high observed excursion but reject isolated spikes as waypoints.
    arc = max(float(np.quantile(points @ up, 0.80)), floor, z0, z1)
    if arc - min(z0, z1) > tool_size * 2:
        return None
    duration = 0.5 * (1.0 - plateau)
    height = np.where(u < 0.5, z0 + (arc - z0) * _blend_s(u / duration), z1 + (arc - z1) * _blend_s((1 - u) / duration))
    # Finish more of the vertical motion before sweeping laterally past the support.
    u0 = 0.23
    p = start[None, :] + _blend_s((u - u0) / (1 - 2 * u0))[:, None] * horiz[None, :]
    p += (height - z0)[:, None] * up[None, :]
    p[0], p[-1] = start, end
    return p


def _idle_windows(spec):
    groups = {n: i for i, names in enumerate(spec["groups"]) for n in names}
    series = {}
    for (body, a, b), frames in zip(spec["grasps"], spec["windows"], strict=True):
        if not frames or groups[a] != groups[b]:
            continue
        for span in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1):
            series.setdefault(groups[a], []).append((int(span[0]), int(span[-1]), (body, a, b)))
    for gid, windows in series.items():
        windows.sort()
        if any(x[1] >= y[0] for x, y in zip(windows, windows[1:])):
            continue
        yield spec["groups"][gid], windows


def _return_tracks(scene, spec):
    """Repair the gripper outside contact only. Do not touch payload keys."""
    graph = bpy.context.evaluated_depsgraph_get()
    up = _unit(-np.array(scene.gravity))
    scale = scene.unit_settings.scale_length * 1000
    fps = scene.render.fps / scene.render.fps_base
    records = {}
    edits = {}
    straighten = {}
    for group, windows in _idle_windows(spec):
        if len(group) < 3 or any(
            scene.objects[n].constraints
            or scene.objects[n].parent_type != "OBJECT"
            or scene.objects[n].children
            or (scene.objects[n].parent and scene.objects[n].parent.name in group)
            for n in group
        ):
            continue
        warm = max(2, round(0.19 * fps))
        objects = [scene.objects[n] for n in group]
        population = [n for g in spec["groups"] for n in g if n not in group]
        history = []
        if spec["connect"]:
            for (_, e, src), (s, _, dst) in zip(windows, windows[1:]):
                if set(src[1:]) != set(dst[1:]):
                    continue
                lo, hi = e + warm, s - warm
                if hi - lo < 5:
                    continue
                # Skip intervals without an abrupt switch or any gripper crossing.
                events = [r for r in spec["signals"] if lo < r[0] < hi and (r[1] in group or r[2] in group)]
                path = []
                base = []
                obstacle = []
                width = []
                for f in range(lo, hi + 1):
                    scene.frame_set(f)
                    tools = {o.name: _Surface(o, graph) for o in objects}
                    center = (tools[src[1]].center + tools[src[2]].center) / 2
                    path.append(center)
                    base.append(center @ up - min((m.xyz @ up).min() for m in tools.values()))
                    width.append(max(m.size for m in tools.values()))
                    obstacle.append(max((_Surface(scene.objects[n], graph).xyz @ up).max() for n in population))
                x = np.asarray(path)
                speeds = np.linalg.norm(np.diff(x, axis=0), axis=1)
                size = max(width)
                if size <= 0 or (not events and speeds.max() < max(0.16 * size, 2.0 * np.median(speeds))):
                    continue
                floor = max(obstacle) + max(base) + max(0.02 * size, 0.003 / scene.unit_settings.scale_length)
                fit = _return_center(x, up, floor, size, spec["plateau"])
                if fit is None:
                    continue
                peak = float(np.linalg.norm(np.diff(fit, axis=0), axis=1).max())
                if peak >= speeds.max():
                    continue
                for i, shift in enumerate(fit - x):
                    if i in (0, len(x) - 1):
                        continue
                    f = lo + i
                    scene.frame_set(f)
                    for tool in objects:
                        value = shift
                        if tool.parent:
                            value = np.linalg.solve(
                                np.array(tool.parent.matrix_world @ tool.matrix_parent_inverse)[:3, :3], shift
                            )
                        edits.setdefault(tool.name, {})[f] = np.asarray(tool.location).copy() + value
                history.append(
                    dict(
                        first=lo,
                        last=hi,
                        step_before_mm=float(speeds.max() * scale),
                        step_after_mm=peak * scale,
                        plateau=spec["plateau"],
                    )
                )
        # Only straight-line the actuator's own transient contact intervals.
        if spec["straighten"]:
            for low, high, names in windows:
                body, *pads = names
                for a in [low, high]:
                    span = range(a - warm, a) if a == low else range(a, a + warm)
                    for f in span:
                        if f < scene.frame_start or f >= scene.frame_end or any(i <= f < j for i, j, _ in windows):
                            continue

                        def hits(t):
                            k = int(np.floor(t))
                            scene.frame_set(k, subframe=float(t - k))
                            target = _Surface(scene.objects[body], graph)
                            return any(target.intersects(_Surface(scene.objects[n], graph)) for n in pads)

                        if hits(f) or hits(f + 1):
                            continue
                        if any(hits(f + u / 16) for u in range(1, 16)):
                            for n in group:
                                straighten.setdefault(n, set()).add(f)
        if history:
            records[group[0]] = dict(changed=True, transfers=history)
    for name in set(edits) | set(straighten):
        obj = scene.objects[name]
        if obj.animation_data and obj.animation_data.action:
            obj.animation_data.action = obj.animation_data.action.copy()
        for f, value in edits.get(name, {}).items():
            obj.location = value
            obj.keyframe_insert(data_path="location", frame=f)
        spans = straighten.get(name)
        if spans and obj.animation_data and obj.animation_data.action:
            applied = set()
            action = obj.animation_data.action
            for curve in _motion_curves(scene):
                if curve.id_data != action:
                    continue
                if curve.data_path not in ("location", "rotation_euler", "rotation_quaternion", "delta_location"):
                    continue
                times = {point.co.x for point in curve.keyframe_points}
                for point in curve.keyframe_points:
                    if point.co.x in spans and point.co.x + 1 in times and point.interpolation != "LINEAR":
                        point.interpolation = "LINEAR"
                        applied.add(int(point.co.x))
                curve.update()
            if applied:
                records.setdefault(name, dict(changed=True))["limited_intervals"] = sorted(applied)
    scene.frame_set(scene.frame_start)
    return records


def _outline(points):
    """Convex silhouette on the plane normal to a joint."""
    points = np.unique(np.asarray(points, dtype=float), axis=0)

    def chain(seq):
        out = []
        for q in seq:
            while len(out) >= 2:
                a, b = out[-1] - out[-2], q - out[-1]
                if a[0] * b[1] - a[1] * b[0] > 1e-12:
                    break
                out.pop()
            out.append(q)
        return out[:-1]

    hull = np.array(chain(points) + chain(points[::-1]))
    if len(hull) < 3:
        raise ValueError("Degenerate joint profile")
    return hull


def _rot2(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _separating_cuts(a, b, gap):
    """A projected pair is separated if a displacement satisfies any one halfspace."""
    edges = np.vstack([np.roll(x, 1, axis=0) - x for x in (a, b)])
    norms = edges[:, [1, 0]] * [1, -1]
    norms = norms / np.linalg.norm(norms, axis=1)[:, None]
    n = np.vstack((norms, -norms))
    rhs = np.max(a @ n.T, axis=0) - np.min(b @ n.T, axis=0) + gap
    return n, rhs


def _joint_solution(pairs, low, high, radius, near, gap):
    """Smallest bounded angular stop or common pivot offset in the parent frame."""
    angles = np.linspace(low, high, max(3, 1 + int(np.ceil(np.degrees(high - low) * 4))))

    def at_angle(t):
        rot = _rot2(t)
        return [_separating_cuts(a, b @ rot.T, gap) for a, b in pairs]

    if not near:

        def clear(t):
            return all(v.min() <= 0 for _, v in at_angle(t))

        valid = np.array([clear(t) for t in angles])
        ix = np.flatnonzero(valid)
        if not len(ix) or valid.all() or not valid[ix[0] : ix[-1] + 1].all():
            return
        if not (valid[0] or valid[-1]):
            return
        left, right = low, high
        bad, good = (high, angles[ix[-1]]) if valid[0] else (low, angles[ix[0]])
        for _ in range(16):
            t = (bad + good) / 2
            if clear(t):
                good = t
            else:
                bad = t
        if valid[0]:
            right = good
        else:
            left = good
        if high - low - (right - left) > min(np.deg2rad(5), 0.1 * (high - low)):
            return
        return (left, right), np.zeros(2)
    # Each colliding position yields a lower bound along every search direction.
    # Verify the resulting candidates also keep the initially clear poses clear.
    t = np.arange(144) * (2 * np.pi / 144)
    directions = np.stack((np.cos(t), np.sin(t)), axis=1)
    distance = np.zeros(len(t))
    checks = []
    for angle in angles:
        for n, v in at_angle(angle):
            checks.append((n, v))
            if v.min() <= 0:
                continue
            dot = n @ directions.T
            req = np.where(dot > 1e-8, v[:, None] / np.maximum(dot, 1e-8), np.inf)
            distance = np.maximum(distance, req.min(axis=0))
    for index in np.argsort(distance):
        if distance[index] > radius * 0.02 or distance[index] <= 0:
            break
        shift = directions[index] * distance[index]
        if all((n @ shift - v).max() >= -1e-8 for n, v in checks):
            return (low, high), shift


def _solid_signature(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if (
            not bm.faces
            or any(not e.is_manifold or not e.is_contiguous for e in bm.edges)
            or any(not v.is_manifold for v in bm.verts)
        ):
            raise ValueError("Invalid wall topology")
        todo = [next(iter(bm.verts))]
        seen = set(todo)
        while todo:
            v = todo.pop()
            for e in v.link_edges:
                w = e.other_vert(v)
                if w not in seen:
                    seen.add(w)
                    todo.append(w)
        volume = bm.calc_volume(signed=True)
        if len(seen) != len(bm.verts) or not np.isfinite(volume) or volume <= 0:
            raise ValueError("Open, split or inverted wall")
        return len(bm.verts) - len(bm.edges) + len(bm.faces), volume
    finally:
        bm.free()


def _cut_bore(scene, graph, wall, axis, center, radius, length):
    """Evaluate a subtraction on the visible surface, retaining its material slots."""
    if wall.modifiers or wall.data.shape_keys or wall.type != "MESH":
        raise ValueError("Cannot isolate an unmodified wall")
    data = bpy.data.meshes.new("Bearing clearance")
    cutter = bpy.data.objects.new("Bearing clearance", data)
    bm = bmesh.new()
    mod = None
    try:
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=96, radius1=radius, radius2=radius, depth=length
        )
        bm.to_mesh(data)
        if wall.data.materials and wall.data.materials[0] is not None:
            data.materials.append(wall.data.materials[0])
        scene.collection.objects.link(cutter)
        cutter.location = center
        cutter.rotation_mode = "QUATERNION"
        cutter.rotation_quaternion = mathutils.Vector(axis).to_track_quat("Z", "Y")
        mod = wall.modifiers.new(name="Coaxial seat", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.material_mode = "INDEX"
        mod.object = cutter
        graph.update()
        return bpy.data.meshes.new_from_object(
            wall.evaluated_get(graph), depsgraph=graph, preserve_all_data_layers=True
        )
    finally:
        bm.free()
        if mod is not None:
            wall.modifiers.remove(mod)
        bpy.data.objects.remove(cutter, do_unlink=True)
        bpy.data.meshes.remove(data)
        graph.update()


def _bearing_fit(scene, graph, pivot, contacts, axis, origin, unit_axis, pins, scale):
    # An independently mounted feature must exist on both sides of a real joint.
    sides = {scene.objects[n].parent == pivot for n in pins}
    if len(sides) != 2:
        raise ValueError("No paired axial surfaces")
    work = []
    for a, b in contacts:
        if (a in pins) == (b in pins):
            continue
        pin, wall = (a, b) if a in pins else (b, a)
        radius, lo, hi = pins[pin]
        body = scene.objects[wall]
        if radius <= 0 or hi - lo < 0.5 * radius or radius * 2 > _Surface(body, graph).size * scale * 0.2:
            raise ValueError("Bearing outside local feature budget")
        clearance = min(0.15, radius * 0.015)
        length = (hi - lo + 2 * clearance) / scale
        center = origin + unit_axis * (hi + lo) / (2 * scale)
        work.append((pin, wall, center, (radius + clearance) / scale, length, clearance))
    if not work:
        raise ValueError("No opposing cylinder and wall")
    old = {}
    pending = []
    changes = []
    success = False
    try:
        for pin, wall, center, radius, length, clearance in work:
            obj = scene.objects[wall]
            old.setdefault(wall, obj.data)
            signature, v0 = _solid_signature(old[wall])
            result = _cut_bore(scene, graph, obj, unit_axis, center, radius, length)
            pending.append(result)
            after, v1 = _solid_signature(result)
            if signature != after or not 0 < 1 - v1 / v0 <= 0.02 or list(result.materials) != list(old[wall].materials):
                raise ValueError("Seat exceeds topology, volume or appearance budget")
            obj.data = result
            graph.update()
            if _Surface(obj, graph).intersects(_Surface(scene.objects[pin], graph)):
                raise ValueError("Bearing clearance failed")
            changes.append(
                dict(
                    pin=pin,
                    wall=wall,
                    clearance_mm=clearance,
                    removed_fraction=float(1 - v1 / v0),
                    euler=after,
                    extent_mm=length * scale,
                    radius_mm=radius * scale,
                )
            )
        success = True
        return dict(changed=True, axis=axis, pairs=contacts, bores=changes)
    finally:
        if not success:
            for n, mesh in old.items():
                scene.objects[n].data = mesh
        for mesh in pending:
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        graph.update()


def _coaxial_pin(xy, z):
    """Identify two full rings centered on the observed joint, not a partial arc."""
    r = np.linalg.norm(xy, axis=1)
    if len(r) < 24 or r.min() <= 0 or np.ptp(r) >= 0.02 * r.mean() or np.ptp(z) <= 0:
        return
    lo, hi = float(z.min()), float(z.max())
    if np.minimum(z - lo, hi - z).max() > 0.001 * (hi - lo):
        return
    for subset in (xy[z < 0.5 * (lo + hi)], xy[z >= 0.5 * (lo + hi)]):
        t = np.sort(np.arctan2(subset[:, 1], subset[:, 0]))
        if len(t) < 12 or np.diff(np.r_[t, t[0] + 2 * np.pi]).max() > np.pi / 5:
            return
    return float(r.max()), lo, hi


def _joint_profile(scene, graph, pivot, contacts, spec):
    """Only allow rigid, one-DOF local joints. Measurements in the carrier's frame, in mm."""
    if pivot.constraints or pivot.rotation_mode != "XYZ" or pivot.type != "EMPTY" or pivot.parent_type != "OBJECT":
        raise ValueError("Unsupported joint")
    if not np.allclose(np.array(pivot.matrix_parent_inverse), np.eye(4), atol=1e-6):
        raise ValueError("Nontrivial parent inverse")
    names = sorted({n for pair in contacts for n in pair})
    peers = [scene.objects[n] for n in names]
    if any(o.constraints or o.animation_data or o.data.shape_keys for o in peers):
        raise ValueError("Independently animated surface")
    scale = scene.unit_settings.scale_length * 1000
    pose = []
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        pose.append(np.r_[pivot.rotation_euler[:], pivot.location[:], pivot.scale[:]])
    pose = np.array(pose)
    scene.frame_set(scene.frame_start)
    angular = np.ptp(pose[:, :3], axis=0)
    axis = int(np.argmax(angular))
    plane = [(axis + 1) % 3, (axis + 2) % 3]
    if (
        angular[axis] < np.deg2rad(8)
        or np.abs(pose[:, plane]).max() > 1e-5
        or np.max(np.abs(pose[:, axis])) >= np.pi
        or np.ptp(pose[:, 3:6], axis=0).max() * scale > 0.01
        or not np.allclose(pose[:, 6:], 1, atol=1e-6)
    ):
        raise ValueError("Not a rigid single-axis joint")
    carrier = np.array(pivot.parent.matrix_world) if pivot.parent else np.eye(4)
    if not np.allclose(carrier[:3, :3].T @ carrier[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("Scaled carrier")
    origin = np.array(pivot.matrix_world.translation)
    basis = carrier[:3, plane]
    coords = {}
    pins = {}
    for obj in peers:
        part = _Surface(obj, graph)
        bm = bmesh.new()
        try:
            bm.from_mesh(part.mesh)
            if (
                not bm.faces
                or any(not e.is_manifold or not e.is_contiguous for e in bm.edges)
                or bm.calc_volume(signed=True) <= 0
            ):
                raise ValueError("Unclosed joint part")
        finally:
            bm.free()
        xy = (part.xyz - origin) @ basis * scale
        if obj.parent == pivot:
            xy = xy @ _rot2(pose[0, axis])
        pin = _coaxial_pin(xy, (part.xyz - origin) @ carrier[:3, axis] * scale)
        if pin is not None:
            pins[obj.name] = pin
        coords[obj.name] = _outline(xy)
    if pins:
        if not spec["bore"]:
            raise ValueError("Coaxial bearing needs a seat")
        return _bearing_fit(scene, graph, pivot, contacts, axis, origin, carrier[:3, axis], pins, scale)
    radius = max(np.linalg.norm(coords[b], axis=1).max() for a, b in contacts)
    pairs = [(coords[a], coords[b]) for a, b in contacts]
    near = all(np.linalg.norm(a, axis=1).min() < 0.1 * radius for a, b in pairs)
    if not (spec["seat"] if near else spec["stop"]):
        raise ValueError("Inapplicable operation")
    low, high = pose[:, axis].min(), pose[:, axis].max()
    solution = _joint_solution(pairs, low, high, radius, near, min(0.1, 0.001 * radius))
    if solution is None:
        raise ValueError("No bounded nonintersecting arc")
    (left, right), distance = solution
    shift = np.zeros(3)
    if near:
        shift[plane] = distance
        pivot.delta_location = tuple(np.array(pivot.delta_location) + shift / scale)
    else:
        limit = pivot.constraints.new("LIMIT_ROTATION")
        limit.owner_space = "LOCAL"
        tag = "xyz"[axis]
        setattr(limit, "use_limit_" + tag, True)
        setattr(limit, "min_" + tag, float(left) if left > low else -np.pi)
        setattr(limit, "max_" + tag, float(right) if right < high else np.pi)
    return dict(
        changed=True,
        axis=axis,
        radius_mm=float(radius),
        pairs=contacts,
        first_deg=np.degrees([low, high]).tolist(),
        final_deg=np.degrees([left, right]).tolist(),
        shift_mm=shift.tolist(),
    )


def _joint_repair(scene, spec):
    graph = bpy.context.evaluated_depsgraph_get()
    proposed = {}
    for a, b in spec["articulated"]:
        for fixed, moving in [(a, b), (b, a)]:
            pivot = scene.objects[moving].parent
            if pivot and pivot.type == "EMPTY" and pivot.parent == scene.objects[fixed].parent:
                proposed.setdefault(pivot.name, []).append((fixed, moving))
    records = {}
    for name, pairs in proposed.items():
        try:
            records[name] = _joint_profile(scene, graph, scene.objects[name], pairs, spec)
        except ValueError as exc:
            records[name] = dict(changed=False, reason=str(exc))
    scene.frame_set(scene.frame_start)
    return records


def _feedback_offsets(scene, spec, span):
    """Shift the whole tool tangentially and, optionally, seat the links symmetrically."""
    body, left, right = spec["grasps"][span["grasp"]]
    group = next(g for g in spec["groups"] if left in g)
    if right not in group or body in group:
        raise ValueError("Need one actuator and an independent load")
    graph = bpy.context.evaluated_depsgraph_get()
    fps = scene.render.fps / scene.render.fps_base
    scale = scene.unit_settings.scale_length * 1000
    if abs(fps - span["fps"]) > 1e-5:
        raise ValueError("Unexpected feedback clock")
    lo, hi = span["start"], span["end"]
    scene.frame_set(lo)
    for name in group:
        member = scene.objects[name]
        if (
            member.constraints
            or member.parent_type != "OBJECT"
            or (member.parent and member.parent.name in group)
            or (member.animation_data and member.animation_data.drivers)
        ):
            raise ValueError("Unsupported actuator hierarchy")
        # A previous clearance edit may already occupy the delta channels.
        # _key_pad_offsets adds to their values; refuse sparsely animated channels.
        if member.animation_data and member.animation_data.action:
            expected = set(range(scene.frame_start, scene.frame_end + 1))
            for curve in _motion_curves(scene):
                if curve.id_data == member.animation_data.action and curve.data_path == "delta_location":
                    if {p.co.x for p in curve.keyframe_points} != expected:
                        raise ValueError("Sparse actuator offset")
    parts = {n: _Surface(scene.objects[n], graph) for n in group}
    surface = _Surface(scene.objects[body], graph)
    up = _unit(-np.array(scene.gravity))
    _, _, close, sides, _ = _hinge_model(parts, (left, right), up)
    top = (surface.xyz @ up).max()
    normal = _seating_normal(surface, close, up, top)
    if _seating_normal(surface, -close, up, top) @ normal > -0.999:
        raise ValueError("Missing opposing planar faces")
    width = scale * np.ptp(surface.xyz @ normal)
    offsets = {n: 0.0 for n in group}
    gaps = []
    for name, link, sign in zip((left, right), sides, (-1, 1), strict=True):
        pad = parts[name]
        direction = sign * normal
        if pad.size < surface.size or _seating_normal(pad, -direction, up, top) @ direction > -0.9999:
            raise ValueError("Expected parallel long contact links")
        gap = scale * ((pad.xyz @ direction).min() - (surface.xyz @ direction).max())
        if not 0.1 <= gap - spec["preload"] <= 0.3:
            raise ValueError("Outside combined contact margins")
        for member in link:
            offsets[member] = -sign * spec["preload"]
        gaps.append(float(gap))
    basis = np.asarray(scene.objects[body].matrix_world.to_3x3())
    src = np.linalg.inv(basis)
    values = {}
    norm = 0.0
    # Engage the installation offsets before contact. Ease both effects out on release.
    fade = max(2, round(0.15 * fps))
    for f in range(max(scene.frame_start, lo - fade + 1), min(scene.frame_end, hi + fade - 1) + 1):
        scene.frame_set(f)
        rot = np.asarray(scene.objects[body].matrix_world.to_3x3()) @ src
        if not np.allclose(rot.T @ rot, np.eye(3), atol=0.0003) or np.linalg.det(rot) < 0:
            raise ValueError("Feedback requires rigid payload")
        axis = rot @ normal
        delta = np.asarray(span["errors_mm"][min(hi, max(f, lo)) - lo])
        tangent = spec["gain"] * (delta - axis * (axis @ delta))
        length = np.linalg.norm(tangent)
        tangent *= min(1.0, min(0.05 * width, 3.0) / max(length, 1e-10))
        norm = max(norm, float(np.linalg.norm(tangent)))
        x = 1 - max(0, lo - f, f - hi) / fade
        ease = x * x * (3 - 2 * x)
        values[f] = {n: (tangent + axis * offsets[n]) * ease / scale for n in group}
    return values, dict(
        start=lo, end=hi, initial_gaps_mm=gaps, peak_tangent_mm=norm, preload_mm=spec["preload"], gain=spec["gain"]
    )


def _apply_feedback(scene, spec):
    deltas = {}
    records = {}
    for i, span in enumerate(spec["feedback"]):
        try:
            frames, meta = _feedback_offsets(scene, spec, span)
        except ValueError as exc:
            records[str(i)] = dict(changed=False, reason=str(exc), grasp=span["grasp"])
            continue
        if meta["peak_tangent_mm"] < 1e-6 and not spec["preload"]:
            records[str(i)] = dict(changed=False, reason="No tangential correction", grasp=span["grasp"])
            continue
        for f, row in frames.items():
            for name, v in row.items():
                if f in deltas.setdefault(name, {}):
                    raise ValueError("Overlapping actuator feedback windows")
                deltas[name][f] = v
        records[str(i)] = dict(changed=True, grasp=span["grasp"], **meta)
    _key_pad_offsets(scene, deltas)
    scene.frame_set(scene.frame_start)
    return records


def _interior_edge_distance(a, b, bound):
    """Complete a vertex/face upper bound with interior edge/edge candidates."""

    def edges(obj, other):
        tri = np.asarray(obj.faces)
        ids = np.unique(np.sort(np.stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()], axis=1), axis=1), axis=0)
        p, q = obj.xyz[ids].swapaxes(0, 1)
        lo = np.minimum(p, q)
        hi = np.maximum(p, q)
        keep = ((lo <= other.hi + bound) & (hi >= other.lo - bound)).all(1)
        return p[keep], (q - p)[keep], lo[keep], hi[keep]

    x, u, lower, h = edges(a, b)
    y, v, low, high = edges(b, a)
    if not (len(x) and len(y)):
        return bound

    def dot(p, q):
        return np.einsum("ij,ij->i", p, q)

    best = bound * bound
    count = max(1, 65536 // len(y))
    for k in range(0, len(x), count):
        i, j = np.where(((lower[k : k + count, None] <= high + bound) & (h[k : k + count, None] >= low - bound)).all(2))
        if not len(i):
            continue
        i = i + k
        p, q = u[i], v[j]
        r = x[i] - y[j]
        aa, bb, cc = dot(p, p), dot(p, q), dot(q, q)
        d, e = dot(p, r), dot(q, r)
        det = aa * cc - bb * bb
        safe = det > 1e-12 * aa * cc
        inv = 1 / np.where(safe, det, 1.0)
        s = (bb * e - cc * d) * inv
        t = (aa * e - bb * d) * inv
        keep = safe & (s > 0) & (s < 1) & (t > 0) & (t < 1)
        if keep.any():
            w = r[keep] + s[keep, None] * p[keep] - t[keep, None] * q[keep]
            best = min(best, float(dot(w, w).min()))
    return float(math.sqrt(best))


def _pin_model(xyz, links, faces):
    """Point the major axes toward the area-weighted housing, not dense fasteners."""
    rest = np.ones(len(xyz), bool)
    rest[np.concatenate([part[0] for part in links])] = False
    tri = np.asarray(faces)
    a, b, w = xyz[tri[rest[tri].all(1)]].swapaxes(0, 1)
    area = np.linalg.norm(np.cross(a - b, a - w), axis=1)
    if not area.sum():
        raise ValueError("Missing carrier")
    center = np.average((a + b + w) / 3, axis=0, weights=area)
    pivots, axes, centers = [], [], []
    for ids, _ in links:
        p = xyz[ids]
        c = p.mean(0)
        v = np.linalg.svd(p - c, full_matrices=False)[2][0]
        if (center - c) @ v < 0:
            v = -v
        t = (p - c) @ v
        if (center - c) @ v < 0.35 * t.max():
            raise ValueError("Uncertain hinge end")
        pivots.append(p[t >= np.quantile(t, 0.93)].mean(0))
        axes.append(v)
        centers.append(c)
    if axes[0] @ axes[1] < 0.5:
        raise ValueError("Inconsistent link axes")
    axis = _unit(np.cross(centers[1] - centers[0], _unit(axes[0] + axes[1])))
    return axis, pivots


def _associated_vertices(xyz, faces, links):
    """Keep small islands, such as end caps, with the nearer link."""
    from collections import defaultdict

    sets = [set(sel.tolist()) for sel, _ in links]
    remaining = set(range(len(xyz))) - sets[0] - sets[1]
    adj = defaultdict(set)
    for face in faces:
        if face[0] in remaining:
            for i in face:
                adj[i].update(face)
    length = min(np.linalg.norm(np.ptp(xyz[sel], axis=0)) for sel, _ in links)
    while remaining:
        start = remaining.pop()
        block = {start}
        stack = [start]
        while stack:
            for i in adj[stack.pop()]:
                if i in remaining:
                    remaining.remove(i)
                    block.add(i)
                    stack.append(i)
        points = xyz[list(block)]
        if np.linalg.norm(np.ptp(points, axis=0)) > 0.15 * length:
            continue
        d = [np.linalg.norm(xyz[sel] - points.mean(0), axis=1).min() for sel, _ in links]
        if min(d) < 0.06 * length and 2 * min(d) < max(d):
            sets[int(np.argmin(d))].update(block)
    return [np.array(sorted(ids)) for ids in sets]


def _limited_link_path(minimum, weight):
    """Minimize squared opening and temporal variation above one-sided clearances."""
    q = minimum.copy()
    if weight == 0 or len(q) < 2:
        return q
    prev = q[:-1].copy()
    for _ in range(100):
        prev[:] = q[:-1]
        right = q[1:].copy()
        q[1:-1] = (prev[:-1] + right[1:]) * weight / (1 + 2 * weight)
        q[0] = right[0] * weight / (1 + weight)
        q[-1] = prev[-1] * weight / (1 + weight)
        np.maximum(q, minimum, out=q)
    return q


def _link_pose(pad, pivot, axis, theta):
    return _Surface.fragment((pad.xyz - pivot) @ _turn(axis, theta).T + pivot, slice(None), pad.faces)


def _clear_turn(pad, obstacles, pivot, axis):
    """Smallest outward turn that clears the obstacles; bounded, unilateral."""

    def free(t):
        probe = _link_pose(pad, pivot, axis, t)
        return not any(probe.intersects(x) for x in obstacles)

    step = 0.01
    reach = np.linalg.norm(pad.xyz - pivot, axis=1).max()
    for j in range(1, 11):
        hi = j * step
        if not free(hi):
            continue
        lo = hi - step
        for _ in range(10):
            mid = (lo + hi) * 0.5
            if free(mid):
                hi = mid
            else:
                lo = mid
        stop = min(0.10, hi + 0.22 / reach)
        return stop if free(stop) else hi
    return None


def _close_turn(pad, body, pivot, axis):
    """Close a nearly seated rigid pair to a nominal distance in millimetres."""

    def distance(t):
        q = _link_pose(pad, pivot, axis, t)
        g, _ = _clearance(body, q)
        return g if g <= 0 else _interior_edge_distance(q, body, g)

    start = distance(0.0)
    if not 0.31 < start <= 2.0:
        return 0.0
    reach = float(np.linalg.norm(pad.xyz - pivot, axis=1).max())
    lo, hi = 0.0, min(0.05, 3.0 / reach)
    if distance(hi) > 0.25:
        raise ValueError("Approach misses the moving target")
    for _ in range(14):
        mid = (lo + hi) * 0.5
        if distance(mid) > 0.25:
            lo = mid
        else:
            hi = mid
    if not 0.24 <= distance(lo) <= 0.26:
        raise ValueError("Could not seat opposing surfaces")
    return lo


def _shape_channels(delta, tol):
    """Produce a bounded relative-key basis without replacing the source action."""
    mat = delta.reshape(len(delta), -1)
    val, vec = np.linalg.eigh(mat @ mat.T)
    limit = math.sqrt(float(max(val[-1], 0))) * 1e-10
    residual = mat.copy()
    channels = []
    for j in range(len(val) - 1, max(-1, len(val) - 13), -1):
        if np.max(np.abs(residual)) <= tol:
            break
        v = vec[:, j]
        if val[j] <= limit * limit:
            break
        scale = float(np.max(abs(v)))
        spatial = (v @ mat) * scale
        weights = v / scale
        residual -= weights[:, None] * spatial
        channels.append((spatial.reshape(delta.shape[1:]), weights))
    if np.max(np.abs(residual)) > tol:
        raise ValueError("Motion too complex for bounded corrective keys")
    return channels


def _key_link_motion(scene, obj, channels):
    """Key only additive channels. Source interpolation, keys and modifiers stay intact."""
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    keys = obj.data.shape_keys
    basis = keys.reference_key
    coords = np.empty((len(basis.data), 3), dtype=np.float32)
    basis.data.foreach_get("co", coords.ravel())
    paths = set()
    for spatial, weights in channels:
        key = obj.shape_key_add(name="Contact angle", from_mix=False)
        key.relative_key = basis
        key.slider_min = -1.0
        key.slider_max = 1.0
        key.data.foreach_set("co", np.ascontiguousarray(coords + spatial, dtype=np.float32).ravel())
        if float(np.ptp(weights)) < 1e-9:
            key.value = float(weights[0])
            continue
        for j, val in enumerate(weights):
            key.value = float(val)
            key.keyframe_insert(data_path="value", frame=scene.frame_start + j)
        paths.add(key.path_from_id("value"))
    if paths:
        act = keys.animation_data.action
        curves = (
            [c for layer in act.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]
            if hasattr(act, "layers")
            else act.fcurves
        )
        for curve in curves:
            if curve.data_path in paths:
                for point in curve.keyframe_points:
                    point.interpolation = "LINEAR"
    obj.data.update()


def _linked_proposal(scene, graph, obj, others, evidence, weight):
    scale = 1000 * scene.unit_settings.scale_length
    cells = obj.data.shape_keys
    if (
        obj.type != "MESH"
        or obj.data.users != 1
        or obj.modifiers
        or obj.show_only_shape_key
        or (cells and not cells.use_relative)
    ):
        raise ValueError("Requires unshared additive mesh")
    frames = range(scene.frame_start, scene.frame_end + 1)
    scene.frame_set(frames.start)
    surface = _Surface(obj, graph)
    faces = surface.faces
    links = _component_links(surface.xyz, faces)
    if not links:
        raise ValueError("No unique articulated pair")
    full = _associated_vertices(surface.xyz, faces, links)
    if len(frames) > 2000 or len(frames) * len(surface.xyz) > 8_000_000:
        raise ValueError("Motion exceeds bake budget")
    closing = not any(r["crossing"] for r in evidence)
    target = evidence[0]["target"]
    if closing and (len(evidence) != 1 or evidence[0]["bilateral_near"] != len(frames)):
        raise ValueError("Insufficient evidence for continuous seating")
    initial = None
    min_angles = []
    impacts = []
    unresolved = 0
    selected = {item["target"] for item in evidence}

    def snapshot(f):
        scene.frame_set(f)
        raw = _Surface(obj, graph)
        if raw.faces != faces or len(raw.xyz) != len(surface.xyz):
            raise ValueError("Link topology changed")
        points = raw.xyz * scale
        axis, pins = _pin_model(points, links, faces)
        pads = [_Surface.fragment(points, *link) for link in links]
        obstacles = {}
        for name in others:
            p = _Surface(scene.objects[name], graph)
            obstacles[name] = _Surface.fragment(scale * p.xyz, slice(None), p.faces)
        return points, axis, pins, pads, obstacles

    def hits(pads, obstacles):
        return {(j, n) for j, p in enumerate(pads) for n, other in obstacles.items() if p.intersects(other)}

    for f in frames:
        pts, axis, pins, pads, obs = snapshot(f)
        hit = hits(pads, obs)
        impacts.append(hit)
        if closing:
            mat = np.asarray(obj.evaluated_get(graph).matrix_world)
            local = (np.vstack([pts, obs[target].xyz]) - mat[:3, 3] * scale) @ np.linalg.inv(mat[:3, :3]).T
            if initial is None:
                initial = local.copy()
                angles = [_close_turn(p, obs[target], pins[j], axis * (1 - 2 * j)) for j, p in enumerate(pads)]
            elif (
                initial.shape != local.shape or np.max(np.linalg.norm((initial - local) @ mat[:3, :3].T, axis=1)) > 0.02
            ):
                raise ValueError("Not a rigidly co-moving pair")
            if hit:
                raise ValueError("Resolve external crossings first")
        else:
            angles = [0.0, 0.0]
            for j, p in enumerate(pads):
                if not any((j, n) in hit for n in selected):
                    continue
                q = _clear_turn(p, [*obs.values(), pads[1 - j]], pins[j], axis * (2 * j - 1))
                if q is None:
                    unresolved += 1
                else:
                    angles[j] = q
        min_angles.append(angles)
    original = sum(bool(row) for row in impacts)
    q = np.asarray(min_angles)
    eligible = np.count_nonzero(np.any(q > 0, axis=1))
    if not eligible or (not closing and eligible < 0.5 * original):
        return dict(
            changed=False,
            reason="Insufficient local angular reach",
            affected=original,
            reachable=int(eligible),
            unsolved_pad_frames=unresolved,
        )
    q = _limited_link_path(q, weight) * np.array([1.0, -1.0]) * (1 if closing else -1)
    steps = np.abs(np.diff(q, axis=0))
    if steps.size and steps.max() > 0.05:
        raise ValueError("Abrupt link rotation")
    delta = np.zeros((len(q), len(surface.xyz), 3))
    remaining = 0
    worst = 0.0
    transforms = []
    for i, f in enumerate(frames):
        pts, axis, pins, pads, obs = snapshot(f)
        moved = pts.copy()
        for j, idx in enumerate(full):
            moved[idx] = (pts[idx] - pins[j]) @ _turn(axis, q[i, j]).T + pins[j]
        new = [_Surface.fragment(moved, *link) for link in links]
        hit = hits(new, obs)
        if not hit.issubset(impacts[i]) or new[0].intersects(new[1]):
            raise ValueError("Side swap or new obstruction")
        if hit:
            remaining += 1
        mat = np.asarray(obj.evaluated_get(graph).matrix_world)[:3, :3]
        transforms.append(mat)
        worst = max(worst, float(np.linalg.norm(moved - pts, axis=1).max()))
        delta[i] = ((moved - pts) @ np.linalg.inv(mat).T) / scale
    if not closing and remaining >= original:
        raise ValueError("No reduction in external crossings")
    tol = 0.0001 / (scale * max(np.linalg.norm(m, 2) for m in transforms))
    channels = _shape_channels(delta, tol)
    if not channels:
        raise ValueError("No angular change required")
    return dict(
        changed=True,
        kind="co-moving seat" if closing else "angular clearance",
        new_keys=len(channels),
        max_shift_mm=worst,
        unsolved_pad_frames=unresolved,
        before=original,
        after=remaining,
        control_radians=q.tolist(),
    ), channels


def _linked_geometry(scene, spec):
    graph = bpy.context.evaluated_depsgraph_get()
    groups = {n: i for i, g in enumerate(spec["groups"]) for n in g}
    matches = spec["link_evidence"]
    tools = {entry["tool"] for entry in matches}
    if len(tools) != 1:
        return {n: dict(changed=False, reason="Competing mechanisms") for n in tools}
    name = next(iter(tools))
    others = [n for n in groups if groups[n] != groups[name]]
    obj = scene.objects[name]
    try:
        proposal = _linked_proposal(scene, graph, obj, others, matches, spec["continuity"])
    except (ValueError, np.linalg.LinAlgError) as e:
        return {name: dict(changed=False, reason=str(e))}
    if isinstance(proposal, dict):
        return {name: proposal}
    result, channels = proposal
    _key_link_motion(scene, obj, channels)
    return {name: result}


def _capture_confinement(scene, graph, work, pairs):
    """Export rigid translations only. Keep moving parts and every mesh in their original coordinate system."""
    frames = scene.frame_end - scene.frame_start
    if frames < 5 or frames > 1600:
        return {}
    scale = 1000 * scene.unit_settings.scale_length
    fps = scene.render.fps / scene.render.fps_base
    div = max(2, min(16, round(240 / fps)))
    files = {}
    for index, (outer, inner) in enumerate(pairs):
        objs = [scene.objects[name] for name in (outer, inner)]
        child = objs[1]
        if child.parent or child.constraints or child.rigid_body or child.children or child.animation_data is None:
            continue
        anim = child.animation_data
        if anim.drivers or anim.nla_tracks or not anim.action or anim.action.users > 1:
            continue
        if any(
            c.data_path == "delta_location"
            for layer in anim.action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for c in bag.fcurves
        ):
            continue
        scene.frame_set(scene.frame_start)
        init = [_Surface(obj, graph) for obj in objs]
        # Centring several thousand vertices in float32 can look like a small
        # deformation even for a pure translation. Keep the rigidity threshold.
        origin = init[0].xyz.mean(0, dtype=np.float64)
        X = [(s.xyz - s.xyz.mean(0, dtype=np.float64)) * scale for s in init]
        F = [np.asarray(s.faces, dtype=int) for s in init]
        if min(len(x) for x in X) < 8 or max(len(x) for x in X) > 100000:
            continue
        if np.any(np.ptp(X[1], axis=0)[:2] >= np.ptp(X[0], axis=0)[:2]):
            continue
        d = np.linalg.norm(X[0][:, :2], axis=1)
        if np.min(np.linalg.norm(X[1][:, :2], axis=1)) >= d.max():
            continue
        P = []
        for tick in range(frames * div + 1):
            scene.frame_set(scene.frame_start + tick // div, subframe=(tick % div) / div)
            if np.linalg.norm(child.delta_location) > 1.0e-9:
                break
            parts = [_Surface(obj, graph) for obj in objs]
            if any(
                len(s.xyz) != len(x)
                or np.abs(scale * (s.xyz - s.xyz.mean(0, dtype=np.float64)) - x).max() > 0.001
                or not np.array_equal(s.faces, f)
                for s, x, f in zip(parts, X, F, strict=True)
            ):
                break
            P.append([(s.xyz.mean(0, dtype=np.float64) - origin) * scale for s in parts])
        else:
            name = f"enclosed_{index}.npz"
            np.savez(work / name, x=X[0], f=F[0], y=X[1], g=F[1], poses=P, substeps=div)
            files[inner] = dict(outer=outer, file=name)
    scene.frame_set(scene.frame_start)
    return files


def _apply_confinement(scene, corrections, *, with_tools=False):
    records = {}
    scale = 1000 * scene.unit_settings.scale_length
    dimensions = 3 if with_tools else 2
    for name, change in corrections.items():
        obj = scene.objects[name]
        if (
            obj.parent
            or obj.constraints
            or obj.rigid_body
            or (obj.children and not with_tools)
            or not obj.animation_data
        ):
            raise ValueError("Not an isolated translated body")
        values = np.asarray(change["delta"]) / scale
        slopes = np.asarray(change["slope"]) / scale
        if values.shape != (scene.frame_end - scene.frame_start + 1, dimensions) or slopes.shape != values.shape:
            raise ValueError("Unexpected motion length")
        for i, point in enumerate(values):
            for axis, v in enumerate(point):
                obj.delta_location[axis] = float(v)
                obj.keyframe_insert(data_path="delta_location", index=axis, frame=scene.frame_start + i)
        curves = [
            curve
            for layer in obj.animation_data.action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for curve in bag.fcurves
            if curve.data_path == "delta_location"
        ]
        if len(curves) != dimensions:
            raise ValueError("Unexpected location channels")
        for cu in curves:
            axis = cu.array_index
            for i, p in enumerate(cu.keyframe_points):
                p.interpolation = "BEZIER"
                p.handle_left_type = p.handle_right_type = "FREE"
                t = scene.frame_start + i
                p.handle_left = (t - 1 / 3, values[i, axis] - slopes[i, axis] / 3)
                p.handle_right = (t + 1 / 3, values[i, axis] + slopes[i, axis] / 3)
            cu.update()
        records[name] = dict(changed=True, **change["info"])
    scene.frame_set(scene.frame_start)
    return records


def _passage_offset(up_gap, lateral_gap, lo, hi, rate):
    """Seek one C1 detour that clears vertically before a sideways separation."""
    n = len(up_gap)
    t = np.arange(n)
    center = (lo + hi) // 2
    above = np.flatnonzero((t < lo) & (up_gap <= 0))
    outside = np.flatnonzero((t > hi) & (lateral_gap.min(1) <= 0))
    if not len(above) or not len(outside):
        return None
    start = max(0, center - int(0.42 * rate))
    stop = min(n - 1, hi + int(0.32 * rate))
    if min(lo - start, stop - hi) < 4:
        return None
    best = None
    for pivot in range(max(start + 1, lo - int(0.09 * rate)), min(stop, hi + int(0.14 * rate))):
        weight = np.maximum(0.0, 1.0 - ((t - pivot) / np.where(t < pivot, pivot - start, stop - pivot)) ** 2) ** 3
        scale = np.maximum(weight, 1e-9)
        before = slice(above[-1], pivot + 1)
        after = slice(pivot, stop + 1)
        lift = float(np.max(up_gap[before] / scale[before], initial=0.0))
        advance = np.maximum(0.0, (lateral_gap[after] / scale[after, None]).max(0))
        if advance.min() > 0:
            continue
        peak = np.array([0.0, 0.0, lift])
        length = float(np.linalg.norm(peak))
        if best is None or length < best[0]:
            best = (length, dict(start=start, stop=stop, pivot=pivot, offset=peak.tolist()))
    return best[1] if best is not None else None


def _detour_profile(frames, start, pivot, stop, offset):
    t = np.asarray(frames, float) - pivot
    scale = np.where(t < 0, pivot - start, stop - pivot)
    factor = np.maximum(0.0, 1.0 - (t / scale) ** 2)
    return factor[:, None] ** 3 * offset, (-6 * t * factor**2 / scale**2)[:, None] * offset


def _transit_edit(scene, graph, root, other, span, div, guard):
    """Read a full frame neighbourhood, leaving a free endpoint on either side."""
    units = 1000 * scene.unit_settings.scale_length
    fps = scene.render.fps / scene.render.fps_base
    rate = fps * div
    first = max(div * scene.frame_start, int(span[0] - rate * 0.55))
    last = min(div * scene.frame_end, int(span[-1] + rate * 0.55))
    center = int((span[0] + span[-1]) // 2)

    def step(t):
        scene.frame_set(t // div, subframe=t % div / div)

    step(center)
    main = _Surface(root, graph)
    actor = main.center - _Surface(other, graph).center
    if np.linalg.norm(actor[:2]) * units < 0.01:
        return
    extent = np.linalg.norm(main.hi - main.lo) * units
    angles = np.arctan2(actor[1], actor[0]) + np.deg2rad(np.arange(-35.0, 35.01, 2.5))
    axes = np.column_stack([np.cos(angles), np.sin(angles)])
    vertical = []
    side = []
    low = []
    for tick in range(first, last + 1):
        step(tick)
        a = _Surface(root, graph).xyz.astype(float) * units
        b = _Surface(other, graph).xyz.astype(float) * units
        low.append(float(a[:, 2].min()))
        vertical.append(b[:, 2].max() - low[-1] + guard)
        side.append((b[:, :2] @ axes.T).max(0) - (a[:, :2] @ axes.T).min(0) + guard)
    # Traversing with reversed time is equivalent for an outgoing lift.
    lo, hi = int(span[0] - first), int(span[-1] - first)
    flip = vertical[max(lo - 1, 0)] > vertical[min(hi + 1, len(side) - 1)]
    direction = -1 if flip else 1
    if flip:
        lo, hi = len(side) - hi - 1, len(side) - lo - 1
    height = np.asarray(low)[::direction]
    if height[: lo + 1].max() - height[hi:].min() < 10:
        return
    plan = _passage_offset(np.asarray(vertical)[::direction], np.asarray(side)[::direction], lo, hi, rate)
    if plan is None or np.linalg.norm(plan["offset"]) > extent * 0.25:
        return
    for key in ("start", "pivot", "stop"):
        plan[key] = float((last - plan[key] if flip else first + plan[key]) / div)
    if flip:
        plan["start"], plan["stop"] = plan["stop"], plan["start"]
    return plan


def _transit_changes(scene, graph, data):
    declared = set(sum(data["groups"], []))
    trials = {}
    active = {}
    div = data["substeps"]
    for event in data["transit"]:
        if event["ticks"][0] < div * scene.frame_start or event["ticks"][1] > div * scene.frame_end:
            raise ValueError("Transit outside scene")
        name, tool_a, tool_b = event["actors"]
        load = scene.objects[name]
        obstacle = scene.objects[event["obstacle"]]
        members = {child.name for child in load.children_recursive}
        if not {tool_a, tool_b} <= members or obstacle.name in members:
            continue
        allowed = next(g for g in data["groups"] if tool_a in g)
        if members & declared != set(allowed) or not members - declared <= set(data["attachments"]):
            continue
        if any(
            o.type not in {"MESH", "EMPTY"}
            or o.constraints
            or o.animation_data
            or o.rigid_body
            or o.parent_type != "OBJECT"
            for o in load.children_recursive
        ):
            continue
        if (
            load.parent
            or load.rigid_body
            or load.constraints
            or not load.animation_data
            or load.delta_location.length > 1e-8
        ):
            continue
        if load.animation_data.drivers or load.animation_data.nla_tracks:
            continue
        action = load.animation_data.action
        if not action or action.users > 1:
            continue
        if any(
            cu.data_path == "delta_location"
            for layer in action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for cu in bag.fcurves
        ):
            continue
        plan = _transit_edit(scene, graph, load, obstacle, event["ticks"], div, data["guard_mm"])
        if not plan or np.linalg.norm(plan["offset"]) < 1e-6:
            continue
        old = trials.setdefault(name, [])
        if any(min(plan["stop"], q["stop"]) > max(plan["start"], q["start"]) for q in old):
            active[name] = False
        old.append(dict(obstacle=obstacle.name, **plan))
    times = np.arange(scene.frame_start, scene.frame_end + 1)
    updates = {}
    for name, plans in trials.items():
        if not active.get(name, True):
            continue
        values = np.zeros((len(times), 3))
        slopes = np.zeros_like(values)
        for config in plans:
            dv, ds = _detour_profile(times, config["start"], config["pivot"], config["stop"], config["offset"])
            values += dv
            slopes += ds
        updates[name] = dict(
            info=dict(
                plans=plans, attachments=sorted({c.name for c in scene.objects[name].children_recursive} - declared)
            ),
            delta=values,
            slope=slopes,
        )
    return updates


# Contacts at a matched cross-section. All distances in millimetres.
def _tread_profile(body, pads, scale):
    X = np.asarray(body.xyz, float) * scale
    a, b = (np.asarray(p.xyz, float) * scale for p in pads)
    origin = X.mean(0)
    v = X - origin
    sight = (a.mean(0) + b.mean(0)) * 0.5 - origin
    _, vec = np.linalg.eigh(v.T @ v)
    z = vec[:, int(np.argmax(abs(sight @ vec)))]
    if z @ sight < 0:
        z = -z
    alt = v @ z
    r = np.linalg.norm(v - alt[:, None] * z, axis=1)
    ids = np.nonzero(abs(alt - alt.max()) < 0.002)[0]
    if len(ids) < 32:
        return
    R = np.unique(np.round(r[ids], 3))
    if len(R) != 2 or min(R) < 10 or R[1] > R[0] * 1.3:
        return
    mid = sight - (sight @ z) * z
    if abs(np.linalg.norm(mid) - R.mean()) > R[0] * 0.14:
        return
    u = _unit(mid)
    w = np.cross(z, u)
    basis = np.array([u, w, z]).T
    U = (X - origin) @ basis
    order = []
    profiles = []
    for p in (a, b):
        y = (p - origin) @ basis
        side = int(y[:, 0].mean() > R.mean())
        if (
            len(y) % 4
            or not 7.95 < np.min(np.ptp(y[:, 0].reshape(-1, 4), axis=1)) < 8.7
            or np.ptp(y[:, 0]) > 16
            or np.ptp(y[:, 1]) >= 0.75 * R[0]
            or not y[:, 2].min() < alt.max() < y[:, 2].max()
        ):
            return
        if np.max(abs(y[:, 1])) > 0.42 * R[0] or abs(y[:, 1].mean()) > 0.015:
            return
        order.append(side)
        ring = U[ids[abs(r[ids] - R[side]) < 0.002], :2]
        if len(ring) < 16:
            return
        angle = np.arctan2(ring[:, 1], ring[:, 0])
        ring = ring[np.argsort(angle)]
        diff = np.roll(ring, -1, axis=0) - ring
        norm = diff[:, [1, 0]] * [1, -1]
        norm /= np.linalg.norm(norm, axis=1)[:, None]
        at = (norm * ring).sum(1)
        if not (min(at) > 0.96 * R[side]):
            return
        valid = norm[:, 0] > 0.7
        profiles.append((y, norm[valid], at[valid]))
    if sum(order) != 1:
        return
    return origin, basis, order, profiles


def _parallel_pad(points, norm, at, gap, side):
    """Keep width, height, thickness at centre. Add facets parallel to those visible on the wall."""
    lo, hi = points[:, 1].min(), points[:, 1].max()
    bottom, top = points[:, 2].min(), points[:, 2].max()
    gap_sign = 1 if side else -1
    m = -norm[:, 1] / norm[:, 0]
    c = (at + gap * gap_sign) / norm[:, 0]
    knots = [lo, hi]
    for i in range(len(m) - 1):
        if abs(m[i] - m[i + 1]) < 1e-7:
            continue
        q = (c[i + 1] - c[i]) / (m[i] - m[i + 1])
        if lo + 0.02 < q < hi - 0.02 and abs((m * q + c).min() - m[i] * q - c[i]) < 0.001:
            knots.append(q)
    knots = np.unique(np.round(knots, 6))
    if len(knots) < 3:
        raise ValueError("No reliable support polygon")
    x = np.min(knots[:, None] * m + c, axis=1)
    outer = x + gap_sign * 8.0
    if side:
        inner = x
    else:
        inner, outer = outer, x
    V = []
    F = []

    def quad(i, j, k, h):
        F.extend([(i, j, k), (k, h, i)])

    for i, (q, a, b) in enumerate(zip(knots, inner, outer, strict=True)):
        p = i * 4
        V.extend([(a, q, bottom), (b, q, bottom), (b, q, top), (a, q, top)])
        if i == 0:
            quad(0, 1, 2, 3)
        if i + 1 == len(knots):
            quad(p + 3, p + 2, p + 1, p)
        if i:
            for j in range(4):
                nxt = (j + 1) % 4
                quad(p - 4 + j, p + j, p + nxt, p - 4 + nxt)
    return np.array(V), F


def _actual_gap(body, pad):
    g = _clearance(body, pad)[0]
    return _interior_edge_distance(body, pad, g) if g > 0 else g


def _seat_transit_surfaces(scene, graph, roles, group, f, gap, width_ratio=None):
    scene.frame_set(f)
    if len(group) != 5:
        return
    body = scene.objects[roles[0]]
    handles = [scene.objects[n] for n in group]
    if any(o.parent != body or o.constraints or o.animation_data for o in handles):
        return
    pads = [scene.objects[s] for s in roles[1:]]
    if any(o.data.users != 1 or o.data.shape_keys or o.modifiers or len(o.data.materials) > 1 for o in pads):
        return
    scale = scene.unit_settings.scale_length * 1000
    U = _Surface(body, graph)
    links = [_Surface(o, graph) for o in pads]
    rim = _tread_profile(U, links, scale)
    if rim is None:
        return
    origin, basis, order, profiles = rim
    plan = []
    log = []
    radius = min(float(np.mean(c)) for _, _, c in profiles)
    for o, p, j, (pts, n, c) in zip(pads, links, order, profiles, strict=True):
        original = _actual_gap(U, p) * scale
        if not 0.05 < original < 0.32:
            return
        width = float(np.ptp(pts[:, 1]))
        if width_ratio is not None:
            if width < 0.01:
                return
            mid = 0.5 * (pts[:, 1].max() + pts[:, 1].min())
            pts[:, 1] = (pts[:, 1] - mid) * width_ratio * radius / width
        co, F = _parallel_pad(pts, n, c, gap, j)
        v = (co @ basis.T + origin) / scale
        after = _Surface.fragment(v, slice(None), F)
        new = _actual_gap(U, after) * scale
        if abs(new - gap) > 0.002:
            return
        if not any(after.intersects(_Surface(h, graph)) for h in handles if h not in pads):
            return
        co = _apply_pose(np.linalg.inv(np.array(o.matrix_world)), v)
        if o.data.animation_data or o.data.uv_layers:
            return
        plan.append((o, co, F))
        log.append(
            dict(
                name=o.name,
                before=float(original),
                after=float(new),
                size=len(co),
                initial_width_mm=width,
                width_mm=float(np.ptp(pts[:, 1])),
            )
        )
    for o, x, f in plan:
        geom = bpy.data.meshes.new(o.data.name + " seat")
        geom.from_pydata(x.tolist(), [], f)
        for mat in o.data.materials:
            geom.materials.append(mat)
        geom.update()
        o.data = geom
    bpy.context.view_layer.update()
    return log


def _plan_transit(scene, graph, data):
    """An edit to the authored timeline. A separate gravity test must drive the tool only."""
    corrections = _transit_changes(scene, graph, data)
    records = _apply_confinement(scene, corrections, with_tools=True)
    if data["seat_gap"] is not None:
        for name, entry in records.items():
            ev = next(e for e in data["transit"] if e["actors"][0] == name)
            roles = ev["actors"]
            group = next(g for g in data["groups"] if roles[1] in g)
            log = _seat_transit_surfaces(scene, graph, roles, group, ev["anchor"], data["seat_gap"])
            entry["pad_adjustments"] = log or []
    scene.frame_set(scene.frame_start)
    return records


def _fit_attached_pair(scene, graph, data):
    """At most one reversible geometry proposal per rigid assembly."""
    edits = {}
    for window in data["pad_fits"]:
        roles = window["actors"]
        group = next(g for g in data["groups"] if roles[1] in g)
        if roles[0] in edits or roles[2] not in group:
            continue
        try:
            detail = _seat_transit_surfaces(
                scene, graph, roles, group, window["anchor"], data["seat_gap"], data["width_ratio"]
            )
        except ValueError as exc:
            edits[roles[0]] = dict(changed=False, reason=str(exc))
            continue
        edits[roles[0]] = dict(changed=bool(detail), source=window, pad_adjustments=detail or [])
    scene.frame_set(scene.frame_start)
    return edits


def _prepare_geometry(request):
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    graph = bpy.context.evaluated_depsgraph_get()
    data = json.loads(request.read_text())
    if "observed_enclosures" in data:
        records = _capture_confinement(scene, graph, request.parent, data["observed_enclosures"])
        (request.parent / "enclosures.json").write_text(json.dumps(records))
        return
    if "pad_fits" in data:
        records = _fit_attached_pair(scene, graph, data)
    elif "transit" in data:
        records = _plan_transit(scene, graph, data)
    elif "confined_motion" in data:
        records = _apply_confinement(scene, data["confined_motion"])
    elif "link_evidence" in data:
        records = _linked_geometry(scene, data)
    elif "feedback" in data:
        records = _apply_feedback(scene, data)
    elif "articulated" in data:
        records = _joint_repair(scene, data)
    elif "connect" in data:
        records = _return_tracks(scene, data)
    elif "detour" in data:
        records = _free_space_tracks(scene, data)
    elif "held" in data:
        records = _stage_grip(scene, data)
    elif "persistent" in data:
        changes = _fixed_layout(scene, data["groups"], data["persistent"])
        records = {str(i): v for i, v in enumerate(changes)}
    else:
        names = sum(data["groups"], [])
        records = {n: _condition_shell(scene.objects[n], graph, scene.unit_settings.scale_length) for n in names}
    (request.parent / "geometry.json").write_text(json.dumps(records, allow_nan=False))
    dest = (request.parent / "result.blend").resolve()
    if dest == Path(bpy.data.filepath).resolve():
        raise ValueError("Cannot overwrite parent")
    if any(row["changed"] for row in records.values()):
        bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True, copy=True)


def _ridge_profile(x, vec):
    """Detect a supported annular profile on the approached end. Lengths in mm."""
    center = x.mean(0)
    v = x - center
    eig, U = np.linalg.eigh(v.T @ v)
    if eig[1] - eig[0] < eig[2] - eig[1]:
        up = U[:, 2]
        similar = eig[:2]
    else:
        up = U[:, 0]
        similar = eig[1:]
    if similar[1] > 1.01 * similar[0]:
        return
    if up @ vec < 0:
        up = -up
    if up @ vec < 0.45 * np.linalg.norm(vec):
        return
    z = v @ up
    r = np.linalg.norm(v - z[:, None] * up, axis=1)
    radius = r.max()
    height = np.ptp(z)
    top = z.max()
    rings, counts = np.unique(np.round(np.stack([r, z], axis=1), 3), return_counts=True, axis=0)
    zone = rings[(counts > 7) & (rings[:, 1] > top - 0.15 * height) & (rings[:, 0] > 0.45 * radius)]
    if len(zone) < 4:
        return
    ri = zone[0, 0]
    cap = zone[zone[:, 0] == ri, 1].max()
    ordered = zone[(zone[:, 1] >= cap - 0.005)]
    if len(ordered) < 3 or cap > top - 0.1 or top - cap > height * 0.08:
        return
    peak = ordered[ordered[:, 1] > top - 0.005]
    if not len(peak):
        return None
    ro = ordered[-1, 0]
    r0 = peak[0, 0]
    r1 = peak[-1, 0]
    if r0 < ri or r1 > ro or ro - ri > 0.2 * radius:
        return
    if len(peak) == 1:
        middle = ordered[(ordered[:, 0] > r0) & (ordered[:, 1] > cap + 0.005)]
        if len(middle):
            r1 = middle[0, 0]
        else:
            r1 = ro
            next_r = zone[(zone[:, 0] > ro) & (zone[:, 1] < cap + 0.005)]
            if not len(next_r):
                return
            ro = next_r[0, 0]
    if not (ri < r0 < r1 <= ro):
        return
    # Check full circumferential coverage
    for ring in [ri, r0, r1, ro]:
        q = (np.abs(r - ring) < 0.002) & (z > cap - 0.08 * height)
        if q.sum() < 12 or np.linalg.norm((v - z[:, None] * up)[q].mean(0)) > 0.005 * radius:
            return
    return dict(center=center, axis=up, r=r, z=z, ri=ri, ro=ro, r0=r0, r1=r1, top=top, cap=cap, height=height)


def _recess_rings(profile, h, straight=1.0):
    ri, ro, r0, r1, cap, top = (profile[k] for k in ("ri", "ro", "r0", "r1", "cap", "top"))
    z = profile["z"].copy()
    r = profile["r"].copy()
    new_cap = top - h
    delta = cap - new_cap
    # Maintain cap thickness and keep original overall height.
    core = ((r < r0 - 0.002) | ((r < r1 - 0.002) & (z < cap - 0.002))) & (z > cap - 0.10 * profile["height"])
    z[core] -= delta
    inner = (abs(r - r0) < 0.002) & (abs(z - top) < 0.002) & ~core
    outer = (abs(r - r1) < 0.002) & (z > cap - 0.005) & ~core
    foot = (abs(r - ro) < 0.002) & (z > cap - 0.1 * profile["height"]) & ~outer & ~core
    if not all(np.any(q) for q in (core, inner, outer, foot)):
        return None
    z[foot] = new_cap
    z[outer] = top
    r[inner] = r0 + (ri - r0) * straight
    r[outer] = r1 + (ro - r1) * straight
    return r, z


def _recess_points(profile, x, h, straight=1.0):
    rings = _recess_rings(profile, h, straight)
    if rings is None:
        return None
    r, z = rings
    up = profile["axis"]
    old = profile["r"]
    v = x - profile["center"] - profile["z"][:, None] * up
    return profile["center"] + v * (r / np.maximum(1e-9, old))[:, None] + z[:, None] * up


def _contact_arc(a, b, low, high, width, n):
    v = []
    tri = []

    def quad(i, j, k, end_index):
        tri.extend([(i, j, k), (k, end_index, i)])

    for i, t in enumerate(np.linspace(-width, width, n + 1)):
        p = 4 * i
        for r, z in ((a, low), (b, low), (b, high), (a, high)):
            v.append((np.sqrt(r * r - t * t), t, z))
        if i == 0:
            quad(0, 1, 2, 3)
        if i == n:
            quad(p + 3, p + 2, p + 1, p)
        if i:
            for j in range(4):
                k = (j + 1) % 4
                quad(p - 4 + j, p + j, p + k, p - 4 + k)
    return np.array(v), tri


def _layout_mount(profile, parts, roles, scale):
    origin = profile["center"]
    z = profile["axis"]
    mid = (parts[roles[0]].center + parts[roles[1]].center) * scale / 2 - origin
    radial = mid - z * (z @ mid)
    if np.linalg.norm(radial) < 0.15 * profile["ri"]:
        w = parts[roles[1]].center - parts[roles[0]].center
        radial = w - z * (z @ w)
    er = _unit(radial)
    et = np.cross(z, er)
    basis = np.stack([er, et, z], axis=1)
    pair = sorted(roles, key=lambda n: parts[n].center @ er)
    pin = _hinge_model(parts, pair, z)[-1]
    arms = [k for k in parts if k != pin and k not in pair]
    if len(arms) != 2:
        return
    ref = parts[pin].center * scale
    ends = {}
    for n in arms:
        x = parts[n].xyz * scale
        h = x @ z
        ends[n] = x[h <= h.min() + 0.04 * profile["height"]].mean(0)
    arms.sort(key=lambda n: ends[n] @ er)
    target = origin + er * (profile["ri"] + profile["ro"]) * 0.5
    offset = target - (ends[arms[0]] + ends[arms[1]]) / 2
    low = min(((parts[n].xyz * scale - origin) @ z).min() for n in arms)
    offset += z * (max(0, profile["top"] + 0.25 - low) - offset @ z)
    if np.linalg.norm(offset) > 0.4 * profile["height"]:
        return
    shifts = {pin: _rigid(np.eye(3), ref / scale, offset / scale)}
    angles = []
    for n, goal in zip(arms, [profile["ri"] - 4, profile["ro"] + 4]):
        reach = max(1.0, (ref - ends[n]) @ z)
        ang = np.clip(np.arcsin(np.clip(((ends[n] + offset - origin) @ er - goal) / reach, -1.0, 1.0)), -0.16, 0.16)
        shifts[n] = _rigid(_turn(et, ang), ref / scale, offset / scale)
        angles.append(float(np.rad2deg(ang)))
    return basis, pair, arms, shifts, angles


def _contact_insert(profile, x, faces, layout, parts, scale, h, width, gap, n):
    basis, pair, arms, shifts, angles = layout
    origin = profile["center"]
    height = profile["height"]
    if profile["ri"] <= width + 8 + gap:
        return "insufficient clearance"
    revised = _recess_points(profile, x * scale, h)
    if revised is None:
        return "incomplete profile"
    revised = revised / scale

    def tree(v, f):
        return BVHTree.FromPolygons(v.tolist(), f, all_triangles=True)

    bvh = tree(revised, faces)
    linked = {}
    for a, T in shifts.items():
        link = tree(_apply_pose(T, parts[a].xyz), parts[a].faces)
        if link.overlap(bvh):
            return "body-link"
        linked[a] = link
    state = [(revised, faces)]
    for i, (a, b) in enumerate(
        [(profile["ri"] - gap - 8, profile["ri"] - gap), (profile["ro"] + gap, profile["ro"] + gap + 8)]
    ):
        pad, tri = _contact_arc(a, b, profile["top"] - h + 0.36, profile["top"] + min(height * 0.087, 12.0), width, n)
        pts = (pad @ basis.T + origin) / scale
        tb = tree(pts, tri)
        if tb.overlap(bvh):
            return "body-pad"
        if not linked[arms[i]].overlap(tb):
            return "detached-" + str(i)
        state.append((pts, tri))
    return state


def _rim_state(scene, names, group, anchor):
    # Only a rigidly installed pair is supported. The graph is detached in the free-body test.
    scene.frame_set(anchor)
    graph = bpy.context.evaluated_depsgraph_get()
    obj = scene.objects[names[0]]
    if obj.modifiers or obj.data.shape_keys or obj.data.animation_data or len(group) != 5:
        return None
    if any(
        scene.objects[n].parent != obj or scene.objects[n].animation_data or scene.objects[n].constraints for n in group
    ):
        return None
    if any(
        len(scene.objects[n].data.materials) > 1
        or scene.objects[n].data.shape_keys
        or any(m.type not in {"BEVEL", "WEIGHTED_NORMAL"} for m in scene.objects[n].modifiers)
        for n in names[1:]
    ):
        return None
    parts = {n: _Surface(scene.objects[n], graph) for n in group}
    body = _Surface(obj, graph)
    scale = 1000 * scene.unit_settings.scale_length
    near = (parts[names[1]].center + parts[names[2]].center) * 0.5
    profile = _ridge_profile(body.xyz * scale, (near - body.center) * scale)
    # This stock uses an 8 mm radial thickness. Reject incompatible actuator dimensions.
    if profile is None or not all(12 < parts[n].size * scale < 52 for n in names[1:]):
        return None
    if max(parts[n].size for n in names[1:]) >= 0.45 * body.size:
        return None
    if min(parts[n].size * scale for n in names[1:]) <= 0.25 * profile["ri"]:
        return None
    try:
        layout = _layout_mount(profile, parts, names[1:], scale)
    except ValueError:
        return None
    if layout is None:
        return None
    return profile, parts, body, scale, layout


def _rim_fit(data, names, params):
    profile, parts, body, scale, layout = data
    state = _contact_insert(profile, body.xyz, body.faces, layout, parts, scale, **params)
    if isinstance(state, str):
        return None

    # Bound the change in the signed material volume. Do not change total height.
    def volume(points):
        return np.linalg.det((points - points.mean(0))[np.array(body.faces)]).sum() / 6

    original = volume(body.xyz)
    if original <= 0:
        return None
    fraction = float(volume(state[0][0]) / original - 1)
    if abs(fraction) > 0.08:
        return None
    if layout[1][0] != names[1]:
        state = [state[0], state[2], state[1]]
    props = dict(
        volume_change=fraction,
        angles_deg=layout[-1],
        shift_mm=float(np.linalg.norm(next(iter(layout[3].values()))[:3, 3]) * scale),
    )
    return state, props


def _write_rim(scene, names, data, state):
    # Use the visible mesh itself. No hidden shape, constraint, or edit to payload keys.
    for i, (n, (xyz, tri)) in enumerate(zip(names, state, strict=True)):
        obj = scene.objects[n]
        points = _apply_pose(np.linalg.inv(np.array(obj.matrix_world)), xyz)
        if i == 0:
            mesh = obj.data.copy()
            mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
        else:
            mesh = bpy.data.meshes.new(obj.data.name + " contact")
            mesh.from_pydata(points.tolist(), [], tri)
            for mat in obj.data.materials:
                mesh.materials.append(mat)
            obj.modifiers.clear()
        mesh.update()
        obj.data = mesh
    for n, pose in data[-1][3].items():
        obj = scene.objects[n]
        obj.matrix_world = mathutils.Matrix(pose) @ obj.matrix_world
    bpy.context.view_layer.update()


def _rim_plans(scene, contract):
    plans = []
    occupied = set()
    for names, window in zip(contract["grasps"], contract["windows"], strict=True):
        group = next(g for g in contract["groups"] if names[1] in g)
        if not window or names[2] not in group or occupied.intersection(names):
            plans.append([])
            continue
        f = sorted(window)[len(window) // 2]
        data = _rim_state(scene, names, group, f)
        if data is None:
            plans.append([])
            continue
        occupied.update(names)
        profile, _, _, _, layout = data
        move = layout[0][:, 0]
        if layout[1][0] != names[1]:
            move = -move
        options = []
        size = profile["height"]
        for ratio, width, gap, n in product((0.045, 0.065, 0.085), (0.043, 0.076), (0.15, 0.2, 0.245), (3, 6)):
            depth = ratio * size
            if depth <= profile["top"] - profile["cap"] or width * size >= 0.5 * profile["ri"]:
                continue
            params = dict(h=float(depth), width=float(width * size), gap=gap, n=n)
            fit = _rim_fit(data, names, params)
            if fit is None:
                continue
            state, details = fit
            options.append((dict(anchor=f, params=params, **details), state, move))
        plans.append(options)
    return plans


def _stress_lift(state, units, steps, travel, carry=0.0):
    trace = []
    seq = _lift_path(state, units, steps=steps, travel=travel, carry=carry)
    score = _hold_probe(state, units, seq, trace)
    w = min(abs(t[0]["quat"][0]) for t in trace)
    angle = math.degrees(2 * math.acos(min(1.0, w)))
    return dict(mm=score["max_drift_mm"], deg=angle, ok=bool(score["held"] and angle <= 6))


def _screen_rims(plans, units):
    records = []
    for options in plans:
        entries = []
        for item, state, axis in options:
            first = _stress_lift(state, units, 24, 0.02)
            item["screen"] = first
            if first["ok"]:
                item["transfer"] = _stress_lift(state, units, 36, 0.018, 0.013)
            if item.get("transfer", {}).get("ok"):
                for label, sign in (("narrower", -1), ("wider", 1)):
                    delta = axis * (sign * 2e-5 / units)
                    moved = [state[0], (state[1][0] - delta, state[1][1]), (state[2][0] + delta, state[2][1])]
                    item[label] = _stress_lift(moved, units, 24, 0.02)
            entries.append(item)
        records.append(entries)
    return records


def _choose_rim(options):
    def rank(entry):
        tests = [entry[n] for n in ("screen", "transfer", "wider", "narrower")]
        cost = np.mean([min(5.0, s["mm"]) + 0.12 * min(15.0, s["deg"]) for s in tests])
        return -sum(s["ok"] for s in tests), cost + abs(entry["volume_change"]) * 3

    valid = [r for r in options if r.get("wider", {}).get("ok") or r.get("narrower", {}).get("ok")]
    return min(valid, key=rank, default=None)


def _bake_rims(scene, contract, scores):
    records = []
    for names, options in zip(contract["grasps"], scores, strict=True):
        choice = _choose_rim(options)
        entry = dict(grasp=names, options=len(options), chosen=choice)
        if choice is not None:
            group = next(g for g in contract["groups"] if names[1] in g)
            data = _rim_state(scene, names, group, choice["anchor"])
            fit = _rim_fit(data, names, choice["params"]) if data else None
            if fit is None:
                raise ValueError("Geometry changed before baking")
            _write_rim(scene, names, data, fit[0])
        records.append(entry)
    return records


def _grip_phase(request, phase):
    root = request.parent
    scene = bpy.context.scene
    contract = json.loads(request.read_text())
    options = root / "options.json"
    if phase == "rim_screen":
        units = scene.unit_settings.scale_length
        plans = _rim_plans(scene, contract)
        options.write_text(json.dumps(_screen_rims(plans, units), allow_nan=False))
        return
    if phase == "screen":
        units = scene.unit_settings.scale_length
        plans = _grip_options(scene, contract, units)
        scores = _screen_grips(plans, units)
        options.write_text(json.dumps(scores, allow_nan=False))
    elif phase in {"bake", "rim_bake"}:
        apply = _bake_rims if phase == "rim_bake" else _move_links
        route = apply(scene, contract, json.loads(options.read_text()))
        (root / "route.json").write_text(json.dumps(route, allow_nan=False))
        dest = root / "result.blend"
        if dest.resolve() == Path(bpy.data.filepath).resolve():
            raise ValueError("Cannot overwrite parent")
        bpy.ops.wm.save_as_mainfile(filepath=str(dest.resolve()), compress=True, copy=True)
    else:
        raise ValueError("Unknown grip operation")


def _contact_view(scene, request):
    """Export the two evaluated surfaces only if their reported crossing recurs."""
    event = json.loads(request.read_text())
    frame = event["frame"]
    scene.frame_set(math.floor(frame), subframe=frame % 1)
    graph = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(graph)
    if camera.data.type not in {"PERSP", "ORTHO"} or scene.render.use_border:
        raise ValueError("No supported full-frame camera")
    a, b = [_Surface(scene.objects[name], graph) for name in event["pair"]]
    hits = a.tree().overlap(b.tree())
    if not hits or len(hits) > 100000:
        raise ValueError("No reproducible or bounded surface witness")
    render = scene.render
    w, h = render.resolution_x, render.resolution_y
    sx, sy = render.pixel_aspect_x, render.pixel_aspect_y
    pose = camera.matrix_world.normalized()
    projection = camera.calc_matrix_camera(graph, x=w, y=h, scale_x=sx, scale_y=sy)
    np.savez(
        request.parent / "pair.npz",
        a=a.xyz,
        fa=a.faces,
        b=b.xyz,
        fb=b.faces,
        hits=hits,
        camera=np.asarray(projection @ pose.inverted()),
        axes=np.asarray(pose)[:3, :3],
        aspect=w * sx / (h * sy),
    )


if __name__ == "__main__":
    cli = _parse_cli_args()
    request = cli.get("interaction-request")
    if cli.get("contact-request"):
        _contact_view(bpy.context.scene, Path(cli["contact-request"]))
    elif cli.get("pickup-request"):
        path = Path(cli["pickup-request"])
        result = _pickup_replay(bpy.context.scene, json.loads(path.read_text()))
        (path.parent / "pickup.json").write_text(json.dumps(result, allow_nan=False))
    elif cli.get("geometry-request"):
        _prepare_geometry(Path(cli["geometry-request"]))
    elif cli.get("grip-request"):
        _grip_phase(Path(cli["grip-request"]), cli.get("phase"))
    elif request:
        path = Path(request)
        data = json.loads(path.read_text())
        result = _replay(bpy.context.scene, out_dir=path.parent, **data)
        (path.parent / "interaction.json").write_text(json.dumps(result, allow_nan=False))
    else:
        run_check()
