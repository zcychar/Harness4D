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

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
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

        probe_frames = sorted(list({f_start, (f_start + f_end) // 2, f_end} | set(all_frames[:: max(1, len(all_frames) // 8)])))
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
                b1 = (min(p.x for p in c1), max(p.x for p in c1), min(p.y for p in c1), max(p.y for p in c1), min(p.z for p in c1), max(p.z for p in c1))
                b2 = (min(p.x for p in c2), max(p.x for p in c2), min(p.y for p in c2), max(p.y for p in c2), min(p.z for p in c2), max(p.z for p in c2))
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
                centroid = mathutils.Vector(((bbox[0] + bbox[1]) * 0.5, (bbox[2] + bbox[3]) * 0.5, (bbox[4] + bbox[5]) * 0.5))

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
                        if kind is not None and (best_kind is None or depth > best_depth or kind == "SOLID_CONTAINMENT"):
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
    for ev in sorted(pair_events.values(), key=lambda x: (-10.0 if x["kind"] == "SOLID_CONTAINMENT" else 0.0, -x["max_depth_m"])):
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
        {"pair": k, "intervals": _compress_frame_intervals(v)}
        for k, v in sorted(contact_frames_map.items())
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
        {
            f_i
            for ev in pair_events.values()
            if ev["kind"] == "SOLID_CONTAINMENT"
            for f_i in ev["frames"]
        }
    )
    moving_groups = [
        g
        for g, tr in group_trajectories.items()
        if len(tr) >= 2 and max(math.dist(tr[0], p) for p in tr[1:]) > 0.015
    ]

    payload = {
        "film_transparent": bool(scene.render.film_transparent),
        "projected": {g: [v.get(t, [None, None]) for t in all_frames] for g, v in projected.items()},
        "frame_range": [f_start, f_end],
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
            else ("needs_refinement" if (violation_rate > 0.10 or any(e["kind"] == "SOLID_CONTAINMENT" for e in exceptions)) else "clean")
        ),
    }
    (out_dir / "raw_check.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CHECK4D_OK " + json.dumps({"status": payload["status"], "violation_frame_rate": payload["violation_frame_rate"]}))


if __name__ == "__main__":
    run_check()
