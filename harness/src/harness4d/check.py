"""Host orchestrator for `check4d`: full-timeline physical, visual, and entity-lock audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .config import VerificationConfig, build_headless_blender_env, resolve_runtime_paths
from .entity_lock import evaluate_entity_lock_from_ref
from .foreground import SalientMaskFn, estimate_foreground_masks
from .observe import PALETTE_RGB, read_video_rgb_frames
from .ref4d_io import get_entity_track, list_entities


def _rgb_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB `(H, W, 3)` into CIE Lab float32 (`L*` in `[0, 100]`, `a*, b*` centered at 0)."""
    lab_cv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.stack([lab_cv[..., 0] * (100.0 / 255.0), lab_cv[..., 1] - 128.0, lab_cv[..., 2] - 128.0], axis=-1)


def compute_visual_and_contour_audit(
    raw_check: dict[str, Any],
    work_dir: Path,
    video_frames_rgb: np.ndarray | None,
    *,
    foreground_mode: str = "auto",
    salient_fn: SalientMaskFn | None = None,
    min_dl: float = 5.0,
    min_dc: float = 8.0,
) -> dict[str, Any]:
    """Audit foreground silhouette IoU, scale ratio, center shift, interior ΔE76, and
    background-relative silhouette boundary contrast (works on any background color/texture).
    """
    if video_frames_rgb is None or len(video_frames_rgb) == 0:
        return {}
    diag_frames: list[int] = raw_check.get("diagnostic_frames", [])
    n_vid = len(video_frames_rgb)
    f_start, f_end = raw_check.get("frame_range", [1, max(1, n_vid)])

    src_fg_all = estimate_foreground_masks(video_frames_rgb, mode=foreground_mode, salient_fn=salient_fn)

    ious: list[float] = []
    area_ratios: list[float] = []
    centroid_shifts: list[tuple[float, float]] = []
    discernible_rates: list[float] = []
    low_contrast_rates: list[float] = []
    color_deltas: list[float] = []

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)

    for df in diag_frames[:4]:
        cam_png = work_dir / f"cam_f{df:04d}.png"
        if not cam_png.is_file():
            continue
        rgba = np.asarray(Image.open(cam_png).convert("RGBA"), dtype=np.float32)
        h, w = rgba.shape[:2]
        ratio = float(df - f_start) / float(max(1, f_end - f_start))
        v_idx = int(np.clip(round(ratio * (n_vid - 1)), 0, n_vid - 1))

        src_rgb = cv2.resize(video_frames_rgb[v_idx], (w, h), interpolation=cv2.INTER_AREA)
        src_fg = cv2.resize(src_fg_all[v_idx].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ren_alpha = rgba[..., 3] / 255.0
        ren_fg = ren_alpha > 0.15

        src_area = int(np.sum(src_fg))
        ren_area = int(np.sum(ren_fg))
        if src_area >= 30:
            inter = int(np.sum(src_fg & ren_fg))
            union = int(np.sum(src_fg | ren_fg))
            ious.append(float(inter) / float(max(1, union)))
            area_ratios.append(float(ren_area) / float(src_area))
            if ren_area >= 20:
                sy, sx = np.where(src_fg)
                ry, rx = np.where(ren_fg)
                centroid_shifts.append(
                    (
                        (float(np.mean(rx)) - float(np.mean(sx))) / float(w),
                        (float(np.mean(ry)) - float(np.mean(sy))) / float(h),
                    )
                )

        # Prefer the opaque scene render when available; otherwise composite onto the source frame's pixels.
        cam_rgb_png = work_dir / f"cam_rgb_f{df:04d}.png"
        if cam_rgb_png.is_file():
            comp_rgb = np.asarray(
                Image.open(cam_rgb_png).convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8
            )
        else:
            comp_rgb = np.clip(
                rgba[..., :3] * ren_alpha[..., None] + src_rgb.astype(np.float32) * (1.0 - ren_alpha[..., None]), 0, 255
            ).astype(np.uint8)

        lab_ren = _rgb_to_cie_lab(comp_rgb)
        lab_fg = _rgb_to_cie_lab(np.clip(rgba[..., :3], 0, 255).astype(np.uint8))
        lab_src = _rgb_to_cie_lab(src_rgb)

        if ren_area >= 40:
            inner_ring = (ren_fg.astype(np.uint8) - cv2.erode(ren_fg.astype(np.uint8), k3)) > 0
            outer_ring = (cv2.dilate(ren_fg.astype(np.uint8), k5) - ren_fg.astype(np.uint8)) > 0
            if int(np.sum(inner_ring)) >= 12 and int(np.sum(outer_ring)) >= 12:
                out_blurred = np.stack(
                    [
                        cv2.GaussianBlur(
                            np.where(ren_fg, float(np.median(lab_ren[outer_ring, ch])), lab_ren[..., ch]),
                            (7, 7),
                            0,
                        )
                        for ch in range(3)
                    ],
                    axis=-1,
                )
                dl_boundary = np.abs(lab_ren[inner_ring, 0] - out_blurred[inner_ring, 0])
                dc_boundary = np.hypot(
                    lab_ren[inner_ring, 1] - out_blurred[inner_ring, 1],
                    lab_ren[inner_ring, 2] - out_blurred[inner_ring, 2],
                )
                discernible = (dl_boundary >= min_dl) | (dc_boundary >= min_dc)
                discernible_rates.append(float(np.mean(discernible)))
                low_contrast_rates.append(float(np.mean(~discernible)))

            er_ren = cv2.erode(ren_fg.astype(np.uint8), k5) > 0
            ov_int = er_ren & src_fg
            if int(np.sum(ov_int)) >= 24:
                delta_e = np.linalg.norm(lab_fg[ov_int] - lab_src[ov_int], axis=-1)
                color_deltas.append(float(np.median(delta_e)))

    mean_dx = float(np.mean([c[0] for c in centroid_shifts])) if centroid_shifts else 0.0
    mean_dy = float(np.mean([c[1] for c in centroid_shifts])) if centroid_shifts else 0.0
    return {
        "fg_silhouette_iou": round(float(np.mean(ious)), 4) if ious else None,
        "fg_area_ratio": round(float(np.mean(area_ratios)), 4) if area_ratios else None,
        "fg_centroid_shift_xy": [round(mean_dx, 4), round(mean_dy, 4)],
        "contour_discernible_rate": round(float(np.mean(discernible_rates)), 4) if discernible_rates else None,
        "low_contrast_boundary_rate": round(float(np.mean(low_contrast_rates)), 4) if low_contrast_rates else None,
        "interior_color_delta_e": round(float(np.median(color_deltas)), 2) if color_deltas else None,
    }


def world_to_ortho_pixel(
    val_h: float,
    val_v: float,
    center_h: float,
    center_v: float,
    ortho_scale: float,
    res_px: int,
) -> tuple[int, int]:
    """Project world coordinates onto Blender's square `ORTHO` camera raster."""
    scale = max(float(ortho_scale), 1e-4)
    u = ((float(val_h) - float(center_h)) / scale + 0.5) * float(res_px)
    v = (0.5 - (float(val_v) - float(center_v)) / scale) * float(res_px)
    return int(round(u)), int(round(v))


def _load_ref_tracks_and_bounds(
    ref_dir: Path | None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[float]] | None]:
    if ref_dir is None or not (ref_dir / "scene_ref.json").is_file():
        return {}, None
    tracks: dict[str, dict[str, np.ndarray]] = {}
    mins = [999.0, 999.0, 999.0]
    maxs = [-999.0, -999.0, -999.0]
    for name in list_entities(ref_dir):
        try:
            tr = get_entity_track(name, ref_dir=ref_dir)
        except Exception:
            continue
        tracks[name] = tr
        cent = tr.get("centroid_3d")
        vis = tr.get("visible")
        if cent is not None and vis is not None and np.any(vis):
            pts = cent[vis.astype(bool)]
            pts = pts[np.all(np.isfinite(pts), axis=-1)]
            if len(pts):
                for i in range(3):
                    mins[i] = min(mins[i], float(np.min(pts[:, i])))
                    maxs[i] = max(maxs[i], float(np.max(pts[:, i])))
    bounds = {"min": mins, "max": maxs} if mins[0] <= maxs[0] else None
    return tracks, bounds


def compose_review_4d_sheet(
    raw_check: dict[str, Any],
    work_dir: Path,
    out_jpg: Path,
    *,
    video_frames_rgb: np.ndarray | None = None,
    ref_tracks: dict[str, dict[str, np.ndarray]] | None = None,
) -> Path:
    """Compose a 2-row diagnostic review image (camera contour overlays + ortho Plan/Side tracks)."""
    diag_frames: list[int] = raw_check.get("diagnostic_frames", [])
    n_vid = len(video_frames_rgb) if video_frames_rgb is not None else 0
    f_start, f_end = raw_check.get("frame_range", [1, max(1, n_vid)])
    ortho_meta = raw_check.get(
        "ortho_projection", {"center_xyz": [0.0, 0.0, 0.15], "ortho_scale": 1.2, "resolution_px": 360}
    )
    cx, cy, cz = ortho_meta["center_xyz"]
    o_scale = float(ortho_meta["ortho_scale"])
    o_res = int(ortho_meta["resolution_px"])

    top_panels: list[Image.Image] = []
    cell_w, cell_h = 320, 240
    for df in diag_frames[:4]:
        cam_png = work_dir / f"cam_f{df:04d}.png"
        if cam_png.is_file():
            rgba = np.asarray(Image.open(cam_png).convert("RGBA"), dtype=np.float32)
            cell_h, cell_w = rgba.shape[:2]
        else:
            rgba = np.zeros((cell_h, cell_w, 4), dtype=np.float32)

        if video_frames_rgb is not None and n_vid > 0:
            ratio = float(df - f_start) / float(max(1, f_end - f_start))
            v_idx = int(np.clip(round(ratio * (n_vid - 1)), 0, n_vid - 1))
            src_rgb = cv2.resize(video_frames_rgb[v_idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
        else:
            v_idx = df - f_start
            src_rgb = np.full((cell_h, cell_w, 3), 235.0, dtype=np.float32)

        alpha = (rgba[..., 3:4] / 255.0) * 0.58
        blended = np.clip(src_rgb * (1.0 - alpha) + rgba[..., :3] * alpha, 0, 255).astype(np.uint8)
        fg_mask = (rgba[..., 3] > 20).astype(np.uint8)
        if np.any(fg_mask):
            cnts, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(blended, cnts, -1, (0, 240, 255), 2)

        pil_cell = Image.fromarray(blended)
        dc = ImageDraw.Draw(pil_cell)
        dc.rectangle([4, 4, 205, 24], fill=(15, 15, 15))
        dc.text((8, 7), f"Blend f={df} | Video f={v_idx}", fill=(0, 240, 255))
        top_panels.append(pil_cell)

    if not top_panels:
        top_panels.append(Image.new("RGB", (cell_w, cell_h), (235, 235, 235)))

    row1_w = cell_w * len(top_panels)
    bottom_size = max(o_res, row1_w // 2)
    total_w = max(row1_w, bottom_size * 2)
    sheet = Image.new("RGB", (total_w, cell_h + bottom_size), (28, 30, 34))
    for idx, panel in enumerate(top_panels):
        sheet.paste(panel, ((total_w - row1_w) // 2 + idx * cell_w, 0))

    def _build_ortho(img_name: str, title: str, is_plan: bool) -> Image.Image:
        p_file = work_dir / img_name
        if p_file.is_file():
            base = Image.open(p_file).convert("RGB").resize((bottom_size, bottom_size), Image.Resampling.BILINEAR)
        else:
            base = Image.new("RGB", (bottom_size, bottom_size), (240, 242, 245))
        draw = ImageDraw.Draw(base)
        c_v = cy if is_plan else cz
        ax_v = 1 if is_plan else 2

        if not is_plan:
            _, py_z0 = world_to_ortho_pixel(cx, 0.0, cx, cz, o_scale, bottom_size)
            if 0 <= py_z0 < bottom_size:
                draw.line([(12, py_z0), (bottom_size - 12, py_z0)], fill=(150, 150, 150), width=1)
                draw.text((16, py_z0 + 2), "z=0", fill=(110, 110, 110))

        if ref_tracks:
            for r_idx, (r_name, r_tr) in enumerate(ref_tracks.items()):
                col = PALETTE_RGB[r_idx % len(PALETTE_RGB)]
                cent = r_tr.get("centroid_3d")
                vis = r_tr.get("visible")
                if cent is None or vis is None or not np.any(vis):
                    continue
                pts_px = [
                    world_to_ortho_pixel(float(cent[fi, 0]), float(cent[fi, ax_v]), cx, c_v, o_scale, bottom_size)
                    for fi in np.where(vis.astype(bool))[0]
                    if np.all(np.isfinite(cent[fi]))
                ]
                for k in range(len(pts_px) - 1):
                    mid = ((pts_px[k][0] + pts_px[k + 1][0]) // 2, (pts_px[k][1] + pts_px[k + 1][1]) // 2)
                    draw.line([pts_px[k], mid], fill=col, width=2)
                if pts_px:
                    draw.text((pts_px[0][0] + 5, pts_px[0][1] - 12), f"ref:{r_name}", fill=col)

        for g_idx, (g_name, g_pts) in enumerate(sorted(raw_check.get("group_trajectories", {}).items())):
            if not g_pts:
                continue
            col = PALETTE_RGB[(g_idx + 2) % len(PALETTE_RGB)]
            px_list = [
                world_to_ortho_pixel(float(pt[0]), float(pt[ax_v]), cx, c_v, o_scale, bottom_size) for pt in g_pts
            ]
            if len(px_list) >= 2:
                draw.line(px_list, fill=col, width=3)
            p0, p1 = px_list[0], px_list[-1]
            draw.ellipse([p0[0] - 4, p0[1] - 4, p0[0] + 4, p0[1] + 4], outline=(255, 255, 255), fill=col, width=1)
            draw.rectangle([p1[0] - 4, p1[1] - 4, p1[0] + 4, p1[1] + 4], outline=(255, 255, 255), fill=col, width=1)
            draw.text((p0[0] + 6, p0[1] + 2), g_name, fill=(255, 255, 255))

        for exc in raw_check.get("exceptions", [])[:6]:
            pxyz = exc.get("peak_xyz")
            if pxyz and len(pxyz) == 3:
                ex_u, ex_v = world_to_ortho_pixel(float(pxyz[0]), float(pxyz[ax_v]), cx, c_v, o_scale, bottom_size)
                draw.ellipse([ex_u - 9, ex_v - 9, ex_u + 9, ex_v + 9], outline=(255, 45, 45), width=3)
                draw.text((ex_u + 11, ex_v - 7), f"! f={exc['peak_frame']}", fill=(255, 60, 60))

        draw.rectangle([6, 6, min(bottom_size - 6, 360), 28], fill=(18, 18, 20))
        draw.text((10, 9), title, fill=(245, 245, 245))
        return base

    x_b = (total_w - bottom_size * 2) // 2
    sheet.paste(_build_ortho("ortho_plan.png", "ORTHO TOP (+Z: XY) [solid=blend, dash=ref]", True), (x_b, cell_h))
    sheet.paste(
        _build_ortho("ortho_side.png", "ORTHO SIDE (-Y: XZ) [red ring=violation]", False), (x_b + bottom_size, cell_h)
    )

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=88)
    return out_jpg


def group_coverage(groups, replay, sampled_frames, *, source):
    """Filter *the same* surface events by grouping and clock. Do not infer solid volume."""
    owners = {name: group for group, members in groups.items() for name in members}
    result = dict(source=source, hierarchy_groups=len(groups))
    if replay is None:
        return dict(result, replay_groups=0, reason="No independent assembly replay")
    names = {a for g in replay["actor_groups"] for a in g}
    result.update(
        replay_groups=len(replay["actor_groups"]),
        unassigned=sorted(owners.keys() - names),
        additional=sorted(names - owners.keys()),
    )
    div = replay["substeps"]
    if replay.get("custom_clock"):
        return dict(result, reason="Re-timed replay cannot be compared at the original frame indices")
    count = replay["samples"]
    rows = {}
    hidden = set()
    for tick, pairs in replay["events"]:
        if not pairs:
            continue
        if not 0 <= tick < count:
            raise ValueError("Interaction outside the sampled clock")
        cross, same = rows.get(tick, (False, False))
        for a, b in pairs:
            if a not in owners or b not in owners:
                continue
            if owners[a] != owners[b]:
                cross = True
            else:
                same = True
                hidden.add(tuple(sorted((a, b))))
        rows[tick] = cross, same

    def summarize(indices):
        selected = [r for tick, r in rows.items() if tick in indices]
        return dict(
            evaluated=len(indices),
            crossings=len(selected),
            across_groups=sum(a for a, _ in selected),
            same_group_only=sum(not a and b for a, b in selected),
            unmatched_only=sum(not a and not b for a, b in selected),
        )

    result.update(
        same_group_pairs=[list(p) for p in sorted(hidden)],
        native=summarize(range(0, count, div)),
        sampled=summarize(range(count)),
    )
    if sampled_frames is not None:
        ticks = {(f - replay["start"]) * div for f in sampled_frames}
        if len(ticks) != len(sampled_frames) or any(t not in range(0, count, div) for t in ticks):
            raise ValueError("Inconsistent frame grids")
        result["matched"] = summarize(ticks)
    return result


def format_check4d_report_md(raw_check: dict[str, Any], blend_sha256: str) -> str:
    """Format a compact diagnostic Markdown summary for the coding agent."""
    groups = raw_check.get("entity_groups", {})
    lines = [
        f"# 4D Physical & Visual Inspection Report (`status: {raw_check.get('status')}`)",
        "",
        f"- **Candidate `.blend` SHA-256**: `{blend_sha256[:16]}` | **Timeline**: `{raw_check.get('frame_range')}` (`{raw_check.get('num_frames')}` frames)",
        f"- **Camera Present**: `{raw_check.get('has_camera')}` | **Opaque RGB World**: `{not bool(raw_check.get('film_transparent'))}` | **Moving Groups**: `{raw_check.get('moving_groups')}`",
        f"- **Entity Groups**: `{ {k: len(v) for k, v in groups.items()} }` (Support: `{raw_check.get('support_objects')}`)",
        f"- **Legacy violation rate**: `{raw_check.get('violation_frame_rate', 0.0) * 100.0:.1f}%` on the sampled frames. This includes support and depth rules.",
        "",
    ]

    if coverage := raw_check.get("group_coverage"):
        lines.append(
            f"- Assembly groups ({coverage['source']}): {coverage['replay_groups']}. "
            f"Original hierarchy groups: {coverage['hierarchy_groups']}."
        )
        if coverage.get("reason"):
            lines.append(f"- {coverage['reason']}. A zero rate alone cannot establish clearance.")
        if coverage.get("unassigned"):
            lines.append(f"- Meshes outside the replay: {coverage['unassigned'][:8]}. Check their roles.")
        if matched := coverage.get("matched"):
            lines.append(
                f"- Same {matched['evaluated']} frames, surface tests only: {matched['crossings']} instants "
                f"with crossings, {matched['across_groups']} across hierarchy groups, "
                f"{matched['same_group_only']} within groups only, {matched['unmatched_only']} unmatched. "
                "Touching can trigger a surface test."
            )
            if coverage["same_group_pairs"]:
                lines.append(
                    f"- Interacting meshes grouped together: {coverage['same_group_pairs'][:4]}. "
                    "Check the roles even when their relative pose is constant."
                )
        if coverage["source"] == "hierarchy":
            lines.append(
                "- Roles inferred from hierarchy. Declare independent assemblies and opposed grips explicitly."
            )
    info = raw_check.get("interaction")
    if info:
        lines.extend(
            [
                "## Subframe and grip checks",
                f"- Crossings: {info['crossings']}/{info['samples']} sampled instants, {info['substeps']} subdivisions per interval. This is a sampled surface test.",
                f"- Both pads near without crossing: {info['paired']}/{info['expected']} moving samples. Unknown windows: {info['unobserved']}.",
                f"- Moving payload follows under jaw-only drive: {info['followed']}/{len(info['probes'])} (unsupported trials are unresolved)."
                if info["probes"]
                else "- No moving grasp verified. Do not infer grasp success.",
                f"- Gravity hold (isolated, assumed friction): {info['held']}/{len(info['probes'])}. Probe details: {info['probes'][:4]}",
                f"- First crossings [tick, pairs] at frame {info['start']} + tick/{info['substeps']}: {info['first_events']}",
                "Repair pad clearance and timing before accepting motion driven by animation.",
            ]
        )
        if plane := info.get("floor_sweep"):
            lines.append(
                f"- Declared support Z = {plane['z']}. Below by more than {plane['limit_mm']} mm "
                f"at {plane['below']}/{plane['samples']} sampled instants, over 1 mm at {plane['deep']} instants. "
                "The support plane is a supplied assumption, separate from scene geometry."
            )
            for name, item in sorted(plane["actors"].items(), key=lambda x: x[1]["min_mm"])[:5]:
                if item["below"]:
                    frame = info["start"] + item["minimum_tick"] / info["substeps"]
                    lines.append(f"- {name}, lowest clearance {item['min_mm']:.3f} mm at frame {frame:.3f}.")
        if motion := info.get("frozen_motion"):
            for name, reason in motion.get("unmatched", {}).items():
                lines.append(
                    f"- Cannot compare the original motion of `{name}`. Mesh topology changed or was unstable "
                    f"({reason['parent_vertices']} to {reason['candidate_vertices']} vertices). "
                    "Retain its requested intervals as unmeasured. Restore the reference mesh or verify "
                    "independent material points before accepting this motion."
                )
            lines.append(
                f"- Frozen payload motion compared with {motion['parent_sha256']}. "
                f"World and relative displacement limit {motion['limit_mm']:.3f} mm. "
                f"Animation within budget: {motion.get('animation_passed', motion['passed'])}. "
                f"Combined motion check: {motion['passed']}."
            )
            for key, track in motion["tracks"].items():
                lines.append(
                    f"- {key}: peak world offset {track['world_peak_mm']:.3f} mm, "
                    f"peak displacement change {track['relative_peak_mm']:.3f} mm at "
                    f"frame {track['relative_peak_frame']:.3f}, RMS change {track['relative_rms_mm']:.3f} mm."
                )
            for driver, trial in motion.get("replays", {}).items():
                lines.append(
                    f"- Free load under {driver} drive against the frozen animation, "
                    f"{trial['within']}/{trial['evaluated']} measured segments within budget. "
                    f"Coverage: {trial['evaluated']}/{trial.get('requested', trial['evaluated'])} requested segments. "
                    f"Only common instants at {trial['shared_hz']:g} Hz are compared."
                )
                if trial.get("missing") or trial.get("unobserved"):
                    lines.append(
                        f"- Missing (grasp, interval) measurements: {trial['missing'][:8]}. "
                        f"Unobserved grasps: {trial['unobserved'][:8]}. Partial evidence cannot certify the motion."
                    )
                for row in trial["segments"][:8]:
                    lines.append(
                        f"  - {row['actor']} at frames {row['span']}. Peak world error "
                        f"{row['world_peak_mm']:.3f} mm, displacement error {row['relative_peak_mm']:.3f} mm "
                        f"at frame {row['relative_peak_frame']:.3f}, tracking error against the edited "
                        f"target {row['tracking_peak_mm']:.3f} mm."
                    )
        owners = {name: key for key, names in groups.items() for name in names}
        for item in info.get("pair_history", [])[:5]:
            a, b = item["pair"]
            same = a in owners and owners[a] == owners.get(b)
            warning = " Grouped together in the legacy check. Inspect this attachment." if same else ""
            lines.append(
                f"- Surface crossing `{a}` / `{b}` on {item['native']} native frames, "
                f"{item['samples']} samples. Longest uninterrupted run {item['longest_frames']}.{warning}"
            )
        review = info.get("review_times", {})
        if review.get("suggestions") or review.get("between"):
            lines.append(
                "- Inspect these additional times for pair crossings outside the standard review samples. "
                "Confirm the contact in multiple views. Surface alarms alone do not establish penetration depth."
            )
            for event in review["suggestions"]:
                lines.append(f"  - Frame {event['frame']} with mesh pairs {event['pairs'][:5]}.")
            for event in review["between"]:
                lines.append(f"  - Between frames only, inspect {event['frame']:.4f} with {event['pair']}.")
        view = info.get("contact_view")
        if view:
            lines.append(
                f"- Four-view recheck at frame {view['frame']:.4f}, A `{view['pair'][0]}`, B `{view['pair'][1]}`. "
                + (
                    "Purple marks projected overlap only. Red segments follow intersecting surfaces. "
                    "Use the side and rear views to localize the contact before editing the path."
                    if view["available"]
                    else "Recheck unavailable. Inspect the original scene before editing."
                )
            )
        sweep = info.get("swept")
        if sweep:
            lines.append(
                f"- Continuous check (linear between samples): {sweep['flagged']}/{sweep['intervals']} intervals flagged, {len(sweep['extra_intervals'])} between clear endpoints, {len(sweep['unknown'])} with changed topology (unknown)."
            )
        else:
            lines.append("- No continuous sweep backend. Sampled results only.")
        rotation = info.get("rotation")
        if rotation:
            if rotation.get("unknown"):
                lines.append(f"- Rotation model unavailable: {rotation['unknown']}.")
            else:
                lines.append(
                    f"- Co-rotating model on native endpoints: {rotation['flagged']}/{rotation['intervals']} flagged intervals. "
                    f"Degenerate faces omitted: {rotation['partial']}. First witnesses or unresolved intervals: "
                    f"{rotation['alerts'][:3]}. Times are offsets from frame {info['start']}. "
                    "This checks a proposed interpolation only. Inspect Blender subframes independently."
                )
        if info.get("invalid_links"):
            lines.append(f"- Internal links unresolved after topology changes: {info['invalid_links'][:5]}.")
        for pair in info.get("pad_intersections", []):
            a, b = pair["pair"]
            if pair["ticks"]:
                lines.append(
                    f"- Declared opposing pads `{a}` and `{b}` intersect at {len(pair['ticks'])}/{info['samples']} "
                    f"sampled instants within their own assembly. First ticks: {pair['ticks'][:5]}. "
                    "Check the opening limit before interpreting bilateral proximity."
                )
        shown = set()
        for item in info.get("link_checks", []):
            tool, inside = item["tool"], item["internal"]
            if not inside["crossing"] and not item["shared_islands"]:
                continue
            shown.add(tool)
            lines.append(
                f"- Between links of `{tool}`: {inside['crossing']}/{inside['observed']} native frames "
                f"with intersecting surfaces. Windows: {inside['windows'][:4]}. "
                f"Vertex seeds: {item['link_vertices']}. Opening range {item['aperture_range_mm']:.3f} mm."
            )
            for part in item["shared_islands"][:3]:
                lines.append(
                    f"  - In this same mesh, the island containing vertex {part['vertex']} "
                    f"({part['vertices']} vertices) intersects both links in "
                    f"{part['crossing']}/{inside['observed']} frames. Inspect {part['windows'][:3]}. "
                    "Check for an intended mount or a payload accidentally fused to the tool. "
                    "Separate independent bodies before measuring a grasp."
                )
        for item in info.get("linked_surfaces", [])[:5]:
            tool = item["tool"]
            inside = item.get("internal")
            if inside and tool not in shown:
                lines.append(
                    f"- Between links of `{tool}`: {inside['crossing']}/{inside['observed']} native frames "
                    f"with intersecting surfaces. Windows: {inside['windows'][:4]}. "
                    "Reported separately from crossings between objects."
                )
                shown.add(tool)
            lines.append(
                f"- Possible link pair inside one mesh `{item['tool']}` near `{item['target']}`: "
                f"{item['bilateral_near']}/{item['observed']} near on both sides without surface crossing, "
                f"{item['crossing']} crossing frames, opening range {item['aperture_range_mm']:.3f} mm. "
                f"Inspect frames {item['windows'][:3]}. If this is a grip, separate the links and declare their roles. "
                "This candidate does not count as a verified grasp."
            )
        pickup = info.get("pickup")
        if pickup:
            lines += [
                "### Free motion from support",
                f"- Full environment at {pickup['rate']} Hz. Only the payload is dynamic. "
                f"Testable segments: {pickup['evaluated']}/{pickup['total']}. "
                f"Within pose and overlap limits: {pickup['transfers']}. Open, seated before lift and transported: "
                f"{pickup['seated']}/{pickup['open_trials']} initially separated segments.",
                f"- Also maintained bilateral proximity at the target height peak and for at least 90% of carrying samples: "
                f"{pickup.get('sustained_transfers', 0)}/{pickup.get('continuity_evaluated', 0)} measured transfers. "
                f"Of these, {pickup.get('sustained_pickups', 0)} showed closure before lift.",
                "- A fixed or pre-closed tool does not demonstrate pickup. Proximity is not force. "
                "Unknown geometry cannot certify a transfer.",
            ]
            for r in pickup["segments"][:8]:
                lines.append(
                    f"- Grip {r['grasp']}, frames {r['span']}, {r['result']}. "
                    f"Peak drift (mm): {r.get('drift_mm')}. Paired while carrying: {r.get('paired')}. "
                    f"Above-limit samples [hits, total]: {r.get('overlap')}. Worst obstacle: {r.get('obstacle')}."
                )
                for side in r.get("interruptions", []):
                    if not side["missed"]:
                        continue
                    event = side["at_peak"] or side["longest"]
                    lines.append(
                        f"  {side['actor']} missed the contact test at {side['missed']} carrying samples. "
                        f"Inspect replay steps {event['steps']} at {pickup['rate']} Hz"
                        + (f" (scene frames {event['frames']})" if "frames" in event else "")
                        + (", including the target height peak." if side["at_peak"] else ".")
                    )
                gaps = r.get("clearance_evidence")
                if gaps and (gaps["separated"] or gaps["overlap"]):
                    lines.append(
                        f"  During transport, above-volume-limit samples: {gaps['overlap']}. "
                        f"Separated without excess overlap: {gaps['separated']}, "
                        f"including {gaps['near_limit']} within 0.04 mm of the gap threshold. "
                        f"At target peak: {gaps['peak_state']}. "
                        "Check collision margins for borderline gaps. Inspect overlap before tightening either side."
                    )
                fixed = r.get("material_drift") or {}
                if fixed.get("status") == "tracked":
                    lines.append(
                        f"  Fixed-point tangential displacement {fixed['peak_tangent_mm']:.3f} mm. "
                        f"Missing proximity per side {[side['missed'] for side in fixed['sides']]}. "
                        "A fixed point is not a force measurement."
                    )
            if pickup["limit_mm3"] is None:
                lines.append("Install manifold3d for sampled solid checks. All measured poses remain uncertified.")
            else:
                lines.append(f"Volume limit per pair: {pickup['limit_mm3']} mm³. See pickup/pickup.json for details.")
            if pickup["blocked"]:
                lines.append(
                    "Inspect the closing stroke, the opposing surfaces and the support before accepting this action."
                )
        mount = info.get("mounted")
        if mount and mount["eligible"]:
            lines.extend(
                [
                    "### Supplemental drive test",
                    f"- Both fingers are dynamic. Moving mounts actuate the fingers only. "
                    f"Tracked load with bilateral proximity and sampled volume checks: {mount['controlled']}/{mount['eligible']}. "
                    f"Finger animation tracking: {mount['direct']}/{mount['eligible']}.",
                    "- Use these results to diagnose actuation. They do not override direct replay or the continuous sweep.",
                ]
            )
            for r in mount["segments"][:8]:
                lines.append(
                    f"- Grip {r['grasp']} frames {r['span']}. Peak load error {r['drift_mm']:.3f} mm, "
                    f"finger error {r['finger_error_mm']:.3f} mm, drive error {r['drive_error_mm']:.5f} mm. "
                    f"Volume limit exceeded on {r['above']}/{r['samples']} observations. "
                    f"Full geometric coverage: {r['complete']}."
                )
                tracked = r.get("material_drift") or {}
                if tracked.get("status") == "tracked":
                    lines.append(
                        f"  Fixed pad point in load coordinates, largest tangential shift "
                        f"{tracked['peak_tangent_mm']:.3f} mm. Initial normal opposition "
                        f"{tracked['initial_opposition']:.3f}. Inspect loss of seating separately."
                    )
                elif tracked:
                    lines.append(f"  Fixed pad point was not established ({tracked['status']}).")
    excs = raw_check.get("exceptions", [])
    if excs:
        lines.append("## Physical Exceptions (Top 6)")
        for ex in excs[:6]:
            kind = ex["kind"]
            pair_str = f"{ex['pair'][0]} <-> {ex['pair'][1]}"
            hint = ""
            if kind == "SOLID_CONTAINMENT":
                hint = " -> Enclosing mesh is a closed solid; model an open/hollow cavity."
            elif kind == "ARTICULATED_SELF_PENETRATION":
                hint = " -> Moving sub-part intersects its assembly; verify pivot and rotation direction."
            lines.append(
                f"- **{kind}**: `{pair_str}` at frames `{ex['intervals']}` "
                f"(peak frame `{ex['peak_frame']}`, depth `{ex['max_depth_m']:.3f}m`, xyz `{ex['peak_xyz']}`){hint}"
            )
        lines.append("")
    else:
        lines.append("## Grouped sampled check: no exceptions detected\n")

    lock_res = raw_check.get("entity_lock")
    if lock_res:
        state = "PASS" if lock_res.get("passed") else "FAIL"
        lines.append(f"## Source-View Entity Lock: `{state}`")
        lines.append(
            f"- **Tracked Source Movers**: `{lock_res.get('source_movers')}` | "
            f"**Candidate Groups**: `{lock_res.get('group_count')}` | "
            f"**Missing**: `{lock_res.get('missing')}`"
        )
        lines.append("")

    kin = raw_check.get("kinematic_anomalies", [])
    vols = raw_check.get("volume_anomalies", [])
    if kin or vols:
        lines.append("## Kinematic & Volume Warnings")
        for item in kin[:4]:
            lines.append(f"- **{item['kind']}** on `{item['group']}` at frame `{item['frame']}`: `{item}`")
        for item in vols[:4]:
            lines.append(
                f"- **VOLUME_DRIFT** on `{item['group']}`: ratio range `[{item['min_volume_ratio']}, {item['max_volume_ratio']}]`"
            )
        lines.append("")

    contacts = raw_check.get("contact_schedule", [])
    if contacts:
        lines.append("## Observed Surface Contact Schedule (`gap <= 8mm`)")
        for ct in contacts[:6]:
            lines.append(f"- `{ct['pair']}` in contact at frames `{ct['intervals']}`")
        lines.append("")

    vis = raw_check.get("visual_audit") or {}
    if vis:
        lines.append("## Source-Camera Framing & Boundary Contrast Audit")
        lines.append(
            f"- **Foreground Silhouette IoU**: `{vis.get('fg_silhouette_iou')}` | "
            f"**Area Ratio**: `{vis.get('fg_area_ratio')}` | "
            f"**Center Shift `(dx, dy)`**: `{vis.get('fg_centroid_shift_xy')}`"
        )
        lines.append(
            f"- **Contour Discernible Rate**: `{vis.get('contour_discernible_rate')}` | "
            f"**Low-Contrast Boundary Rate**: `{vis.get('low_contrast_boundary_rate')}` | "
            f"**Interior Color ΔE76**: `{vis.get('interior_color_delta_e')}`"
        )
    for warning in raw_check.get("visual_warnings", []):
        lines.append(f"- **WARNING**: {warning}")
    if vis or raw_check.get("visual_warnings"):
        lines.append("")

    lines.append(
        "> Inspect `review_4d_sheet.jpg`: Row 1 overlays rendered contours (cyan) on source RGB; "
        "Row 2 plots orthographic Top (XY) and Side (XZ) trajectories."
    )
    return "\n".join(lines) + "\n"


def run_check4d(
    blend_path: str | Path,
    out_dir: str | Path,
    *,
    video_path: str | Path | None = None,
    ref_dir: str | Path | None = None,
    blender_bin: str | None = None,
    config: VerificationConfig | None = None,
    foreground_mode: str = "auto",
    no_render: bool | None = None,
    audit_visual: bool | None = None,
    interaction_contract: dict[str, Any] | None = None,
    interaction_substeps: int = 4,
    rotation_audit: bool = False,
    motion_reference: dict[str, Any] | None = None,
    motion_budget_mm: float | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Audit a scene. Optionally limit payload edits against a trusted interaction replay.

    Supply the original run_interaction_pass result and an explicit distance budget
    together. Both animated edits and recorded free motion are compared to this
    external reference. Reuse the reference's grasp windows when comparing edits.
    """
    if (motion_reference is None) != (motion_budget_mm is None):
        raise ValueError("Supply both the frozen motion and a distance budget")
    vcfg = config or VerificationConfig()
    b_path = Path(blend_path)
    if not b_path.is_file():
        raise FileNotFoundError(f"Blend file not found: {b_path}")

    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_runtime_paths(blender_bin)
    env = build_headless_blender_env(paths.blender_bin)

    effective_no_render = vcfg.no_render if no_render is None else no_render
    effective_audit_visual = vcfg.audit_visual if audit_visual is None else audit_visual
    effective_timeout = vcfg.timeout_s if timeout is None else timeout

    blend_sha = hashlib.sha256(b_path.read_bytes()).hexdigest()
    r_dir = Path(ref_dir) if ref_dir else None
    ref_tracks, ref_bounds = _load_ref_tracks_and_bounds(r_dir)

    video_frames = None
    cam_w, cam_h = 320, 240
    if video_path and Path(video_path).is_file() and not effective_no_render:
        video_frames, _, (orig_w, orig_h) = read_video_rgb_frames(Path(video_path), max_side=480)
        cam_w = 320
        cam_h = max(180, int(round(320.0 * float(orig_h) / float(max(1, orig_w)) / 4.0)) * 4)

    script_path = Path(__file__).resolve().parent / "blender_audit.py"
    cmd = [
        paths.blender_bin,
        "--background",
        "-noaudio",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "2",
        str(b_path),
        "--python",
        str(script_path),
        "--",
        "--out-dir",
        str(o_dir),
        "--resolution",
        str(vcfg.resolution_px),
        "--max-eval-frames",
        str(vcfg.max_eval_frames),
        "--penetration-threshold",
        str(vcfg.penetration_threshold_m),
        "--check-containment",
        "1" if vcfg.check_solid_containment else "0",
        "--support-tokens",
        json.dumps(list(vcfg.support_name_tokens)),
        "--cam-w",
        str(cam_w),
        "--cam-h",
        str(cam_h),
        "--no-render",
        "1" if effective_no_render else "0",
    ]
    if ref_bounds is not None:
        cmd.extend(["--ref-bounds", json.dumps(ref_bounds)])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=effective_timeout, check=False)
    raw_file = o_dir / "raw_check.json"
    if proc.returncode or not raw_file.is_file():
        raise RuntimeError(
            f"blender_audit failed (exit {proc.returncode}).\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )

    raw_check = json.loads(raw_file.read_text(encoding="utf-8"))
    raw_check["blend_sha256"] = blend_sha

    warnings: list[str] = []
    if vcfg.require_opaque_rgb_world and raw_check.get("film_transparent"):
        warnings.append(
            "`TRANSPARENT_WORLD_BACKGROUND`: `scene.render.film_transparent` is `True`. "
            "Set `film_transparent = False` and match the world background to the source video modality."
        )
        if raw_check.get("status") == "clean":
            raw_check["status"] = "needs_refinement"

    if vcfg.enable_entity_lock and r_dir is not None and (r_dir / "scene_ref.json").is_file():
        projected = raw_check.get("projected") or {}
        if projected or raw_check.get("has_camera"):
            lock_res = evaluate_entity_lock_from_ref(r_dir, projected, threshold=vcfg.entity_lock_threshold)
            raw_check["entity_lock"] = lock_res
            if not lock_res["passed"] and raw_check.get("status") == "clean":
                raw_check["status"] = "needs_refinement"

    if not effective_no_render:
        sheet_path = compose_review_4d_sheet(
            raw_check,
            o_dir,
            o_dir / "review_4d_sheet.jpg",
            video_frames_rgb=video_frames,
            ref_tracks=ref_tracks,
        )
        raw_check["review_sheet_path"] = str(sheet_path)

        vis_audit = compute_visual_and_contour_audit(
            raw_check,
            o_dir,
            video_frames,
            foreground_mode=foreground_mode,
            min_dl=vcfg.boundary_contrast_min_dl,
            min_dc=vcfg.boundary_contrast_min_dc,
        )
        if vis_audit:
            raw_check["visual_audit"] = vis_audit
            low_c = vis_audit.get("low_contrast_boundary_rate")
            iou = vis_audit.get("fg_silhouette_iou")
            ar = vis_audit.get("fg_area_ratio")
            if low_c is not None and low_c > vcfg.max_low_contrast_rate:
                warnings.append(
                    f"`LOW_BOUNDARY_CONTRAST` (`low_contrast_boundary_rate={low_c:.1%}`): "
                    f"Foreground edges blend into the adjacent background (`|ΔL*| < {vcfg.boundary_contrast_min_dl}` and `ΔC* < {vcfg.boundary_contrast_min_dc}`). "
                    "Adjust lighting separation, roughness, or albedo contrast to match the source frames."
                )
            if ar is not None and (ar < 0.42 or ar > 2.25):
                warnings.append(
                    f"`CAMERA_FRAMING_SCALE_MISMATCH` (`area_ratio={ar:.2f}`, `IoU={iou}`): "
                    "Rendered foreground scale differs strongly from the source video."
                )
            elif iou is not None and iou < 0.28:
                warnings.append(
                    f"`LOW_SOURCE_SILHOUETTE_IOU` (`IoU={iou:.2f}`, `shift={vis_audit.get('fg_centroid_shift_xy')}`): "
                    "Rendered foreground overlaps poorly with the source silhouette."
                )
            if effective_audit_visual and warnings and raw_check.get("status") == "clean":
                if (low_c is not None and low_c > vcfg.max_low_contrast_rate) or (
                    ar is not None and (ar < 0.38 or ar > 2.5)
                ):
                    raw_check["status"] = "needs_refinement"

    if effective_audit_visual and warnings:
        raw_check["visual_warnings"] = warnings
    elif vcfg.require_opaque_rgb_world and raw_check.get("film_transparent"):
        raw_check["visual_warnings"] = warnings[:1]

    contract = interaction_contract
    role_source = "caller" if contract is not None else "hierarchy"
    if contract is None and raw_check.get("interaction_contract") is not None:
        contract = json.loads(raw_check["interaction_contract"])
        role_source = "scene"
    if contract is None:
        groups = list(raw_check.get("entity_groups", {}).values())
        if len(groups) >= 2:
            contract = {"groups": groups}
    if motion_reference is not None and not (contract and contract.get("grasps")):
        raise ValueError("Frozen motion comparison requires explicit grasp roles")
    if motion_reference is not None:
        contract = _freeze_grasp_windows(contract, motion_reference)
    replay = None
    if contract is not None:
        replay = run_interaction_pass(
            b_path,
            o_dir / "interactions",
            contract,
            substeps=interaction_substeps,
            rotation_audit=rotation_audit,
            blender_bin=paths.blender_bin,
            timeout=effective_timeout,
        )
        if replay["blend_sha256"] != blend_sha:
            raise RuntimeError("Scene changed during verification")
        info = summarize_interactions(replay)
        info["review_times"] = contact_review_frames(replay, raw_check.get("sampled_frames", []))
        if motion_reference is not None:
            info["frozen_motion"] = _payload_motion_report(motion_reference, replay, limit_mm=motion_budget_mm)
        if contract.get("grasps"):
            # Replay the same windows as the subframe audit. No ground plane
            # is fabricated unless a support level is explicitly supplied.
            volume = importlib.util.find_spec("manifold3d") is not None
            level = contract.get("floor_z")
            if level is not None and (type(level) not in (int, float) or not np.isfinite(level)):
                raise ValueError("Expected a finite support level")
            free = validate_pickup(
                b_path,
                o_dir / "pickup",
                dict(groups=contract["groups"], grasps=contract["grasps"], windows=replay["windows"]),
                rate=240,
                context=True,
                floor_z=level,
                trace=True,
                overlap_limit_mm3=10.0 if volume else None,
                blender_bin=paths.blender_bin,
                timeout=effective_timeout,
            )
            if free["blend_sha256"] != blend_sha:
                raise RuntimeError("Scene changed before the free-motion probe")
            info["pickup"] = _summarize_pickup(free)
            if volume:
                info["mounted"] = validate_mounted_pickup(
                    b_path, o_dir / "mounted", free, blender_bin=paths.blender_bin, timeout=effective_timeout
                )
            if motion_reference is not None:
                frozen = info["frozen_motion"]
                measurements = {"direct": free}
                if info.get("mounted", {}).get("eligible"):
                    measurements["mounted"] = json.loads((o_dir / "mounted" / "240" / "pickup.json").read_text())
                frozen["replays"] = {
                    driver: _compare_free_motion(motion_reference, replay, record, frozen["limit_mm"])
                    for driver, record in measurements.items()
                }
                frozen["animation_passed"] = frozen["passed"]
                frozen["passed"] &= all(trial["passed"] is True for trial in frozen["replays"].values())
        raw_check["interaction"] = info
        if not effective_no_render and raw_check.get("has_camera"):
            _attach_contact_views(raw_check, replay, b_path, o_dir, paths.blender_bin, effective_timeout)
        if (
            (info.get("swept") and (info["swept"]["flagged"] or info["swept"]["unknown"]))
            or info["crossings"]
            or info["internal_conflict"]
            or (info.get("floor_sweep") and not info["floor_sweep"]["clear"])
            or not info.get("frozen_motion", {}).get("passed", True)
            or (rotation_audit and not info["rotation"]["clear"])
            or info["paired"] < info["expected"]
            or info["unobserved"]
            or info["held"] < len(info["probes"])
            or info["followed"] < len(info["probes"])
            or info.get("pickup", {}).get("blocked")
        ):
            if raw_check.get("status") == "clean":
                raw_check["status"] = "needs_refinement"
    raw_check["group_coverage"] = group_coverage(
        raw_check.get("entity_groups", {}), replay, raw_check.get("sampled_frames"), source=role_source
    )
    report_md = format_check4d_report_md(raw_check, blend_sha)
    (o_dir / "report.md").write_text(report_md, encoding="utf-8")
    (o_dir / "report.json").write_text(json.dumps(raw_check, indent=2), encoding="utf-8")
    raw_check["report_md"] = report_md
    return raw_check


def compare_payload_motion(parent: dict, candidate: dict, *, limit_mm: float) -> dict:
    """Check absolute placement and change in displacement on the same physical clock.

    This is a guard against editing away a hard motion. The reference is an
    animation, not ground truth. Both traces must use the same vertex sampling.
    """
    result = _payload_motion_report(parent, candidate, limit_mm=limit_mm)
    if result["unmatched"]:
        raise ValueError(f"Unmatched payload topology on {', '.join(result['unmatched'])}")
    return result


def _matching_payload(a: dict, b: dict) -> bool:
    return (
        a.get("stable") is True
        and b.get("stable") is True
        and type(a.get("vertices")) is int
        and a["vertices"] >= 3
        and type(b.get("vertices")) is int
        and a["vertices"] == b["vertices"]
        and bool(a.get("topology"))
        and a["topology"] == b.get("topology")
    )


def _payload_motion_report(parent: dict, candidate: dict, *, limit_mm: float) -> dict:
    """Keep all requested actors in the audit, even after a geometry edit."""
    if (
        isinstance(limit_mm, bool)
        or not isinstance(limit_mm, (int, float))
        or not np.isfinite(limit_mm)
        or limit_mm < 0
    ):
        raise ValueError("Use a finite nonnegative distance limit")
    for field in ("start", "samples", "substeps", "fps", "actor_groups", "grasp_roles"):
        if field not in parent or parent[field] != candidate.get(field):
            raise ValueError(f"Changed or missing motion metadata: {field}")
    n, sub, rate = parent["samples"], parent["substeps"], parent["fps"]
    if (
        any(type(v) is not int for v in [parent["start"], n, sub])
        or n < 2
        or sub < 1
        or (n - 1) % sub
        or not isinstance(rate, (float, int))
        or not np.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError("Invalid motion clock")
    names = {r[0] for r in parent["grasp_roles"]}
    for data in (parent, candidate):
        digest = data.get("blend_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Missing scene provenance")
        if not names or set(data.get("payload_motion", {})) != names:
            raise ValueError("Missing payload trajectories")
    tracks = {}
    unmatched = {}
    for name in sorted(names):
        a, b = (row["payload_motion"][name] for row in (parent, candidate))
        x, y = (np.asarray(row.get("centers_mm"), float) for row in (a, b))
        if any(p.shape != (n, 3) or not np.isfinite(p).all() for p in (x, y)):
            raise ValueError(f"Incomplete motion trace on {name}")
        if not _matching_payload(a, b):
            unmatched[name] = dict(parent_vertices=a.get("vertices"), candidate_vertices=b.get("vertices"))
            continue
        diff = y - x
        world = np.linalg.norm(diff, axis=1)
        relative = np.linalg.norm(diff - diff[0], axis=1)
        tracks[name] = dict(
            world_peak_mm=float(world.max()),
            relative_peak_mm=float(relative.max()),
            relative_peak_frame=float(parent["start"] + relative.argmax() / sub),
            relative_rms_mm=float(np.sqrt(np.mean(relative**2))),
            within_budget=bool(max(world.max(), relative.max()) <= limit_mm),
        )
    return dict(
        parent_sha256=parent["blend_sha256"],
        candidate_sha256=candidate["blend_sha256"],
        limit_mm=float(limit_mm),
        tracks=tracks,
        unmatched=unmatched,
        passed=not unmatched and all(r["within_budget"] for r in tracks.values()),
    )


def _freeze_grasp_windows(contract, reference):
    """Pin the observation clock without restoring missing roles on behalf of an editor."""
    if contract.get("groups") != reference.get("actor_groups") or contract.get("grasps") != reference.get("grasp_roles"):
        raise ValueError("Preserve the frozen groups and grasp roles in their original order")
    windows = reference.get("windows")
    if not isinstance(windows, list) or len(windows) != len(contract["grasps"]):
        raise ValueError("Missing frozen grasp windows")
    if "windows" in contract and contract["windows"] != windows:
        raise ValueError("Edited grasp windows conflict with the frozen motion")
    return {**contract, "windows": windows}


def _requested_motion_spans(windows, mount):
    """Count every observed run, even if the simulator omitted an unsupported segment."""
    required = set()
    unobserved = []
    for index, frames in enumerate(windows):
        if any(type(t) is not int for t in frames) or sorted(set(frames)) != frames:
            raise ValueError("Expected sorted unique integer grasp windows")
        if not frames:
            unobserved.append(index)
            continue
        count = 1 + sum(b != a + 1 for a, b in zip(frames, frames[1:]))
        required.update((index, slot) for slot in range(count))
    if mount is None:
        return required, unobserved
    requested = mount.get("intervals")
    if not requested or any(
        not isinstance(row, (list, tuple)) or len(row) != 2 or any(type(n) is not int for n in row)
        for row in requested
    ):
        raise ValueError("Missing or malformed mount intervals")
    subset = {tuple(row) for row in requested}
    if len(subset) != len(requested) or not subset <= required:
        raise ValueError("Invalid or repeated mount intervals")
    return subset, []


def _compare_free_motion(parent, candidate, report, limit_mm):
    """Compare measured centers to a validated parent on the intersection of the two sample grids.

    The caller has already checked the two scene clocks. A topology change
    invalidates the corresponding displacement, even if the drive is exact.
    Bullet stores displacements from the initial payload center in units of 100 mm.
    A mounted replay prepends stationary solver steps, which occupy no source time.
    """
    cfg = report["settings"]
    contract = cfg["contract"]
    if (
        report.get("blend_sha256") != candidate["blend_sha256"]
        or not cfg.get("context")
        or not report.get("context")
        or cfg.get("transport_only")
        or cfg.get("approach") is not None
        or contract["groups"] != candidate["actor_groups"]
        or contract["grasps"] != candidate["grasp_roles"]
        or contract["windows"] != candidate["windows"]
        or contract["windows"] != parent.get("windows")
    ):
        raise ValueError("Free replay must match the scene, roles and frozen observation windows")
    rate, fps, sub = cfg["rate"], parent["fps"], parent["substeps"]
    div = round(rate / fps)
    if div <= 0 or abs(div * fps - rate) > 1e-5:
        raise ValueError("Incompatible free replay clock")
    shared = math.gcd(div, sub)
    origin = parent["start"]
    required, unobserved = _requested_motion_spans(contract["windows"], cfg.get("mount"))
    rows = []
    seen = set()
    for r in report["records"]:
        if "poses" not in r:
            if r["status"] in ("evaluated", "driver_mismatch"):
                raise ValueError("Missing free motion trace")
            continue
        index, slot = r["grasp"], r["interval"]
        if (
            type(index) is not int
            or type(slot) is not int
            or (index, slot) in seen
            or (index, slot) not in required
        ):
            raise ValueError("Invalid free replay segment")
        seen.add((index, slot))
        frames = np.asarray(contract["windows"][index])
        spans = np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1)
        begin, start, end = r["begin"], r["start"], r["end"]
        skip = r.get("settling", 0)
        if (
            not 0 <= slot < len(spans)
            or not len(spans[slot])
            or (start, end) != (spans[slot][0], spans[slot][-1])
            or r["roles"][:3] != list(contract["grasps"][index])
            or "synthetic_entry" in r
            or not origin <= begin <= start <= end
            or (end - origin) * sub >= parent["samples"]
            or r["rate"] != rate
            or skip != cfg.get("mount", {}).get("initial_settle", 0)
            or r["first"] != skip + (start - begin) * div
        ):
            raise ValueError("Unaligned roles or timing in free replay")
        name = r["roles"][0]
        count = skip + (end - begin) * div + 1
        observed = np.asarray([step[0]["xyz"] for step in r["poses"]], float) * 100
        reference = np.asarray(r["reference_mm"], float)
        if any(x.shape != (count, 3) or not np.isfinite(x).all() for x in (observed, reference)):
            raise ValueError("Incomplete center trace")
        frames = np.arange((start - begin) * shared, (end - begin) * shared + 1)
        take = skip + frames * (div // shared)
        ix = (begin - origin) * sub + frames * (sub // shared)
        first = (begin - origin) * sub
        original, edited = (np.asarray(x["payload_motion"][name]["centers_mm"], float) for x in (parent, candidate))
        # Allow the same 0.05 mm rigid-fit tolerance as the engine plus 1 micron for rounding.
        if np.linalg.norm(edited[ix] - edited[first] - reference[take], axis=1).max() > 0.051:
            raise ValueError("Replay targets differ from the measured scene")
        if not _matching_payload(parent["payload_motion"][name], candidate["payload_motion"][name]):
            continue
        # Keep both initial placement and any motion accumulated before lift.
        error = observed[take] - (original[ix] - original[first])
        world = np.linalg.norm(error + edited[first] - original[first], axis=1)
        relative = np.linalg.norm(error, axis=1)
        # In the mounted experiment the moving drives are commanded. The
        # passive fingers can deviate. Their direct tracking result stays separate.
        driver = r.get("mount_test", {}) if "mount" in cfg else r
        rows.append(
            dict(
                actor=name,
                grasp=index,
                interval=slot,
                driver_verified=driver.get("status") == "evaluated",
                span=[start, end],
                samples=len(take),
                tracking_peak_mm=float(np.linalg.norm(observed[take] - reference[take], axis=1).max()),
                world_peak_mm=float(world.max()),
                relative_peak_mm=float(relative.max()),
                relative_peak_frame=float(begin + frames[relative.argmax()] / shared),
                relative_rms_mm=float(np.sqrt(np.mean(relative**2))),
                within_budget=bool(max(world.max(), relative.max()) <= limit_mm),
            )
        )
    within = sum(r["within_budget"] for r in rows)
    missing = sorted(required - {(r["grasp"], r["interval"]) for r in rows})
    complete = not (missing or unobserved) and bool(required)
    accepted = complete and within == len(rows) and all(r["driver_verified"] for r in rows)
    return dict(
        shared_hz=shared * fps,
        evaluated=len(rows),
        requested=len(required),
        missing=[list(pair) for pair in missing],
        unobserved=unobserved,
        complete=complete,
        within=within,
        segments=rows,
        passed=accepted if rows else None,
    )


def align_source_motion(source_rgb: np.ndarray, rendered_rgb: np.ndarray, start: int, end: int) -> list[float]:
    """Estimate a bounded monotone retiming from source/preview changes, without evaluation targets."""
    n = len(rendered_rgb)
    if n < 4 or len(source_rgb) != n or end <= start:
        raise ValueError("Use paired previews spanning a moving timeline")

    def energy(video):
        arr = np.stack([cv2.resize(f, (48, 32), interpolation=cv2.INTER_AREA) for f in video]).astype(float)
        x = np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2, 3))
        if x.sum() < 1e-5:
            return None
        x = np.sqrt(x + np.mean(x) * 0.25)
        return np.r_[0.0, np.cumsum(x) / x.sum()]

    a, b = energy(source_rgb), energy(rendered_rgb)
    frames = np.arange(start, end + 1, dtype=float)
    if a is None or b is None:
        return frames.tolist()
    axis = np.linspace(start, end, n)
    displacement = np.interp(a, b, axis) - axis
    displacement[[0, -1]] = 0.0
    bound = (end - start) / (n - 1)
    # Convex combination and clamping preserve strict order and limit drift.
    return (frames + 0.5 * np.interp(frames, axis, np.clip(displacement, -bound, bound))).tolist()


def _rotating_surface(x, faces):
    """Fit a separate rotation for each connected surface. Coordinates in mm."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.transform import Rotation

    row = faces.ravel()
    col = np.roll(faces, 1, axis=1).ravel()
    _, labels = connected_components(
        coo_matrix((np.ones(row.size, dtype=bool), (row, col)), shape=(x.shape[1],) * 2), directed=False
    )
    sag = np.zeros(len(x) - 1)
    pieces = []
    order = np.argsort(labels, kind="stable")
    for ids in np.split(order, np.cumsum(np.bincount(labels))[:-1]):
        p = x[:, ids]
        c = p.mean(1)
        u = p - c[:, None]
        left, _, right = np.linalg.svd(u[:-1].transpose(0, 2, 1) @ u[1:])
        left[np.linalg.det(left @ right) < 0, :, -1] *= -1
        matrix = left @ right
        rot = Rotation.from_matrix(matrix).as_rotvec()
        residual = u[1:] @ matrix.transpose(0, 2, 1) - u[:-1]
        speed = np.linalg.norm(rot, axis=1)
        delta = np.linalg.norm(residual, axis=2).max(1)
        radius = np.linalg.norm(u, axis=2).max(1)
        # Linear interpolation of a twice differentiable curve has error <= max |p''| h² / 8.
        # For a rotating linear residual, |p''| <= radius * angle² + 2 * speed * |residual|.
        bound = (speed**2 * np.maximum(radius[1:], radius[:-1]) + 2 * speed * delta) / 8
        sag = np.maximum(sag, bound)
        pieces.append((ids, c, u[:-1], residual, rot))

    def sample(t, w):
        if w in (0, 1):
            return x[t + int(w)]
        vertices = np.empty_like(x[t])
        for ids, c, u, residual, rot in pieces:
            rotation = Rotation.from_rotvec(w * rot[t]).as_matrix()
            vertices[ids] = (u[t] + w * residual[t]) @ rotation + (1 - w) * c[t] + w * c[t + 1]
        return vertices

    return sample, sag


def _rotation_interval(mesh, at, slack, low, high, depth, stats):
    """Only return clear if the chord, including curvature allowance, is clear."""
    import ipctk as ipc

    p, q = at(low)
    r, s = at(high)
    guard = slack * (high - low) ** 2 + 1e-7
    if (np.maximum(p.max(0), r.max(0)) + guard < np.minimum(q.min(0), s.min(0))).any() or (
        np.maximum(q.max(0), s.max(0)) + guard < np.minimum(p.min(0), r.min(0))
    ).any():
        return None
    a = np.asfortranarray(np.vstack([p, q]))
    b = np.asfortranarray(np.vstack([r, s]))
    # CCD alone cannot reject two surfaces which already cross at rest.
    stats["checks"] += 1
    if ipc.has_intersections(mesh, a):
        return {"witness": low}
    if ipc.has_intersections(mesh, b):
        return {"witness": high}
    b -= (r - p).mean(0)
    if ipc.is_step_collision_free(mesh, a, b, min_distance=float(guard)):
        return None
    mid = (low + high) / 2
    if ipc.has_intersections(mesh, np.asfortranarray(np.vstack(at(mid)))):
        return {"witness": mid}
    if not depth:
        return {"unresolved": [low, high]}
    stats["splits"] += 1
    a = _rotation_interval(mesh, at, slack, low, mid, depth - 1, stats)
    if a and "witness" in a:
        return a
    b = _rotation_interval(mesh, at, slack, mid, high, depth - 1, stats)
    return b or a


def audit_surface_motion(paths_mm, faces, groups, *, knots=None, max_depth=8):
    """Check a specified co-rotating trajectory, independent of the Blender animation.

    Inputs map each mesh name to (frames, vertices, 3) world positions in mm
    and a fixed (faces, 3) triangle buffer. Only inter-group pairs are checked.
    Optional knots map zero-based intervals to a sequence of (fraction, offsets)
    with per-mesh, piecewise linear translations in mm and zero endpoints.
    This does not check containment or dynamics. Omitted/degenerate surfaces and
    unresolved intervals cannot be used to claim clearance.
    """
    from functools import lru_cache
    from itertools import combinations

    import ipctk as ipc

    owners = {name: i for i, names in enumerate(groups) for name in names}
    if (
        len(groups) < 2
        or any(not g for g in groups)
        or len(owners) != sum(map(len, groups))
        or owners.keys() != paths_mm.keys()
        or owners.keys() != faces.keys()
    ):
        raise ValueError("Supply disjoint groups covering every surface exactly once")
    if not isinstance(max_depth, int) or not 0 <= max_depth <= 12:
        raise ValueError("Invalid subdivision depth")
    xyz, tri, partial, curves = {}, {}, {}, {}
    n = None
    for name in owners:
        p = np.asarray(paths_mm[name], dtype=float)
        f = np.asarray(faces[name])
        if (
            p.ndim != 3
            or p.shape[-1] != 3
            or len(p) < 2
            or not np.isfinite(p).all()
            or (n is not None and n != len(p) - 1)
        ):
            raise ValueError("Expected synchronized finite positions")
        n = len(p) - 1
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or not f.size
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= p.shape[1]
        ):
            raise ValueError("Invalid triangle buffer")
        bad = np.zeros(len(f), dtype=bool)
        for pos in p:
            a, b, c = pos[f].transpose(1, 0, 2)
            bad |= np.linalg.norm(np.cross(b - a, c - a), axis=1) <= 1e-10
        if bad.any():
            partial[name] = int(bad.sum())
        xyz[name] = p
        tri[name] = f[~bad].astype(np.int32)
        if len(tri[name]):
            curves[name] = _rotating_surface(p, f)

    paths = {}
    for t, steps in (knots or {}).items():
        if not isinstance(t, int) or not 0 <= t < n:
            raise ValueError("Invalid time interval for offsets")
        keys = [(0.0, {})]
        for w, offsets in steps:
            if not keys[-1][0] < w < 1 or not offsets.keys() <= owners.keys():
                raise ValueError("Offset times must increase, with known surface names")
            values = {k: np.asarray(value, dtype=float) for k, value in offsets.items()}
            if any(x.shape != (3,) or not np.isfinite(x).all() for x in values.values()):
                raise ValueError("Invalid offset vector")
            keys.append((float(w), values))
        paths[t] = keys + [(1.0, {})]
    stats = dict(checks=0, splits=0)
    alerts = []
    for i, j in combinations(owners, 2):
        if owners[i] == owners[j] or i not in curves or j not in curves:
            continue
        ni, nj = xyz[i].shape[1], xyz[j].shape[1]
        groups_idx = np.repeat([0, 1], [ni, nj]).astype(np.int32)
        triangles = np.asfortranarray(np.vstack([tri[i], tri[j] + ni]), dtype=np.int32)
        edges = np.unique(np.sort(triangles[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), axis=1), axis=0)
        mesh = ipc.CollisionMesh(
            np.asfortranarray(np.vstack([xyz[i][0], xyz[j][0]])), np.asfortranarray(edges), triangles
        )
        mesh.can_collide = ipc.make_vertex_patches_filter(groups_idx)
        margin = curves[i][1] + curves[j][1]
        for t in range(n):
            keys = paths.get(t, [(0.0, {}), (1.0, {})])
            failure = None
            for (lo, d0), (hi, d1) in zip(keys, keys[1:]):

                @lru_cache(maxsize=20)
                def at(w):
                    f = (w - lo) / (hi - lo)
                    return tuple(curves[k][0](t, w) + (1 - f) * d0.get(k, 0.0) + f * d1.get(k, 0.0) for k in (i, j))

                row = _rotation_interval(mesh, at, margin[t], lo, hi, max_depth, stats)
                if row:
                    failure = row
                    if "witness" in row:
                        break
            if failure:
                alerts.append(dict(pair=[i, j], interval=t, **failure))
    return dict(
        method="co-rotating surfaces",
        intervals=n,
        partial=partial,
        alerts=alerts,
        stats=stats,
        flagged=len({r["interval"] for r in alerts}),
        clear=not partial and not alerts,
    )


def _swept_audit(directory: Path, sampled: dict[str, Any]) -> dict[str, Any]:
    """Continuous vertex/face and edge/edge checks over linearized subintervals."""
    import ipctk as ipc

    hits = {j for j, _ in sampled["events"]}
    total = sampled["samples"] - 1
    known = {j for t in hits for j in (t - 1, t) if 0 <= j < total}
    extra = []
    tested = 0
    # Force a native patch filter. A Python callback here can deadlock under parallel broad phase.
    for f in sorted(directory.glob("sweep*.npz")):
        with np.load(f, allow_pickle=False) as batch:
            x = batch["x"]
            faces = np.asfortranarray(batch["faces"], dtype=np.int32)
            patch = batch["patch"]
            edges = np.unique(np.sort(faces[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), axis=1), axis=0)
            mesh = ipc.CollisionMesh(np.asfortranarray(x[0, 0]), np.asfortranarray(edges), faces)
            mesh.can_collide = ipc.make_vertex_patches_filter(patch)
            for j, (a, b) in zip(batch["ticks"], x, strict=True):
                tested += 1
                if not ipc.is_step_collision_free(mesh, np.asfortranarray(a), np.asfortranarray(b)):
                    extra.append(int(j))
    unknown = sampled["topology_changes"]
    return dict(
        method="ipctk-linear",
        intervals=total,
        endpoint_intersections=len(known),
        extra_intervals=extra,
        tested=tested,
        unknown=unknown,
        flagged=len(known) + len(extra),
    )


def _verify_native(directory, groups, error):
    if error:
        return dict(clear=False, unknown=error)
    x, f = {}, {}
    for i, name in enumerate(n for g in groups for n in g):
        with np.load(directory / f"native_{i}.npz", allow_pickle=False) as data:
            if name != data["name"].item():
                raise ValueError("Mismatched motion records")
            x[name], f[name] = data["points"], data["faces"]
    return audit_surface_motion(x, f, groups)


def run_interaction_pass(
    blend_path: str | Path,
    out_dir: str | Path,
    contract: dict[str, Any],
    *,
    blender_bin: str | None = None,
    substeps: int = 4,
    propose: bool = False,
    clock: list[float] | None = None,
    rotation_audit: bool = False,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run dense geometric replay and native free-body checks in an isolated Blender process.

    A proposal is always a separate file. Its measurements must be obtained with a second pass.
    With rotation_audit, also check co-rotation between native frames on fixed
    topology. This alternative interpolation never supersedes the sampled sweep.
    """
    root = Path(out_dir).resolve()
    root.mkdir(exist_ok=True, parents=True)
    blend = Path(blend_path).resolve()
    if not blend.is_file():
        raise FileNotFoundError(blend)
    if propose and (root / "result.blend").resolve() == blend:
        raise ValueError("Use a separate output directory")
    sweep = importlib.util.find_spec("ipctk") is not None
    settings = dict(contract=contract, substeps=substeps, propose=propose, clock=clock, sweep=sweep)
    settings["rotation_audit"] = rotation_audit and sweep
    with tempfile.TemporaryDirectory(dir=root) as temp:
        scratch = Path(temp)
        config = scratch / "replay_request.json"
        config.write_text(json.dumps(settings, allow_nan=False))
        paths = resolve_runtime_paths(blender_bin)
        cmd = [
            paths.blender_bin,
            "--background",
            "--threads",
            "1",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            str(blend),
            "--python",
            str(Path(__file__).with_name("blender_audit.py")),
            "--",
            "--interaction-request",
            str(config),
        ]
        raw = scratch / "interaction.json"
        raw.unlink(missing_ok=True)
        p = subprocess.run(
            cmd, env=build_headless_blender_env(paths.blender_bin), capture_output=True, text=True, timeout=timeout
        )
        if p.returncode or not raw.is_file():
            raise RuntimeError(f"Interaction replay failed ({p.returncode}): {p.stderr[-1500:]} {p.stdout[-350:]}")
        result = json.loads(raw.read_text())
        result["physics_threads"] = 1
        result["grasp_roles"] = contract.get("grasps", [])
        result["actor_groups"] = contract["groups"]
        result["custom_clock"] = clock is not None
        if sweep:
            result["swept"] = _swept_audit(scratch, result)
        if rotation_audit:
            result["rotation"] = _verify_native(
                scratch, contract["groups"], result.get("path_error") if sweep else "Missing ipctk backend"
            )
        if propose:
            (scratch / "result.blend").replace(root / "result.blend")
        config.replace(root / "replay_request.json")
    raw = root / "interaction.json"
    result["blend_sha256"] = hashlib.sha256(blend.read_bytes()).hexdigest()
    raw.write_text(json.dumps(result))
    return result


def _pair_history(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize sampled crossings without treating gaps as contact or surfaces as solid volume."""
    times: dict[tuple[str, str], set[int]] = {}
    steps = data["substeps"]
    for tick, pairs in data["events"]:
        for a, b in pairs:
            key = (a, b) if a < b else (b, a)
            times.setdefault(key, set()).add(tick)
    results = []
    for pair, ticks in times.items():
        first = last = min(ticks)
        longest = (first, first)
        for tick in sorted(ticks):
            if tick != last + 1:
                first = tick
            last = tick
            if tick - first > longest[1] - longest[0]:
                longest = (first, tick)
        results.append(
            dict(
                pair=list(pair),
                samples=len(ticks),
                native=sum(t % steps == 0 for t in ticks),
                longest_frames=[data["start"] + t / steps for t in longest],
            )
        )
    return sorted(results, key=lambda r: (-r["samples"], r["pair"]))


def contact_review_frames(replay, sampled_frames, *, budget=8):
    """Suggest native frames for visual review of previously unseen pair events.

    Count each consecutive episode once. A surface alarm need not imply a solid overlap.
    Subframe-only events are reported separately and never silently rounded to a native frame.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("Review budget must be a nonnegative integer")
    if replay.get("custom_clock"):
        return dict(reason="Nonuniform replay clock", suggestions=[], between=[])
    n, origin, div = replay["samples"], replay["start"], replay["substeps"]
    if any(type(x) is not int for x in (n, origin, div)) or n < 1 or div < 1 or (n - 1) % div:
        raise ValueError("Invalid contact clock")
    known = set()
    for frame in sampled_frames:
        if type(frame) is not int or not 0 <= (frame - origin) * div < n:
            raise ValueError("Reference frame outside the replay")
        known.add((frame - origin) * div)
    by_pair = {}
    for tick, names in replay["events"]:
        if type(tick) is not int or not 0 <= tick < n:
            raise ValueError("Contact outside the replay")
        for a, b in names:
            by_pair.setdefault(tuple(sorted((a, b))), set()).add(tick)
    covered = {pair for pair, samples in by_pair.items() if known.intersection(samples)}
    choices = {}
    between = []
    todo = set()
    for pair, samples in sorted(by_pair.items()):
        ticks = sorted(samples)
        start = ticks[0]
        for t, next_t in zip(ticks, ticks[1:] + [n + 1], strict=True):
            if next_t == t + 1:
                continue
            lo = start + (-start) % div
            when = range(lo, t + 1, div)
            if lo > t:
                between.append(dict(pair=list(pair), ticks=[start, t], frame=origin + ((start + t) // 2) / div))
            elif known.isdisjoint(when):
                entry = (pair, start, t)
                todo.add(entry)
                for j in when:
                    choices.setdefault(j, set()).add(entry)
            start = next_t
    proposed = []
    missing = len(todo)
    while todo and len(proposed) < budget:
        # Favor new pairs, then cover as many episodes as possible. Prefer their interiors.
        def rank(t):
            pending = choices[t] & todo
            unseen = sum(pair not in covered for pair, _, _ in pending)
            margin = sum(min(t - lo, hi - t) / (hi - lo + 1) for _, lo, hi in sorted(pending))
            return unseen, len(pending), margin, -t

        t = max(choices, key=rank)
        hits = choices[t] & todo
        proposed.append(dict(frame=origin + t // div, pairs=[list(pair) for pair, _, _ in sorted(hits)]))
        covered.update(pair for pair, _, _ in hits)
        todo.difference_update(hits)
    return dict(
        unseen=missing, remaining=len(todo), suggestions=proposed, between_count=len(between), between=between[:budget]
    )


def _contact_lines(a, b):
    """Noncoplanar triangle intersection segments. Omit grazes and ambiguous coincident planes."""
    if not len(a):
        return np.empty((0, 2, 3))
    # Translate and scale each pair before comparing its planes.
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    origin = a[:, :1]
    a, b = a - origin, b - origin
    scale = np.maximum(abs(a).max((1, 2)), abs(b).max((1, 2)))[:, None, None]
    a, b = (m / np.maximum(scale, 1e-15) for m in (a, b))

    def plane(x):
        v = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)

    na, nb = plane(a), plane(b)
    line = np.cross(na, nb)
    norm = np.linalg.norm(line, axis=1)
    line /= np.maximum(norm[:, None], 1e-15)

    def interval(points, base, normal):
        d = ((points - base) * normal[:, None]).sum(-1)
        e = np.roll(d, -1, axis=1)
        valid = (d * e <= 0) & (abs(d - e) > 1e-12)
        weight = d / np.where(valid, d - e, 1.0)
        cuts = points + weight[..., None] * (np.roll(points, -1, axis=1) - points)
        z = (cuts * line[:, None]).sum(-1)
        lo = np.where(valid, z, np.inf).min(1)
        hi = np.where(valid, z, -np.inf).max(1)
        anchor = cuts[np.arange(len(cuts)), valid.argmax(axis=1)]
        return lo, hi, anchor

    p, q, anchor = interval(a, b[:, :1], nb)
    r, s, _ = interval(b, a[:, :1], na)
    lo, hi = np.maximum(p, r), np.minimum(q, s)
    good = (hi - lo > 1e-10) & (norm > 1e-8)
    lower = anchor[good] - ((anchor * line).sum(1)[good, None] - lo[good, None]) * line[good]
    upper = lower + (hi - lo)[good, None] * line[good]
    return origin[good] + scale[good] * np.stack([lower, upper], axis=1)


def _contact_views(arrays, event):
    """Draw a scene-camera mask and three orthographic inspections of the same geometry."""
    x, y = arrays["a"], arrays["b"]
    ab, bb = arrays["fa"], arrays["fb"]
    hits = arrays["hits"]
    lines = _contact_lines(x[ab[hits[:, 0]]], y[bb[hits[:, 1]]])
    points = np.vstack((x, y, lines.reshape(-1, 3)))
    aspect = float(arrays["aspect"])
    # Fit the whole camera frame. Never project vertices behind its near plane.
    clip = points @ arrays["camera"][:, :3].T + arrays["camera"][:, 3]
    if not (
        np.isfinite(clip).all()
        and (clip[:, 3] > 0).all()
        and (abs(clip[:, 2]) <= clip[:, 3]).all()
        and 0.05 < aspect < 20
    ):
        raise ValueError("Unsupported camera depth or aspect")
    ndc = clip[:, :2] / clip[:, 3:]
    if abs(ndc).max() > 1000:
        raise ValueError("Unbounded projection")
    width, height = 388, 236
    dims = np.rint(np.minimum(width / aspect, height) * np.array([aspect, 1])).astype(int)
    cam = ((ndc * [1, -1] + 1) * 0.5) * dims
    # Auxiliary views share world up, target and pixel scale. At the pole use camera right.
    up = np.array([0.0, 0.0, 1.0])
    front = np.asarray(arrays["axes"][:, 2], dtype=float).copy()
    front[2] = 0
    if np.linalg.norm(front) < 1e-7:
        front = np.cross(arrays["axes"][:, 0], up)
    if not np.isfinite(front).all() or np.linalg.norm(front) < 1e-7:
        raise ValueError("Degenerate camera frame")
    front /= np.linalg.norm(front)
    right = np.cross(up, front)
    views = [np.stack([-front, -up], 1), np.stack([-right, -up], 1), np.stack([right, (front - up) / np.sqrt(2)], 1)]
    common = points - (points.min(0) + points.max(0)) * 0.5
    ortho = [common @ view for view in views]
    zoom = 0.44 / max(1e-12, max((abs(z) / [width, height]).max() for z in ortho))
    palette = np.array([[244, 247, 249], [29, 118, 168], [234, 166, 61], [107, 81, 147]], np.uint8)
    sheet = Image.new("RGB", (832, 648), "white")
    draw = ImageDraw.Draw(sheet)

    def label(xx, yy, text, sz=15):
        draw.text((xx, yy), text, fill=(27, 46, 64), font_size=sz)

    label(18, 10, f"Frame {event['frame']:0.4f}".rstrip("0").rstrip(".") + "  /  Surface check", 19)
    for j, obj in enumerate(event["pair"]):
        ox = 350 + 234 * j
        draw.rectangle([ox, 15, ox + 12, 27], fill=tuple(palette[j + 1]))
        name = " ".join(obj.encode("ascii", "ignore").decode().split())
        label(ox + 21, 11, ("A  " if j == 0 else "B  ") + (name[:17] + "..." if len(name) > 20 else name), 15)
    panels = [cam] + [p * zoom + [width / 2, height / 2] for p in ortho]
    for i, (title, xy) in enumerate(zip(("Scene camera", "Side", "Rear", "High"), panels, strict=True)):
        w, h = dims if i == 0 else (width, height)
        px, py = 18 + 404 * (i % 2), 44 + 276 * (i // 2)
        label(px, py, title, 16)
        masks = np.zeros((2, h, w), np.uint8)
        coords = np.rint(xy).astype(np.int32)
        for j, tri in enumerate([ab, bb + len(x)]):
            for patch in coords[tri]:
                cv2.fillConvexPoly(masks[j], patch, 1 << j)
        tile = palette[masks.sum(0)]
        if len(lines):
            cv2.polylines(tile, coords[len(x) + len(y) :].reshape(-1, 2, 2), False, (205, 37, 52), 2, cv2.LINE_AA)
        sheet.paste(Image.fromarray(tile), (int(px + (width - w) // 2), int(py + 25 + (height - h) // 2)))
    label(
        18,
        609,
        "Purple shows overlap in projection only. "
        + ("Red traces 3D surface intersections." if len(lines) else "No transverse segment resolved.")
        + "   Volume is not measured here.",
    )
    return sheet, len(lines)


def _review_witness(info, replay):
    """Prioritize a missed episode. Fall back to an observed tick, never a rounded pose."""
    review = info["review_times"]
    if review.get("suggestions"):
        missed = review["suggestions"][0]
        # Use the longest continuous episode at this tick. Global prevalence can
        # favor a recurring short graze over the sustained contact being reviewed.
        tick = (missed["frame"] - replay["start"]) * replay["substeps"]
        pairs = {t: {tuple(sorted(p)) for p in names} for t, names in replay["events"]}

        def duration(pair):
            start = stop = tick
            while tuple(pair) in pairs.get(start - 1, ()):
                start -= 1
            while tuple(pair) in pairs.get(stop + 1, ()):
                stop += 1
            return stop - start + 1

        return dict(frame=missed["frame"], pair=max(missed["pairs"], key=duration), source="missed")
    if review.get("between"):
        event = review["between"][0]
        return dict(frame=event["frame"], pair=event["pair"], source="subframe")
    for event in info.get("pad_intersections", []):
        if event["ticks"]:
            ticks = event["ticks"]
            return dict(
                frame=info["start"] + ticks[len(ticks) // 2] / info["substeps"], pair=event["pair"], source="pads"
            )
    if info["pair_history"]:
        pair = info["pair_history"][0]
        a, b = pair["longest_frames"]
        n = info["substeps"]
        frame = (math.ceil(a) + math.floor(b)) // 2 if math.ceil(a) <= b else a + round((b - a) * n) // 2 / n
        return dict(frame=frame, pair=pair["pair"], source="confirmed")
    return None


def _attach_contact_views(record, replay, blend, out, exe, timeout):
    """Re-open the immutable scene at one tick, independently of the physics scratch world."""
    info = record["interaction"]
    info.pop("contact_view", None)
    record.pop("contact_sheet_path", None)
    event = _review_witness(info, replay)
    if event is None:
        return
    # The result is optional. Failed rechecks must never reuse a previous picture.
    info["contact_view"] = dict(event, available=False)
    with tempfile.TemporaryDirectory(dir=out) as work:
        path = Path(work).resolve()
        request = path / "view.json"
        request.write_text(json.dumps(event, allow_nan=False))
        cmd = [
            exe,
            "--background",
            "--threads",
            "1",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            str(blend.resolve()),
            "--python",
            str(Path(__file__).with_name("blender_audit.py")),
            "--",
            "--contact-request",
            str(request),
        ]
        try:
            subprocess.run(cmd, env=build_headless_blender_env(exe), timeout=timeout, check=True, capture_output=True)
            with np.load(path / "pair.npz", allow_pickle=False) as data:
                panel, count = _contact_views(dict(data), event)
            panel.save(path / "pair.png")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            info["contact_view"]["error"] = type(error).__name__
            return
        finally:
            if hashlib.sha256(blend.read_bytes()).hexdigest() != record["blend_sha256"]:
                raise RuntimeError("Scene changed during contact review")
        target = out / "review_contact.png"
        (path / "pair.png").replace(target)
        record["contact_sheet_path"] = str(target)
        info["contact_view"].update(available=True, segments=count)


def summarize_interactions(data: dict[str, Any]) -> dict[str, Any]:
    contacts = [entry for group in data["contacts"] for entry in group]
    held = sum(p["held"] for p in data["probes"])
    pads = data.get("pad_intersections", [])
    internal_conflict = any(pair["ticks"] for pair in pads) or any(
        x.get("internal", {}).get("crossing") for key in ("link_checks", "linked_surfaces") for x in data.get(key, [])
    )
    return dict(
        internal_conflict=internal_conflict,
        grasp_roles=data.get("grasp_roles", []),
        floor_sweep=data.get("floor_sweep"),
        pad_intersections=pads,
        swept=data.get("swept"),
        rotation=data.get("rotation"),
        samples=data["samples"],
        crossings=data["crossings"],
        first_events=data["events"][:3],
        pair_history=_pair_history(data),
        linked_surfaces=data.get("linked_surfaces", []),
        link_checks=data.get("link_checks", []),
        invalid_links=data.get("invalid_links", []),
        substeps=data["substeps"],
        start=data["start"],
        paired=sum(row[3] for row in contacts),
        expected=len(contacts),
        held=held,
        followed=sum(bool(p.get("moving", {}).get("held")) for p in data["probes"]),
        probes=data["probes"],
        unobserved=sum(not g for g in data["contacts"]),
    )


def propose_articulated_grip(
    blend_path: str | Path,
    out_dir: str | Path,
    contract: dict[str, Any],
    *,
    blender_bin: str | None = None,
    substeps: int = 8,
    fit_rim: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Generate an opt-in link correction and verify the saved copy on the parent's windows.

    The contract needs disjoint physical groups and declared (payload, pad, pad) triples.
    Each gripper needs at least one additional pin/bridge component. Never promote a
    candidate just because the screening lift worked: inspect the independent report.
    With fit_rim=True the actuator must be rigidly installed on the payload. This proposes
    an alternative *visible* recess and pads for eligible existing annular features.
    Treat that unmeasured geometry as a hypothesis and review its silhouette.
    """
    path = Path(blend_path).resolve()
    root = Path(out_dir).resolve()
    if (root / "result.blend").resolve() == path:
        raise ValueError("Use a separate output directory")
    if not contract.get("grasps"):
        raise ValueError("No declared grasp")
    options = dict(blender_bin=blender_bin, timeout=timeout)
    original = run_interaction_pass(path, root / "parent", contract, substeps=substeps, **options)
    contract = dict(
        contract, windows=original["windows"], probe_frames={str(p["grasp"]): p["frame"] for p in original["probes"]}
    )
    exe = resolve_runtime_paths(blender_bin).blender_bin
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        request = work / "contract.json"
        request.write_text(json.dumps(contract, allow_nan=False))
        # Bullet destroys the scene in its own process. Reload the untouched input to bake links.
        for phase in ("rim_screen", "rim_bake") if fit_rim else ("screen", "bake"):
            cmd = [
                exe,
                "--background",
                "--threads",
                "1",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "2",
                str(path),
                "--python",
                str(Path(__file__).with_name("blender_audit.py")),
                "--",
                "--grip-request",
                str(request),
                "--phase",
                phase,
            ]
            result = subprocess.run(
                cmd, env=build_headless_blender_env(exe), timeout=timeout, capture_output=True, text=True
            )
            if result.returncode:
                raise RuntimeError(f"Grip {phase} failed: {result.stderr[-1000:]} {result.stdout[-1200:]}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != original["blend_sha256"]:
            raise RuntimeError("Parent changed during grip search")
        for name in ("contract.json", "options.json", "route.json", "result.blend"):
            (work / name).replace(root / name)
    verified = run_check4d(
        root / "result.blend",
        root / "verify",
        interaction_contract=contract,
        interaction_substeps=substeps,
        no_render=True,
        **options,
    )
    return dict(
        before=summarize_interactions(original), route=json.loads((root / "route.json").read_text()), after=verified
    )


def _summarize_pickup(report):
    """Separate absent evidence, mid-grasp transport and a witnessed lift."""
    if report["settings"].get("transport_only"):
        raise ValueError("A transport diagnostic cannot certify a pickup")
    rows = []
    blocked = False
    for r in report["records"]:
        d = dict(
            grasp=r["grasp"],
            span=[r.get("start"), r.get("end")],
            result=r.get("reason", r["status"]),
            evaluated=r["status"] == "evaluated",
        )
        rows.append(d)
        if not d["evaluated"]:
            blocked |= r["status"] == "driver_mismatch"
            continue
        v = r.get("contact_volume", {})
        s = v.get("seating") or {}
        d.update(
            drift_mm=round(r["max_drift_mm"], 3),
            open_start=r["started_open"],
            seat_before_lift=s.get("both_before_lift"),
            transfer=r.get("verified_transport"),
            pickup=r.get("seated_pickup"),
            material_drift=v.get("material_drift"),
            clearance_evidence=v.get("clearance_evidence"),
        )
        if s:
            d.update(
                paired=[s["carry_both"], s["carry_samples"]],
                lead_ms=s["lead_ms"],
                paired_at_peak=s.get("paired_at_peak"),
                interruptions=s.get("interruptions", []),
            )
        # Pose and intersection tests are preserved for comparison. An already closed
        # mechanism can demonstrate transport, but never an observed pickup.
        sustained = _paired_carry(s)
        d["sustained_transfer"] = (
            bool(d["transfer"] and sustained)
            if d["transfer"] is not None and sustained is not None and v.get("complete")
            else None
        )
        if d["transfer"] and sustained is False:
            blocked = True
        if v.get("measured_pairs"):
            culprit = max(v["pairs"], key=lambda t: t["peak_mm3"])
            d["overlap"] = [v["above"], v["samples"]]
            if culprit["peak_mm3"] > 0:
                d["obstacle"] = dict(
                    mesh=culprit["actor"], volume_mm3=round(culprit["peak_mm3"], 3), sample=culprit["peak_step"]
                )
        floor = r.get("floor_clearance")
        if floor:
            d["floor_min_mm"] = [round(a["min_mm"], 4) for a in floor["actors"]]
        if floor and not floor["clear"]:
            d["result"] = "load or finger crossed declared floor"
            blocked = True
        elif not v.get("complete"):
            d["result"] = "incomplete visible geometry" if v else "volume backend unavailable"
        elif r["started_open"] and not s.get("aperture_moved"):
            d["result"] = "no closing stroke"
        elif r["started_open"] and not s.get("both_before_lift"):
            d["result"] = "no bilateral seat before lift"
        elif not v["clear"]:
            d["result"] = "penetration during free motion"
        elif not r["passed"]:
            d["result"] = "load missed target"
        elif sustained is False:
            d["result"] = "load followed target but bilateral contact test failed during transport"
        elif d["sustained_transfer"] is None:
            d["result"] = "bilateral transport evidence unavailable"
        else:
            d["result"] = "pickup verified" if d["pickup"] else "transfer only, no pickup observed"
        # Missing optional host software is not a scene defect that an agent can fix.
        # Still reject a failed pose, and never count unmeasured volume as a pass.
        blocked |= not r["passed"] or bool(v and not (d["pickup"] if d["open_start"] else d["transfer"]))
    return dict(
        rate=report["settings"]["rate"],
        limit_mm3=report["settings"].get("overlap_limit_mm3"),
        total=len(rows),
        evaluated=sum(d["evaluated"] for d in rows),
        open_trials=sum(bool(d.get("open_start")) for d in rows),
        seated=sum(bool(d.get("pickup")) for d in rows),
        transfers=sum(bool(d.get("transfer")) for d in rows),
        continuity_evaluated=sum(d.get("sustained_transfer") is not None for d in rows),
        sustained_transfers=sum(bool(d.get("sustained_transfer")) for d in rows),
        sustained_pickups=sum(bool(d.get("sustained_transfer") and d.get("pickup")) for d in rows),
        blocked=blocked,
        segments=rows,
    )


def _paired_carry(s):
    if not s or not s.get("carry_samples") or s.get("paired_at_peak") is None or s.get("carry_both") is None:
        return None
    return bool(s["paired_at_peak"] and 10 * s["carry_both"] >= 9 * s["carry_samples"])


def _sustained_seat(s):
    return bool(s and s.get("both_before_lift") and _paired_carry(s))


def _carry_interruptions(row, near):
    """Bounded feedback on per-face failures at sampled instants, without assuming between-sample contact."""
    first = row["first"]
    count = near.shape[1] - first
    labels = row.get("roles", [None, "pad 1", "pad 2"])

    def event(run):
        if run is None:
            return None
        a, b = int(run[0]), int(run[-1])
        gap = dict(steps=[a, b], samples=b - a + 1, span_ms=1000 * (b - a) / row["rate"])
        if "start" in row and "end" in row and count > 1 and "synthetic_entry" not in row:
            dt = (row["end"] - row["start"]) / (count - 1)
            gap["frames"] = [round(row["start"] + (i - first) * dt, 4) for i in (a, b)]
        return gap

    sides = []
    for j, kept in enumerate(near):
        missing = np.flatnonzero(~kept[first:]) + first
        runs = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1) if missing.size else []
        peak = next((r for r in runs if r[0] <= row["peak"] <= r[-1]), None)
        sides.append(
            dict(
                actor=labels[j + 1],
                missed=len(missing),
                episodes=len(runs),
                first=event(runs[0]) if runs else None,
                longest=event(max(runs, key=len, default=None)),
                at_peak=event(peak),
            )
        )
    return sides


def _seat_timing(row, pos, rot, near):
    """Use actual mesh proximity, relative jaw motion and the earlier of observed/planned lift."""
    both = np.all(near, axis=0)
    start = row["first"]
    shifted = pos[:, 0, 2] - pos[0, 0, 2]
    planned = np.asarray(row["reference_mm"])[:, 2]
    # A moving target cannot postpone the instant by which the grasp must seat.
    up = np.flatnonzero(np.maximum(shifted, planned - planned[0]) > 2.0)
    lift = int(up[0]) if len(up) else None
    steps = np.flatnonzero(both)
    seat = int(steps[0]) if len(steps) else None
    # Subtract the rigid motion of the tool as a whole. A fixed aperture
    # sliding over the load does not demonstrate closure, even if gaps shrink.
    basis = rot[:, 1].transpose(0, 2, 1)
    relative = (basis @ (pos[:, 2] - pos[:, 1])[..., None])[..., 0]
    orientation = basis @ rot[:, 2]
    delta = np.linalg.norm(relative - relative[0], axis=1)
    turn = np.linalg.norm(orientation - orientation[0], axis=(1, 2))
    changed = (delta > 0.02) | (turn > 0.001)
    open_start = bool(row["started_open"] and not near[:, 0].any())
    closed_before = bool(lift is not None and open_start and np.any(both[:lift] & changed[:lift]))
    # The same opposed geometry must still be in range immediately before lift.
    ready = bool(closed_before and lift > 0 and both[lift - 1])
    return dict(
        open_start=open_start,
        aperture_moved=bool(changed.any()),
        both_before_lift=ready,
        first_both_step=seat,
        lift_step=lift,
        lead_ms=1000 * (lift - seat) / row["rate"] if seat is not None and lift is not None else None,
        carry_both=int(both[start:].sum()),
        carry_samples=len(both) - start,
        paired_at_peak=bool(both[row["peak"]]),
        interruptions=_carry_interruptions(row, near),
    )


def _pad_anchor(pad, pad_faces, body, body_faces, reach):
    """One surface pair, in a common frame. Only used for separated, nearby meshes."""
    best = None
    budget = 4_000_000

    def nearby(first, second):
        nonlocal budget
        lo, hi = second.min(1), second.max(1)
        for i in range(0, len(first), max(1, 32768 // max(len(second), 1))):
            group = first[i : i + max(1, 32768 // max(len(second), 1))]
            budget -= len(group) * len(second)
            if budget < 0:
                raise OverflowError
            keep = (group[:, None].min(2) <= hi + reach) & (group[:, None].max(2) >= lo - reach)
            a, b = np.where(keep.all(axis=2))
            if len(a):
                yield group[a], second[b]

    def crop(x, other):
        return x[((x.min(1) <= other.max(0) + reach) & (x.max(1) >= other.min(0) - reach)).all(1)]

    def record(p, q):
        nonlocal best
        if len(p):
            d = np.linalg.norm(p - q, axis=1)
            i = d.argmin()
            if d[i] <= reach and (best is None or d[i] < best[0]):
                best = float(d[i]), p[i], q[i]

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    def edges(x, faces, other):
        ab = np.column_stack([faces.ravel(), np.roll(faces, 1, axis=1).ravel()])
        z = crop(x[np.unique(np.sort(ab, axis=1), axis=0)], other)
        return z[np.linalg.norm(z[:, 0] - z[:, 1], axis=1) > 1e-10]

    for p, q, f, reverse in [(pad, body, body_faces, False), (body, pad, pad_faces, True)]:
        for pts, triangles in nearby(crop(p[:, None], q), crop(q[f], p)):
            x = pts[:, 0]
            a, b, c = triangles.transpose(1, 0, 2)
            v, w = b - a, c - a
            vv, vw, ww = dot(v, v), dot(v, w), dot(w, w)
            sv, sw = dot(x - a, v), dot(x - a, w)
            det = vv * ww - vw**2
            valid = det > 1e-12 * vv * ww
            inv = 1.0 / np.where(valid, det, 1.0)
            u, t = (ww * sv - vw * sw) * inv, (vv * sw - vw * sv) * inv
            good = valid & (u >= 0) & (t >= 0) & (u + t <= 1)
            y = a + u[:, None] * v + t[:, None] * w
            if reverse:
                record(y[good], x[good])
            else:
                record(x[good], y[good])

    for e, f in nearby(edges(pad, pad_faces, body), edges(body, body_faces, pad)):
        a, b = e.transpose(1, 0, 2)
        c, d = f.transpose(1, 0, 2)
        v, w, x = b - a, d - c, a - c
        vv, vw, ww = dot(v, v), dot(v, w), dot(w, w)
        sv, sw = dot(x, v), dot(x, w)
        det = vv * ww - vw**2
        free = det > 1e-12 * vv * ww
        u = np.clip(np.where(free, (vw * sw - ww * sv) / np.where(free, det, 1.0), 0.0), 0.0, 1.0)
        t = np.clip((u * vw + sw) / ww, 0.0, 1.0)
        u = np.clip((vw * t - sv) / vv, 0.0, 1.0)
        record(a + u[:, None] * v, c + t[:, None] * w)
    return best


def _material_drift(parts, pos, rot, first, near, seed_gap, reach):
    """Track a fixed point per pad in payload coordinates. No re-seating after loss."""
    if not np.all(near[:, first]):
        return dict(status="missing_initial_pair")
    a = parts[0]
    load = np.asarray(a["xyz_mm"], float)
    results = []
    axes = []
    for j in (1, 2):
        gap = seed_gap[j - 1]
        if not np.isfinite(gap) or gap < 1e-5:
            return dict(status="ambiguous_initial_normal")
        pad = parts[j]
        tip = np.asarray(pad["xyz_mm"], float)
        base = rot[first, 0].T
        transform = base @ rot[first, j]
        offset = base @ (pos[first, j] - pos[first, 0])
        try:
            witness = _pad_anchor(
                tip @ transform.T + offset,
                np.asarray(pad["faces"], int),
                load,
                np.asarray(a["faces"], int),
                reach + 1e-4,
            )
        except OverflowError:
            return dict(status="pair_budget")
        if witness is None or abs(witness[0] - gap) > 1e-4 or witness[0] < 1e-5:
            return dict(status="unverified_anchor")
        distance, contact, foot = witness
        axis = (foot - contact) / distance
        axes.append(axis)
        point = transform.T @ (contact - offset)
        delta = pos[first:, j] - pos[first:, 0] + rot[first:, j] @ point
        motion = (rot[first:, 0].swapaxes(1, 2) @ delta[..., None])[..., 0] - contact
        normal = motion @ axis
        slip = np.linalg.norm(motion - normal[:, None] * axis, axis=1)
        results.append(
            dict(
                anchor_pad_mm=point.tolist(),
                anchor_load_mm=foot.tolist(),
                initial_gap_mm=distance,
                peak_tangent_mm=float(slip.max()),
                peak_step=int(slip.argmax()) + first,
                peak_normal_mm=float(np.abs(normal).max()),
                missed=int(np.count_nonzero(~near[j - 1, first:])),
            )
        )
    return dict(
        status="tracked",
        first=first,
        samples=len(pos) - first,
        initial_opposition=float(-axes[0] @ axes[1]),
        peak_tangent_mm=max(t["peak_tangent_mm"] for t in results),
        sides=results,
    )


def _pad_clearances(row, gaps, above, reach, radius):
    """Disambiguate loss of proximity from excessive overlap without changing the test threshold."""
    s, peak = row["first"], row["peak"]
    if not np.isfinite(gaps[:, s:]).all() or peak < s:
        return None
    either = np.any(above, axis=0)
    max_gap = gaps.max(axis=0)
    apart = ~either & (max_gap > reach)
    sensitivity = []
    for tolerance in (0.25, 0.30, reach, reach + 0.04, 0.5, 1.0):
        good = (~either) & (max_gap <= tolerance)
        sensitivity.append(dict(gap_mm=tolerance, both=int(good[s:].sum()), at_peak=bool(good[peak])))
    state = []
    for i, name in enumerate(row["roles"][1:3]):
        gap = gaps[i, peak]
        if above[i, peak]:
            item = dict(status="excess_overlap")
        elif gap >= radius:
            item = dict(status="separated", at_least_mm=radius)
        else:
            item = dict(status="near" if gap <= reach else "separated", gap_mm=float(gap))
        state.append(dict(actor=name, **item))
    return dict(
        reach_mm=reach,
        samples=len(max_gap) - s,
        separated=int(apart[s:].sum()),
        near_limit=int(np.sum(apart[s:] & (max_gap[s:] <= reach + 0.04))),
        overlap=int(either[s:].sum()),
        peak_state=state,
        sensitivity=sensitivity,
    )


def _pickup_overlap(row: dict[str, Any], limit: float) -> dict[str, Any]:
    """Audit the actual payload pose against every other actor, including any support.

    Samples use physical millimetres, not Bullet's numerical margins. Mesh
    failures make coverage partial and never count as collision-free bodies.
    """
    import manifold3d as md
    from scipy.spatial.transform import Rotation

    poses = row["poses"]
    names = list(row["roles"])
    parts = row["contact_surfaces"]
    required = 3 if "reference_mm" in row else (1 if "support_box" in row else 2)
    if not poses or len(parts) != len(names) or len(names) < required:
        raise ValueError("Incomplete replay")
    pos = 100 * np.asarray([[p["xyz"] for p in step] for step in poses], dtype=np.float64)
    q = np.asarray([[p["quat"] for p in step] for step in poses], dtype=np.float64)
    if pos.shape != (len(poses), len(names), 3) or not np.isfinite(pos).all():
        raise ValueError("Invalid actor poses")
    if q.shape != (len(poses), len(names), 4) or not np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-4):
        raise ValueError("Invalid actor rotations")
    rot = Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(*q.shape[:2], 3, 3)
    indices = np.arange(len(poses))

    def body(i):
        if i == len(parts):
            support = row["support_box"]
            return md.Manifold.cube(tuple(support["size_mm"]), True).translate(tuple(support["center_mm"]))
        model = parts[i]
        try:
            return md.Manifold(
                md.Mesh(
                    np.ascontiguousarray(model["xyz_mm"], np.float32), np.ascontiguousarray(model["faces"], np.uint32)
                )
            )
        except md.ManifoldError:
            return None

    def valid(s):
        return s is not None and s.status() == md.Error.NoError and np.isfinite(s.volume()) and s.volume() > 0

    static_support = "support_box" in row
    if static_support:
        names.append("[initial support]")
    observed = []
    unknown = []
    peak = np.zeros(len(poses))
    first = row["first"]
    thresholded = np.zeros((3, len(poses)), bool)
    timing = "reference_mm" in row and "started_open" in row
    near = np.zeros((2, len(poses)), bool)
    initial_gaps = np.full(2, np.nan)
    # Combined collision skins of two 0.15 mm meshes, plus 0.01 mm numeric tolerance.
    reach = 0.31
    radius = 2.0
    gap_samples = np.full(near.shape, radius)
    pad_above = np.zeros_like(near)
    payload = body(0)

    def diagnostic_gap(obstacle, transform):
        # This secondary query must never change the stored collision or contact verdict.
        try:
            d = payload.min_gap(obstacle.transform(transform), radius)
        except md.ManifoldError:
            return np.nan
        return d if np.isfinite(d) and d > reach else np.nan

    if not valid(payload):
        unknown.append(names[0])
    else:
        obj = np.asarray(parts[0]["xyz_mm"], dtype=np.float64)
        for index, name in enumerate(names[1:], 1):
            obstacle = body(index)
            if not valid(obstacle):
                unknown.append(name)
                continue
            # Work in payload coordinates to avoid cancellation at large scene offsets.
            if index == len(parts):
                vertices = np.asarray(obstacle.to_mesh().vert_properties[:, :3], dtype=np.float64)
            else:
                vertices = np.asarray(parts[index]["xyz_mm"], dtype=np.float64)
            samples = np.zeros(len(poses))
            valid_pair = True
            try:
                for start in range(0, len(poses), 64):
                    step = slice(start, start + 64)
                    fixed = index == len(parts)
                    xyz = vertices if fixed else vertices @ rot[step, index].swapaxes(1, 2) + pos[step, index, None, :]
                    local = (xyz - pos[step, 0, None, :]) @ rot[step, 0]
                    overlap = np.minimum(obj.max(0), local.max(1)) - np.maximum(obj.min(0), local.min(1))
                    proximity = timing and index <= 2
                    active = (overlap >= (-reach if proximity else 0.0)).all(axis=1)
                    if proximity:
                        # Outside the original broad phase, a nonzero axial gap already
                        # rules out contact. Query only for diagnostic distance bounds.
                        wider = (overlap >= -radius).all(axis=1) & ~active & (indices[step] >= first)
                        for t in indices[step][wider]:
                            basis = rot[t, 0].T
                            offset = basis @ (pos[t, index] - pos[t, 0])
                            mat = np.column_stack([basis @ rot[t, index], offset])
                            gap_samples[index - 1, t] = diagnostic_gap(obstacle, mat)
                    for t in indices[step][active]:
                        basis = rot[t, 0].T
                        delta = -pos[t, 0] if fixed else pos[t, index] - pos[t, 0]
                        relative = np.column_stack([basis if fixed else basis @ rot[t, index], basis @ delta])
                        c = payload ^ obstacle.transform(relative)
                        volume = c.volume()
                        if (
                            c.status() != md.Error.NoError
                            or not np.isfinite(volume)
                            or not -0.001 <= volume <= min(payload.volume(), obstacle.volume()) + 0.001
                        ):
                            valid_pair = False
                            break
                        samples[t] = max(volume, 0.0)
                        if proximity and volume > limit:
                            pad_above[index - 1, t] = True
                        if proximity and volume <= limit:
                            distance = payload.min_gap(obstacle.transform(relative), reach + 0.01)
                            if not np.isfinite(distance) or distance < 0:
                                valid_pair = False
                                break
                            near[index - 1, t] = distance <= reach
                            if t >= first and distance >= reach + 0.01:
                                distance = diagnostic_gap(obstacle, relative)
                            gap_samples[index - 1, t] = distance
                            if t == first and samples[t] <= 1e-8:
                                initial_gaps[index - 1] = distance
                    if not valid_pair:
                        break
            except md.ManifoldError:
                valid_pair = False
            if not valid_pair:
                unknown.append(name)
                continue
            peak = np.maximum(peak, samples)
            hits = samples > limit
            thresholded[0] |= hits
            thresholded[1 if index <= 2 else 2] |= hits
            observed.append(
                dict(
                    actor=name,
                    kind="jaw" if index <= 2 else ("support" if index == len(parts) else "context"),
                    peak_mm3=float(samples.max()),
                    peak_step=int(samples.argmax()) if samples.max() > 0 else None,
                    above=int(hits.sum()),
                    carry_above=int(hits[first:].sum()),
                )
            )
    complete = not unknown and len(observed) == len(names) - 1
    measured = timing and not any(n in unknown for n in names[:3])
    return dict(
        method="sampled_visible_volume",
        seating=_seat_timing(row, pos, rot, near) if measured else None,
        clearance_evidence=_pad_clearances(row, gap_samples, pad_above, reach, radius) if measured else None,
        material_drift=_material_drift(parts, pos, rot, first, near, initial_gaps, reach) if measured else None,
        reach_mm=reach,
        limit_mm3=limit,
        samples=len(poses),
        carry_samples=len(poses) - first,
        measured_pairs=len(observed),
        possible_pairs=len(names) - 1,
        unmeasurable=unknown,
        complete=complete,
        peak_mm3=float(peak.max()) if observed else None,
        above=int(thresholded[0].sum()) if observed else None,
        carry_above=int(thresholded[0, first:].sum()) if observed else None,
        jaw_above=int(thresholded[1].sum()) if observed else None,
        environment_above=int(thresholded[2].sum()) if observed else None,
        poses_above=np.flatnonzero(thresholded[0]).tolist(),
        pairs=observed,
        clear=(not bool(thresholded[0].any())) if complete else None,
    )


def _mount_windows(free):
    """Use only a recorded open, closing approach. Never route on pose accuracy."""
    if free.get("settings", {}).get("transport_only"):
        raise ValueError("Transport-only evidence cannot establish closure")
    if free.get("settings", {}).get("approach") is not None:
        raise ValueError("Synthetic entry cannot establish observed closure")
    contract = free["settings"]["contract"]
    groups = {name: i for i, g in enumerate(contract["groups"]) for name in g}
    result = []
    for row in free["records"]:
        timing = row.get("contact_volume", {}).get("seating") or {}
        if row["status"] != "evaluated" or not timing.get("open_start") or not timing.get("both_before_lift"):
            continue
        _, p, q = contract["grasps"][row["grasp"]]
        if groups[p] == groups[q]:
            result.append([row["grasp"], row["interval"]])
    return result


def _mount_audit(row, contract, limit):
    """Check both active fingers against each other and all external parts, including supports."""
    group = {n: i for i, g in enumerate(contract["groups"]) for n in g}
    roles = row["roles"]
    hit = set()
    stats = []
    for j in (1, 2):
        ids = [j, 3 - j] + [i for i, n in enumerate(roles) if i >= 3 and group[n] != group[roles[j]]]
        part = dict(
            roles=[roles[i] for i in ids],
            poses=[[step[i] for i in ids] for step in row["poses"]],
            contact_surfaces=[row["contact_surfaces"][i] for i in ids],
            first=row["first"],
        )
        if "support_box" in row:
            part["support_box"] = row["support_box"]
        v = _pickup_overlap(part, limit)
        hit.update(v["poses_above"])
        stats.append(v)
    payload = row["contact_volume"]
    timing = payload["seating"]
    complete = payload["complete"] and all(t["complete"] for t in stats)
    summary = dict(
        links=stats,
        complete=complete,
        above=len(hit | set(payload["poses_above"])),
        peak_mm3=max(t["peak_mm3"] or 0.0 for t in [payload, *stats]) if complete else None,
        controlled=None,
    )
    if complete and timing is not None and "travel_window" not in row:
        summary["controlled"] = bool(
            row["mount_test"]["passed"]
            and summary["above"] == 0
            and _sustained_seat(timing)
            and row.get("floor_clearance", {}).get("clear", True)
            and row.get("landing", {}).get("clear", True)
        )
    return summary


def validate_mounted_pickup(blend_path, out_dir, free, *, blender_bin=None, timeout=600.0):
    """Additional simulation, never a substitute for direct finger tracking.

    The drives move independent 120 g fingers via fixed joints. The 60 g load
    has no constraint. Four extra samples precede the original commands.
    Estimate tangential slip at 48 Hz and reassess at 240 Hz. A positive
    controlled result requires accurate drive execution, load tracking,
    bilateral proximity and no sampled excess volume on load or links.
    For a short descent ending at an observed stationary support, test
    up to six smooth drive corrections with a fixed ground surface.
    An assessed landing must clear the support and finish within 0.5 mm.
    Direct finger errors against the original animation stay in each record.
    """
    path = Path(blend_path).resolve()
    settings = free["settings"]
    sha = free["blend_sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Stale initial pickup check")
    if not settings["context"] or settings["rate"] != 240 or settings.get("overlap_limit_mm3") is None:
        raise ValueError("Require full-environment contact audit")
    checks = _mount_windows(free)
    if not checks:
        return dict(eligible=0, evaluated=0, controlled=0, direct=0, segments=[])
    root = Path(out_dir)
    proposal = dict(intervals=checks)
    for rate in (48, 240):
        record = validate_pickup(
            path,
            root / str(rate),
            settings["contract"],
            rate=rate,
            floor_z=settings.get("floor"),
            context=True,
            trace=True,
            overlap_limit_mm3=settings["overlap_limit_mm3"] if rate == 240 else None,
            blender_bin=blender_bin,
            timeout=timeout,
            _mount=proposal,
        )
        if record["blend_sha256"] != sha:
            raise RuntimeError("Parent changed between controller passes")
        if rate == 48:
            proposal["calibration"] = record["records"]
    segments = []
    for r in record["records"]:
        if not r.get("mount_test"):
            continue
        status = r["mount_audit"]
        segments.append(
            dict(
                grasp=r["grasp"],
                span=[r["start"], r["end"]],
                controlled=status["controlled"],
                direct=r["passed"],
                landing=r.get("landing"),
                finger_error_mm=r["driver_error_mm"],
                finger_error_deg=r["driver_error_deg"],
                drive_error_mm=r["mount_test"]["driver_error_mm"],
                drive_error_deg=r["mount_test"]["driver_error_deg"],
                drift_mm=r["max_drift_mm"],
                angle_deg=r["max_angle_deg"],
                above=status["above"],
                peak_mm3=status["peak_mm3"],
                samples=r["contact_volume"]["samples"],
                complete=status["complete"],
                seating=r["contact_volume"]["seating"],
                material_drift=r["contact_volume"].get("material_drift"),
            )
        )
    return dict(
        eligible=len(checks),
        evaluated=len(segments),
        controlled=sum(bool(s["controlled"]) for s in segments),
        direct=sum(bool(s["direct"]) for s in segments),
        segments=segments,
    )


def _travel_result(row, mounted):
    """Separate path tracking, bilateral proximity and penetration in a resting-start trial."""
    audit = row["transport_audit"]
    timing = row["contact_volume"]["seating"]
    drive = row["mount_test"] if mounted else row
    executed = drive["status"] == "evaluated"
    follows = row["max_drift_mm"] <= 2 and row["max_angle_deg"] <= 6
    paired = _paired_carry(timing)
    floor = row.get("floor_clearance", {}).get("clear")
    known = audit["complete"] and paired is not None and floor is not None
    return dict(
        measured=bool(executed and known),
        driver_verified=executed,
        follows=bool(follows),
        paired=paired,
        clear=bool(floor and not audit["above"]) if known else None,
        carried=bool(follows and paired and floor and not audit["above"]) if executed and known else None,
    )


def validate_supported_transport(
    blend_path, out_dir, contract, *, floor_z, overlap_limit_mm3, mounted=False, blender_bin=None, timeout=600.0
):
    """Replay the entire declared motion from a supported rest, including low or truncated motions.

    This additional experiment has no pickup verdict. The load starts with zero
    velocity. A segment with less than 10 mm of displacement or no verified
    initial support is unavailable. Report a carry only with accurate drives,
    tracking, bilateral proximity and the full contact-geometry check.
    """
    if floor_z is None or overlap_limit_mm3 is None:
        raise ValueError("Transport diagnostics require a known floor and a volume limit")
    mount = None
    if mounted:
        groups = {name: i for i, g in enumerate(contract["groups"]) for name in g}
        if any(groups[left] != groups[right] for _, left, right in contract["grasps"]):
            raise ValueError("Both mounted pads must belong to the same tool")
        intervals, _ = _requested_motion_spans(contract["windows"], None)
        if not intervals:
            raise ValueError("No transport intervals to replay")
        mount = dict(intervals=[list(t) for t in sorted(intervals)])
    return validate_pickup(
        blend_path,
        out_dir,
        contract,
        rate=240,
        context=True,
        trace=True,
        floor_z=floor_z,
        overlap_limit_mm3=overlap_limit_mm3,
        blender_bin=blender_bin,
        timeout=timeout,
        _mount=mount,
        _transport_only=True,
    )


def validate_pickup(
    blend_path: str | Path,
    out_dir: str | Path,
    contract: dict[str, Any],
    *,
    rate: int = 48,
    floor_z: float | None = None,
    context: bool = False,
    trace: bool = False,
    overlap_limit_mm3: float | None = None,
    blender_bin: str | None = None,
    timeout: float = 600.0,
    _mount: dict | None = None,
    _transport_only: bool = False,
) -> dict[str, Any]:
    """Replay each supported grasp from before contact on a free payload.

    Explicitly supply the original physical groups, grasps and windows. Positions use
    vertex means. The active body is a 60 g test mass under gravity; both pads are
    kinematic. With context=True all other declared meshes follow their original
    tracks as collision obstacles. Otherwise a small level support proxy is fitted
    under the initial position. floor_z is an optional known height in scene units.
    In full context a declared floor covers the swept workspace. A load or
    fingertip more than 0.5 mm below that plane precludes verification even
    if it has passed completely through the support mesh.
    Unobservable starts, changing topology and insufficient lift are reported separately.
    The 48 or 240 Hz replay must sample the original frame times exactly.
    Supply overlap_limit_mm3 to audit the free object's actual contact volumes
    using optional manifold3d. The original pose verdict is preserved as passed.
    verified_transport requires a full, collision-checked environment.
    verified_pickup additionally requires initial separation of the jaws from the load.
    seated_pickup also requires observed closure and proximity on both sides before lift.
    This covers sampled instants only and does not prove continuous separation.
    """
    groups = contract.get("groups", [])
    names = sum(groups, [])
    if not names or len(names) != len(set(names)) or not all(groups):
        raise ValueError("Expected nonempty disjoint groups")
    grasps = contract.get("grasps", [])
    windows = contract.get("windows", [])
    if not grasps or len(grasps) != len(windows):
        raise ValueError("Expected explicit grasp windows")
    owners = {n: i for i, g in enumerate(groups) for n in g}
    for (body, a, b), w in zip(grasps, windows, strict=True):
        if len({body, a, b}) != 3 or not {body, a, b}.issubset(owners) or owners[body] in (owners[a], owners[b]):
            raise ValueError("Expected independent payload and two contact faces")
        if any(type(f) is not int for f in w) or w != sorted(set(w)):
            raise ValueError("Invalid grasp windows")
    if type(rate) is not int or rate not in (48, 240):
        raise ValueError("Use a supported replay rate")
    if floor_z is not None and (type(floor_z) not in (float, int) or not np.isfinite(floor_z)):
        raise ValueError("Invalid floor height")
    root = Path(out_dir).resolve()
    path = Path(blend_path).resolve()
    dest = root / ("transport.json" if _transport_only else "pickup.json")
    if path == dest.resolve():
        raise ValueError("Output cannot alias the input")
    root.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    volume = overlap_limit_mm3 is not None
    if volume:
        if not np.isfinite(overlap_limit_mm3) or overlap_limit_mm3 < 0:
            raise ValueError("Invalid contact volume limit")
        if importlib.util.find_spec("manifold3d") is None:
            raise RuntimeError("Install manifold3d for visible contact volume auditing")
    cfg = dict(
        contract=contract,
        rate=rate,
        floor=floor_z,
        context=context,
        trace=trace or volume,
        audit_volume=volume,
        overlap_limit_mm3=overlap_limit_mm3,
    )
    if _transport_only:
        if not context or floor_z is None or not trace or not volume or (_mount and "entry" in _mount):
            raise ValueError("Transport requires the recorded scene and complete measurements")
        cfg["transport_only"] = True
    if _mount is not None:
        if not context or not trace or not _mount.get("intervals"):
            raise ValueError("Require full mounted replay context and trace")
        cfg["mount"] = _mount
    exe = resolve_runtime_paths(blender_bin).blender_bin
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        request = work / "request.json"
        request.write_text(json.dumps(cfg, allow_nan=False))
        cmd = [
            exe,
            "--background",
            "--threads",
            "1",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            str(path),
            "--python",
            str(Path(__file__).with_name("blender_audit.py")),
            "--",
            "--pickup-request",
            str(request),
        ]
        proc = subprocess.run(cmd, env=build_headless_blender_env(exe), timeout=timeout, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"Pickup validation failed: {proc.stderr[-800:]} {proc.stdout[-1200:]}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Parent changed during pickup validation")
        report = work / "pickup.json"
        result = json.loads(report.read_text())
        if overlap_limit_mm3 is not None:
            for row in result["records"]:
                row["verified_transport"] = row["verified_pickup"] = row["seated_pickup"] = None
                if "contact_surfaces" in row:
                    stats = _pickup_overlap(row, overlap_limit_mm3)
                    row["contact_volume"] = stats
                    if _transport_only:
                        if "travel_window" not in row or row.get("passed") is not None:
                            raise ValueError("Expected transport-only replay")
                        row["transport_audit"] = _mount_audit(row, contract, overlap_limit_mm3)
                        row["travel_result"] = _travel_result(row, _mount is not None)
                    elif _mount is not None:
                        row["mount_audit"] = _mount_audit(row, contract, overlap_limit_mm3)
                    if "synthetic_entry" in row:
                        row["entry_audit"] = _audit_entry(row, contract, overlap_limit_mm3)
                    elif not _transport_only and context and stats["complete"] and row["status"] == "evaluated":
                        floor_ok = row.get("floor_clearance", {}).get("clear", floor_z is None)
                        row["verified_transport"] = bool(row["passed"] and stats["clear"] and floor_ok)
                        if row["started_open"]:
                            row["verified_pickup"] = row["verified_transport"]
                            seating = stats["seating"]
                            if seating is not None:
                                row["seated_pickup"] = bool(row["verified_pickup"] and seating["both_before_lift"])
                    row.pop("contact_surfaces")
                    if not trace:
                        row.pop("poses")
                        row.pop("reference_mm")
        if _mount is not None:
            cfg["mount"] = dict(
                intervals=_mount["intervals"],
                finger_mass_kg=0.12,
                initial_settle=4,
                calibrated=bool(_mount.get("calibration")),
            )
            if "entry" in _mount:
                cfg["approach"] = dict(synthetic=True, braking=_mount["entry"])
        cfg["trace"] = trace
        result.update(blend_sha256=digest, settings=cfg, threads=1)
        report.write_text(json.dumps(result, allow_nan=False))
        report.replace(dest)
    return result


def _audit_entry(row, contract, limit):
    """Include the remaining cross-group pairs and every actor against the support."""
    owners = {name: i for i, group in enumerate(contract["groups"]) for name in group}
    names = row["roles"]
    results = [row["contact_volume"], *row["mount_audit"]["links"]]
    for j in range(3, len(names)):
        ids = [j] + [b for b in range(j + 1, len(names)) if owners[names[b]] != owners[names[j]]]
        req = dict(
            roles=[names[i] for i in ids],
            poses=[[pose[i] for i in ids] for pose in row["poses"]],
            contact_surfaces=[row["contact_surfaces"][i] for i in ids],
            first=row["first"],
            support_box=row["support_box"],
        )
        results.append(_pickup_overlap(req, limit))
    complete = all(r["complete"] for r in results)
    hits = set().union(*(r["poses_above"] for r in results))
    # An intermediate lift may end away from the floor. Only test a declared floor landing.
    landed = abs(row["desired_bottom_mm"][-1]) <= 0.5
    end = row["bottom_mm"][-1]
    clearance = not landed or 0 <= end <= 0.50
    return dict(
        synthetic=True,
        complete=complete,
        above=len(hits),
        poses_above=sorted(hits),
        peak_mm3=max((r["peak_mm3"] or 0.0) for r in results) if complete else None,
        floor_landing=landed,
        end_height_mm=end,
        clear=bool(
            row["mount_audit"]["controlled"]
            and row["contact_volume"]["seating"]["open_start"]
            and complete
            and not hits
            and clearance
        ),
        other_pairs=[
            dict(actor=names[i], unmeasurable=r["unmeasurable"], pairs=[p for p in r["pairs"] if p["peak_mm3"] > 0])
            for i, r in enumerate(results[3:], 3)
        ],
    )


def _entry_brake(row):
    """Preserve final time and target. Brake the whole assembly just before the first floor touch."""
    h = np.asarray(row["bottom_mm"])
    target = np.asarray(row["desired_bottom_mm"])
    ref = np.asarray(row["reference_mm"])
    if abs(target[-1]) > 0.5 or h[-1] >= 0 or max(target) < 10:
        return None
    last = int(np.flatnonzero(target >= 3.0)[-1])
    if len(h) - last > 0.35 * row["rate"] or np.linalg.norm(ref[last, :2] - ref[-1, :2]) > 10:
        return None
    stop = last + int(np.argmax(h[last:] < 0.30))
    if stop <= row["first"]:
        return None
    return dict(stop=stop, offset_mm=float(np.clip(0.20 - h[last:].min(), 0.0, 2.0)))


def validate_grasp_entry(blend_path, out_dir, free, *, blender_bin=None, timeout=600.0):
    """Separate, counterfactual test of whether a closed assembly could have picked up the load.

    A half-second approach is added before the recorded segment. Only the two
    mounted fingers and the payload are active. The other collision actors
    retain their prescribed motions. This never gives credit for an observed
    closure. Retain the first attempt when testing a floor correction.
    """
    path = Path(blend_path).resolve()
    root = Path(out_dir).resolve()
    cfg = free["settings"]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    checks = _preclosed_windows(free, cfg["contract"], sha)
    intervals = [[r["grasp"], r["interval"]] for r in checks]
    if not intervals:
        return dict(synthetic=True, eligible=0, evaluated=0, controlled=0, segments=[])
    limit = cfg["overlap_limit_mm3"]
    if limit is None or not np.isfinite(limit) or limit < 0:
        raise ValueError("Missing visible volume limit")

    def probe(stage, brake):
        result = validate_pickup(
            path,
            root / stage,
            cfg["contract"],
            blender_bin=blender_bin,
            timeout=timeout,
            rate=240,
            floor_z=cfg["floor"],
            context=True,
            trace=True,
            overlap_limit_mm3=limit,
            _mount=dict(intervals=intervals, entry=brake),
        )
        if result["blend_sha256"] != sha:
            raise RuntimeError("The tested scene changed during approach")
        for r in result["records"]:
            if "entry_audit" not in r:
                continue
            prev = next(p for p in free["records"] if p["grasp"] == r["grasp"] and p.get("interval") == r["interval"])
            lead = r["settling"] + r["synthetic_entry"]["samples"]
            if "reference_mm" in prev and not np.allclose(
                prev["reference_mm"], r["reference_mm"][lead:], rtol=0, atol=1e-4
            ):
                raise ValueError("Target changed between original and synthetic replay")
        return result

    initial = probe("arrival", {})
    adjustment = {}
    for r in initial["records"]:
        if "entry_audit" not in r:
            continue
        change = _entry_brake(r)
        if change:
            adjustment[f"{r['grasp']}/{r['interval']}"] = change
    measured = probe("landing", adjustment) if adjustment else initial
    rows = []
    for r in measured["records"]:
        if "entry_audit" not in r:
            continue
        rows.append(
            dict(
                grasp=r["grasp"],
                interval=r["interval"],
                span=[r["start"], r["end"]],
                drift_mm=r["max_drift_mm"],
                angle_deg=r["max_angle_deg"],
                direct=r["passed"],
                entry=r["synthetic_entry"],
                seating=r["contact_volume"]["seating"],
                result=r["entry_audit"],
            )
        )
    return dict(
        synthetic=True,
        blend_sha256=sha,
        eligible=len(intervals),
        evaluated=len(rows),
        controlled=sum(t["result"]["clear"] for t in rows),
        stage="landing" if adjustment else "arrival",
        corrections=adjustment,
        segments=rows,
    )


def _contact_feedback(trace, contract, digest):
    """Convert a verified support-to-transfer replay to regularized native-frame residuals."""
    if trace.get("blend_sha256") != digest:
        raise ValueError("Stale pickup feedback")
    cfg = trace.get("settings", {})
    if not trace.get("context") or not cfg.get("context") or not cfg.get("trace"):
        raise ValueError("Feedback needs a full-environment trace")
    if any(cfg.get("contract", {}).get(k) != contract.get(k) for k in ("groups", "grasps", "windows")):
        raise ValueError("Pickup roles or times changed")
    rate = cfg["rate"]
    spans = []
    seen = set()
    for row in trace["records"]:
        if row.get("status") != "evaluated" or not row.get("started_open"):
            continue
        if not row.get("contact_volume", {}).get("complete") or not row.get("on_time"):
            continue
        i = row["grasp"]
        if i < 0 or i >= len(contract["grasps"]) or row["roles"][:3] != list(contract["grasps"][i]):
            raise ValueError("Inconsistent grasp in pickup record")
        w = np.asarray(contract["windows"][i])
        intervals = np.split(w, np.flatnonzero(np.diff(w) != 1) + 1)
        start, end, j = row["start"], row["end"], row["interval"]
        if j < 0 or j >= len(intervals) or not np.array_equal(intervals[j], np.arange(start, end + 1)):
            raise ValueError("Inconsistent pickup span")
        if (i, j) in seen:
            raise ValueError("Repeated pickup record")
        seen.add((i, j))
        n = end - start + 1
        if n < 4 or n > 2048 or start <= row["begin"]:
            continue
        first = row["first"]
        ratio, remainder = divmod(first, start - row["begin"])
        target = np.asarray(row["reference_mm"], dtype=float)
        actual = 100 * np.asarray([p[0]["xyz"] for p in row["poses"]], dtype=float)
        if (
            ratio < 1
            or remainder
            or row["rate"] != rate
            or actual.shape != (first + ratio * (n - 1) + 1, 3)
            or target.shape != actual.shape
            or not np.isfinite(actual).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Invalid replay sampling or coordinates")
        # Fit the residual on the native clock, preserving the pre-contact pose.
        # Average within half a knot on both sides to suppress contact chatter.
        weights = 1 - np.abs(np.arange(-ratio + 1, ratio)) / ratio
        error = target - actual
        if np.max(np.linalg.norm(error[first:], axis=1)) > 8.0 or row["max_angle_deg"] > 12.0:
            continue  # Gross misses require a new grasp, not a small feedback correction.
        padded = np.pad(error[first:], ((ratio - 1, ratio - 1), (0, 0)), mode="edge")
        y = np.array([np.convolve(v, weights / weights.sum(), mode="valid")[::ratio] for v in padded.T]).T
        delta = np.diff(np.eye(n), n=2, axis=0)
        lhs = np.eye(n) + 3.0 * delta.T @ delta
        y[0] = 0
        y[1:] = np.linalg.solve(lhs[1:, 1:], y[1:])
        spans.append(dict(grasp=i, start=start, end=end, errors_mm=y.tolist(), fps=rate / ratio))
    return spans


def _confinement_pairs(audit, groups):
    """Consider a persistently opposed body and an independent, otherwise unconstrained member."""
    from collections import Counter

    names = {n: len(g) for g in groups for n in g}
    history = [q["pair"] for q in _pair_history(audit)]
    if any(n not in names for pair in history for n in pair):
        raise ValueError("Unknown collision partner")
    count = Counter(n for pair in history for n in pair)
    steps = audit["substeps"]
    if steps <= 0:
        raise ValueError("Invalid substep count")
    frames = (audit["samples"] - 1) // steps + 1
    allowed = set()
    for row in audit.get("linked_surfaces", []):
        outer = row["target"]
        if row["tool"] not in names or outer not in names:
            raise ValueError("Unknown linkage")
        if row["crossing"] or row["bilateral_near"] != frames or row["moving_intervals"] < 1:
            continue
        for pair in history:
            if outer not in pair or row["tool"] in pair:
                continue
            inner = pair[1 - pair.index(outer)]
            if names[outer] == names[inner] == 1 and count[inner] == 1:
                allowed.add((outer, inner))
    return sorted(allowed) if len(allowed) == 1 else []


def _radial_rings(xyz, faces):
    """Verify actual regular coaxial rings, rather than approximating arbitrary meshes by circles."""
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    ij, hits = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if (hits != 2).any() or len(ij) * 2 != len(np.unique(edges, axis=0)):
        return None
    r = np.linalg.norm(xyz[:, :2], axis=1)
    h = xyz[:, 2]
    mask = np.ones(len(xyz), bool)
    labels = np.empty(len(xyz), int)
    n = None
    for i in range(256):
        ids = np.flatnonzero(mask)
        if not len(ids):
            break
        a = ids[0]
        members = ids[(abs(h[ids] - h[a]) < 0.001) & (abs(r[ids] - r[a]) < 0.001)]
        if len(members) < 16 or (n is not None and len(members) != n):
            return None
        n = len(members)
        phi = np.sort(np.arctan2(xyz[members, 1], xyz[members, 0]))
        if np.abs(np.diff(np.r_[phi, phi[0] + 2 * np.pi]) - 2 * np.pi / n).max() > 0.002:
            return None
        mask[members] = False
        labels[members] = i
    if mask.any() or n is None:
        return None
    angle = np.arctan2(xyz[:, 1], xyz[:, 0])
    turn = angle[ij[:, 0]] - angle[ij[:, 1]]
    if np.max(np.abs(np.arctan2(np.sin(turn), np.cos(turn)))) > 2 * np.pi / n + 0.002:
        return None
    # A connected closed meridian only, no internal webs or disconnected end pieces.
    graph = [set() for _ in range(labels.max() + 1)]
    for a, b in labels[ij]:
        if a != b:
            graph[a].add(b)
            graph[b].add(a)
    if min(map(len, graph)) != 2 or max(map(len, graph)) != 2:
        return None
    reached = {0}
    for _ in graph:
        reached.update(*(graph[u] for u in tuple(reached)))
    return n if len(reached) == len(graph) else None


def _clearance_disks(x, f, y, g, poses):
    n = _radial_rings(x, f)
    if n is None or not np.isfinite(poses).all() or np.ptp(poses[:, 1, 2]) > 0.01:
        return None
    rel = poses[:, 1] - poses[:, 0]
    h = x[:, 2]
    r = np.linalg.norm(x[:, :2], axis=1)
    low = rel[:, 2] + np.min(y[:, 2])
    high = rel[:, 2] + np.max(y[:, 2])
    if np.max(high) >= h.max() - 0.1 * np.ptp(h):
        return None

    def rising(v, t):
        i, j = t.ravel(), np.roll(t, 1, axis=1).ravel()
        ok = v[i, 2] > v[j, 2] + 0.001
        return i[ok], j[ok]

    i, j = rising(x, f)
    ea, eb = rising(y, g)
    limits = np.full(len(poses), np.inf)
    active = np.where((high > h.min() - 0.5) & (low < h.max() + 0.5))[0]
    rho = np.linalg.norm(y[:, :2], axis=1)
    tz = np.unique(np.round(h, 3))
    qy = np.unique(np.round(y[:, 2], 4))
    if len(qy) > 512 or len(tz) > 512:
        return None
    cache = {}
    for m in active:
        z = rel[m, 2]
        if round(z, 5) in cache:
            limits[m] = cache[round(z, 5)]
            continue
        # Test each change of slope. The inner inscribed radius bounds the wall
        # from below. Vertex radii interpolated on the member bound it from above.
        levels = np.unique(np.r_[tz, qy + z, low[m], high[m]])
        levels = levels[(levels >= max(h.min(), low[m]) - 0.002) & (levels <= min(h.max(), high[m]) + 0.002)]
        best = np.inf
        for height in levels:
            ii = (h[i] > height - 0.002) & (h[j] < height + 0.002)
            jj = (y[ea, 2] + z > height - 0.002) & (y[eb, 2] + z < height + 0.002)
            if not (np.any(ii) and np.any(jj)):
                continue
            u = np.clip((height - h[j[ii]]) / (h[i[ii]] - h[j[ii]]), 0.0, 1.0)
            wall = np.min(r[j[ii]] + (r[i[ii]] - r[j[ii]]) * u) * np.cos(np.pi / n)
            v = np.clip((height - z - y[eb[jj], 2]) / (y[ea[jj], 2] - y[eb[jj], 2]), 0.0, 1.0)
            breadth = np.max(rho[eb[jj]] + (rho[ea[jj]] - rho[eb[jj]]) * v)
            best = min(best, wall - breadth - 0.5)
        limits[m] = best
        cache[round(z, 5)] = best
    if len(active) < len(rel) // 3 or limits.min() <= 0:
        return None
    radial = np.linalg.norm(rel[:, :2], axis=1)
    danger = radial > limits
    if not danger.any() or danger[0] or danger[-1] or radial[active[0]] >= limits[active[0]]:
        return None
    if max(radial[active] / limits[active]) > 1.5:
        return None
    enclosed = (abs(low - h.min()) < 0.1 * np.ptp(y[:, 2])) & (high > h.min() + 0.9 * np.ptp(y[:, 2]))
    if not np.all(enclosed[danger]):
        return None
    return rel[:, :2], limits, enclosed


def _confinement_curve(rel, limit, inside, div):
    """A clamped cubic additive offset minimizing displacement, velocity and acceleration."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import binary_dilation
    from scipy.optimize import minimize

    n = (len(rel) - 1) // div + 1
    if n < 6 or (len(rel) - 1) % div or not np.isfinite(rel).all():
        return None
    radius = np.linalg.norm(rel, axis=1)
    start = np.maximum(0.0, radius - limit)
    init = (-rel * (start / np.maximum(radius, 1.0e-6))[:, None])[::div]
    t = np.arange(len(rel)) / div
    need = np.zeros(n, bool)
    need[np.flatnonzero(start > 0) // div] = True
    selected = np.where(binary_dilation(need, iterations=4) & inside[::div])[0]
    selected = selected[(selected > 0) & (selected < n - 1)]
    if not len(selected) or len(selected) > 256:
        return None
    spl = CubicSpline(np.arange(n), np.eye(n)[:, selected], axis=0, bc_type="clamped")
    basis = spl(t)
    relevant = np.where(np.isfinite(limit) & (np.abs(basis).max(1) > 1.0e-10))[0]
    speed = spl(t, nu=1)
    acc = spl(t, nu=2)
    system = (basis.T @ basis + 0.8 * speed.T @ speed + 6 * acc.T @ acc) / div

    def func(u):
        v = u.reshape(-1, 2)
        g = system @ v
        return 0.5 * np.sum(v * g), g.ravel()

    b = basis[relevant]
    rr = rel[relevant]
    ell = limit[relevant]

    def constraint(u):
        d = rr + b @ u.reshape(-1, 2)
        return ell - np.linalg.norm(d, axis=1)

    def jac(u):
        q = rr + b @ u.reshape(-1, 2)
        q = -q / np.maximum(1.0e-9, np.linalg.norm(q, axis=1)[:, None])
        return (q[:, None, :] * b[:, :, None]).reshape(len(q), -1)

    if not len(relevant):
        return None
    res = minimize(
        func,
        init[selected].ravel(),
        method="SLSQP",
        jac=True,
        constraints=[dict(type="ineq", fun=constraint, jac=jac)],
        options=dict(ftol=1.0e-8, maxiter=150),
    )
    if not res.success:
        return None
    delta = basis @ res.x.reshape(-1, 2)
    slope = (speed @ res.x.reshape(-1, 2))[::div]
    if not np.isfinite(delta).all() or np.max(np.linalg.norm(rel + delta, axis=1) - limit) > 0.001:
        return None
    move = np.linalg.norm(delta, axis=1)
    if np.any(move[~inside] > 0.01) or move.max() > 0.5 * limit.min():
        return None
    return dict(
        delta=delta[::div].tolist(),
        slope=slope.tolist(),
        info=dict(max_shift_mm=float(move.max()), required_mm=float(start.max()), samples=len(delta)),
    )


def _confinement_proposal(data):
    limits = _clearance_disks(data["x"], data["f"], data["y"], data["g"], data["poses"])
    if limits is not None:
        return _confinement_curve(*limits, int(data["substeps"]))
    return None


def _transit_events(audit, contract):
    """Find short intersections between a held root and an external body, in subframe ticks."""
    if audit.get("actor_groups") != contract["groups"] or audit.get("grasp_roles") != contract.get("grasps"):
        raise ValueError("Transit roles differ from replay")
    if audit.get("topology_changes") or audit.get("custom_clock", True):
        raise ValueError("Use native, fixed-topology transit evidence")
    groups = {n: j for j, g in enumerate(contract["groups"]) for n in g}
    windows = audit.get("windows", [])
    grasps = contract.get("grasps", [])
    steps = audit["substeps"]
    if (
        type(steps) is not int
        or steps < 2
        or not grasps
        or len(windows) != len(grasps)
        or windows != contract.get("windows")
    ):
        raise ValueError("Invalid grasp timeline")
    start = audit["start"]
    samples = audit["samples"]
    if type(start) is not int or type(samples) is not int or samples < 2 or (samples - 1) % steps:
        raise ValueError("Malformed transit clock")
    for tick, pairs in audit["events"]:
        if (
            type(tick) is not int
            or not 0 <= tick < samples
            or any(len(p) != 2 or not set(p) <= groups.keys() or p[0] == p[1] for p in pairs)
        ):
            raise ValueError("Invalid transit event")
    out = []
    for (target, a, b), frames in zip(grasps, windows, strict=True):
        if not {target, a, b} <= groups.keys() or len({target, a, b}) < 3:
            raise ValueError("Undeclared transit actor")
        if (
            any(type(t) is not int or not start <= t <= start + (samples - 1) // steps for t in frames)
            or sorted(set(frames)) != frames
        ):
            raise ValueError("Invalid transit frames")
        support = {}
        if (
            not frames
            or groups[a] != groups[b]
            or groups[a] == groups[target]
            or contract["groups"][groups[target]] != [target]
        ):
            continue
        for tick, pairs in audit["events"]:
            t = audit["start"] * steps + tick
            if not (t // steps in frames or (t + steps - 1) // steps in frames):
                continue
            for left, right in pairs:
                if target not in (left, right):
                    continue
                obstacle = left if right == target else right
                if groups[obstacle] in (groups[a], groups[target]):
                    continue
                support.setdefault(obstacle, set()).add(t)
        for obstacle, observed in support.items():
            ordered = sorted(observed)
            for seq in np.split(ordered, np.flatnonzero(np.diff(ordered) > 1) + 1):
                if len(seq) > steps * 8:
                    continue
                out.append(
                    dict(actors=[target, a, b], anchor=frames[0], obstacle=obstacle, ticks=[int(seq[0]), int(seq[-1])])
                )
    return out


def _preclosed_windows(trace, contract, digest):
    """Only use matched original motions. These segments never demonstrate closure."""
    if trace.get("blend_sha256") != digest:
        raise ValueError("Stale free-body observation")
    cfg = trace.get("settings", {})
    if cfg.get("transport_only"):
        raise ValueError("Transport-only evidence cannot establish closure")
    if (
        not trace.get("context")
        or not cfg.get("context")
        or cfg.get("rate") != 240
        or cfg.get("floor") is None
        or not np.isfinite(cfg["floor"])
        or "mount" in cfg
        or "approach" in cfg
    ):
        raise ValueError("Need the original full-environment replay and a declared support")
    for field in ("groups", "grasps", "windows"):
        if field not in contract or cfg.get("contract", {}).get(field) != contract[field]:
            raise ValueError("Pickup roles or times changed")
    owners = {name: i for i, group in enumerate(contract["groups"]) for name in group}
    spans = []
    seen = set()
    for row in trace["records"]:
        if row.get("status") != "evaluated" or row.get("started_open") is not False:
            continue
        if not row.get("contact_volume", {}).get("complete"):
            continue
        i, j = row["grasp"], row["interval"]
        if i < 0 or i >= len(contract["grasps"]) or (i, j) in seen or "synthetic_entry" in row:
            raise ValueError("Inconsistent pickup record")
        seen.add((i, j))
        names = contract["grasps"][i]
        if row["roles"][:3] != list(names) or set(row["roles"]) != set(owners):
            raise ValueError("Missing original collision participants")
        body, a, b = names
        if owners[a] != owners[b] or owners[a] == owners[body]:
            continue
        indices = np.array(contract["windows"][i])
        intervals = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        if j < 0 or j >= len(intervals) or not len(intervals[j]):
            raise ValueError("Invalid preclosed interval")
        if (row["start"], row["end"]) != (intervals[j][0], intervals[j][-1]):
            raise ValueError("Inconsistent preclosed span")
        spans.append(dict(grasp=i, interval=j, actors=names, anchor=row["start"]))
    return spans


def prepare_contact_geometry(
    blend_path: str | Path,
    out_dir: str | Path,
    contract: dict[str, Any],
    *,
    blender_bin: str | None = None,
    timeout: float = 180.0,
    layout_from: dict[str, Any] | None = None,
    joint_from: dict[str, Any] | None = None,
    joint_stops: bool = False,
    joint_seating: bool = False,
    bearing_clearance: bool = False,
    approach_from: dict[str, Any] | None = None,
    align_faces: bool = False,
    plan_clearance: bool = False,
    plan_carry: bool = False,
    position_tolerance_mm: float = 0.0,
    tilt_tolerance_deg: float = 0.0,
    connect_transfers: bool = False,
    transfer_plateau: float = 0.0,
    limit_overshoot: bool = False,
    floor_z: float | None = None,
    feedback_from: dict[str, Any] | None = None,
    slip_gain: float = 0.0,
    preload_mm: float = 0.0,
    links_from: dict[str, Any] | None = None,
    continuity: float = 0.0,
    enclosure_from: dict[str, Any] | None = None,
    transit_from: dict[str, Any] | None = None,
    transit_gap_mm: float | None = None,
    pad_fit_from: dict[str, Any] | None = None,
    pad_width_ratio: float | None = None,
) -> dict[str, Any]:
    """Prepare an isolated candidate for seam repair or support-aware rigid placement.

    Pass a matching run_interaction_pass() record to propose bounded rigid placements
    instead of shell conditioning. Re-run run_check4d() with the frozen contract and
    reject a new collision or support loss before accepting any placement.
    With joint_from and a matching audit, propose either a bounded end stop
    or a small carrier-frame seating offset for a rigid, single-axis joint.
    This uses projected envelopes. For matching cylindrical knuckles,
    bearing_clearance can cut a relief directly in the opposing visible surface.
    Verify the actual full scene afterwards.
    With approach_from provide the matching static hold report and the same roles and
    windows. Only the gripper is keyed. Optionally align opposed planar contact faces.
    Both the resulting approach and the moving hold need a separate free-body replay.
    The alignment assumes the two 0.15 mm collision margins used by the hold probe.
    After auditing that copy, plan_clearance or plan_carry proposes a separate route
    with limited placement changes or smooth shared vertical detours, respectively.
    For an uncertain grasp, reserve the translation and worst-case angular
    displacement at the farthest payload vertex while crossing other bodies.
    Only use floor_z for a known horizontal support in scene coordinates. Recheck the
    new full scene, including subframes and support, before considering promotion.
    On the audited result, connect_transfers joins abrupt open-jaw transfers outside
    the declared grips. limit_overshoot bounds interpolation on short closure
    segments with crossing-free endpoints. Always recheck native subframes.
    transfer_plateau is the fraction of each return spent at full clearance.

    An independent feedback proposal accepts a traced, environment-checked
    validate_pickup result for this exact file. slip_gain follows a fraction
    of tangential residuals. preload_mm is the inward installation adjustment
    of each opposing link. Neither proposal changes the load or its path.

    With links_from, use one audited pair of mesh islands to propose small
    rotations on new, additive shape channels. continuity regularizes velocity.
    This is a kinematic proposal only. It needs an independent sweep, attachment
    check and free-body replay. A co-moving pair has no observed closing event.

    With enclosure_from, require an audited, continuously opposed moving shell
    and an otherwise isolated internal actor. Propose a bounded planar correction
    to the inner path only, retaining the original keys and support height.
    The constraint is sampled. It does not certify contact or recover the hidden
    path from observations. Always audit the resulting file independently.

    With transit_from, a short collision with a separate obstacle can trigger
    a vertical detour for a rigid tool assembly. Only the parent translation is
    keyed. Explicitly declare cosmetic children in contract["visual_attachments"].
    Optionally fit the existing pair of arc pads to a faceted wall, at a measurable
    transit_gap_mm. Load meshes and the grip schedule remain fixed. Report error
    against both target paths. This never establishes pickup or sustained contact.
    Repeat full-scene, tool-only gravity and visible-volume checks before accepting.

    With pad_fit_from, use a matching validate_pickup report to propose
    contact faces on an initially closed rigid pair. transit_gap_mm sets
    the clearance. pad_width_ratio optionally sets total tangential reach
    relative to the smaller wall radius. Recheck the full scene, then
    validate approach and release independently of the authored playback.

    A conditioned shell still needs an independent volume and motion audit. In particular,
    welding a seam does not establish that the whole scene is free from intersections.
    """
    import shutil

    path = Path(blend_path).resolve()
    root = Path(out_dir).resolve()
    dest = root / "result.blend"
    if path == dest.resolve():
        raise ValueError("Use a separate output directory")
    names = sum(contract.get("groups", []), [])
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected nonempty disjoint groups")
    root.mkdir(exist_ok=True, parents=True)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    settings: dict[str, Any] = {"groups": contract["groups"]}
    if pad_width_ratio is not None and (pad_fit_from is None or not 0.2 <= pad_width_ratio <= 0.72):
        raise ValueError("Use a bounded width for a separate preclosed fit")
    if pad_fit_from is not None:
        if (
            any(
                x is not None
                for x in (
                    transit_from,
                    enclosure_from,
                    links_from,
                    layout_from,
                    joint_from,
                    approach_from,
                    feedback_from,
                )
            )
            or transit_gap_mm is None
        ):
            raise ValueError("Fit preclosed pairs independently with a stated clearance")
        settings.update(
            pad_fits=_preclosed_windows(pad_fit_from, contract, sha),
            seat_gap=transit_gap_mm,
            width_ratio=pad_width_ratio,
        )
    if transit_gap_mm is not None and (
        (transit_from is None and pad_fit_from is None) or not 0.1 <= transit_gap_mm <= 0.30
    ):
        raise ValueError("Use a bounded pad gap with audited transit evidence")
    if transit_from is not None:
        if any(
            x is not None for x in (enclosure_from, links_from, layout_from, joint_from, approach_from, feedback_from)
        ):
            raise ValueError("Evaluate transit proposals independently")
        if transit_from.get("blend_sha256") != sha:
            raise ValueError("Stale transit observations")
        attachments = contract.get("visual_attachments", [])
        if not isinstance(attachments, list) or any(not isinstance(n, str) or not n or n in names for n in attachments):
            raise ValueError("Visual attachments must be separate from collision actors")
        settings.update(
            transit=_transit_events(transit_from, contract),
            substeps=transit_from["substeps"],
            guard_mm=1.0,
            attachments=attachments,
            seat_gap=transit_gap_mm,
        )
    if enclosure_from is not None:
        if any(x is not None for x in (links_from, layout_from, joint_from, approach_from, feedback_from)):
            raise ValueError("Evaluate enclosure proposals independently")
        if enclosure_from.get("blend_sha256") != sha:
            raise ValueError("Stale enclosure observations")
        settings.update(observed_enclosures=_confinement_pairs(enclosure_from, contract["groups"]))
    if not 0 <= continuity <= 100 or (continuity and links_from is None):
        raise ValueError("Use bounded continuity on an audited link pair")
    if links_from is not None:
        if any(x is not None for x in (layout_from, joint_from, approach_from, feedback_from)):
            raise ValueError("Evaluate the link proposal independently")
        if links_from.get("blend_sha256") != sha:
            raise ValueError("Stale link observations")
        groups = {n: i for i, g in enumerate(contract["groups"]) for n in g}
        observations = links_from.get("linked_surfaces")
        if not observations or any(
            r["tool"] not in groups or r["target"] not in groups or groups[r["tool"]] == groups[r["target"]]
            for r in observations
        ):
            raise ValueError("Expected observed external link interactions")
        settings.update(link_evidence=observations, continuity=continuity)
    if not 0 <= slip_gain <= 1 or not 0 <= preload_mm <= 0.1:
        raise ValueError("Unsafe feedback gain or preload")
    if (feedback_from is not None) != bool(slip_gain or preload_mm):
        raise ValueError("Use an explicit correction and its pickup trace together")
    if feedback_from is not None:
        if any(x is not None for x in (layout_from, joint_from, approach_from)):
            raise ValueError("Separate contact feedback from other operations")
        settings.update(
            feedback=_contact_feedback(feedback_from, contract, sha),
            grasps=contract["grasps"],
            gain=slip_gain,
            preload=preload_mm,
        )
    if bool(joint_stops or joint_seating or bearing_clearance) != (joint_from is not None):
        raise ValueError("Joint repair requires its own observations and operation")
    if joint_from is not None:
        if layout_from is not None or approach_from is not None:
            raise ValueError("Separate joint proposals")
        if joint_from.get("blend_sha256") != sha:
            raise ValueError("Stale joint observations")
        pairs = [r["pair"] for r in _pair_history(joint_from) if r["native"]]
        if any(n not in names for pair in pairs for n in pair):
            raise ValueError("Undeclared joint part")
        settings.update(articulated=pairs, stop=joint_stops, seat=joint_seating, bore=bearing_clearance)
    if align_faces and approach_from is None:
        raise ValueError("Face alignment needs a grip report")
    if not np.isfinite(position_tolerance_mm) or position_tolerance_mm < 0 or not 0 <= tilt_tolerance_deg <= 90:
        raise ValueError("Invalid pose tolerances")
    if not plan_carry and (position_tolerance_mm or tilt_tolerance_deg):
        raise ValueError("Pose tolerances require carry planning")
    if not 0 <= transfer_plateau < 1 or (transfer_plateau and not connect_transfers):
        raise ValueError("Expected a plateau fraction in [0, 1) on a return transfer")
    if connect_transfers or limit_overshoot:
        if approach_from is None or plan_carry or plan_clearance or align_faces:
            raise ValueError("Join only after a separate grip or carry audit")
        signals = [
            (approach_from["start"] + tick / approach_from["substeps"], a, b)
            for tick, pairs in approach_from["events"]
            for a, b in pairs
        ]
        settings.update(
            connect=connect_transfers, straighten=limit_overshoot, signals=signals, plateau=transfer_plateau
        )
    if plan_carry or plan_clearance:
        if approach_from is None or align_faces:
            raise ValueError("Plan transfers from a separately audited approach")
        settings.update(
            clearance=plan_clearance,
            detour=plan_carry,
            floor=floor_z,
            offset_mm=position_tolerance_mm,
            tilt_deg=tilt_tolerance_deg,
        )
    if approach_from is not None:
        if layout_from is not None:
            raise ValueError("Separate geometry proposals")
        if approach_from.get("blend_sha256") != sha:
            raise ValueError("Stale approach observations")
        windows = approach_from["windows"]
        grips = contract.get("grasps", [])
        if "grasp_roles" in approach_from and approach_from["grasp_roles"] != grips:
            raise ValueError("Grasp roles differ from audit")
        if not grips or len(grips) != len(windows) or contract.get("windows") != windows:
            raise ValueError("Expected audited grasp windows")
        groups = {n: i for i, g in enumerate(contract["groups"]) for n in g}
        for (obj, a, b), times in zip(grips, windows, strict=True):
            if len({obj, a, b}) != 3 or not {obj, a, b}.issubset(groups) or groups[obj] in (groups[a], groups[b]):
                raise ValueError("Expected separate payload and contact pair")
            if any(type(t) is not int for t in times) or times != sorted(set(times)):
                raise ValueError("Invalid grasp windows")
        held = [p["grasp"] for p in approach_from["probes"] if p["held"]]
        settings.update(grasps=grips, windows=windows, held=held, align=align_faces)
    if layout_from is not None:
        if layout_from.get("blend_sha256") != sha:
            raise ValueError("Stale layout observations")
        records = _pair_history(layout_from)
        settings["persistent"] = [r["pair"] for r in records if r["samples"] >= 0.8 * layout_from["samples"]]
        if any(n not in names for pair in settings["persistent"] for n in pair):
            raise ValueError("Crossing outside the declared layout")
    exe = resolve_runtime_paths(blender_bin).blender_bin
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        request = work / "contract.json"
        request.write_text(json.dumps(settings, allow_nan=False))
        cmd = [
            exe,
            "--background",
            "--threads",
            "2",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            str(path),
            "--python",
            str(Path(__file__).with_name("blender_audit.py")),
            "--",
            "--geometry-request",
            str(request),
        ]
        if enclosure_from is not None:
            changes = {}
            if settings["observed_enclosures"]:
                capture = subprocess.run(
                    cmd, env=build_headless_blender_env(exe), timeout=timeout, capture_output=True, text=True
                )
                if capture.returncode:
                    raise RuntimeError(f"Motion extraction failed: {capture.stderr[-800:]} {capture.stdout[-1200:]}")
                if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                    raise RuntimeError("Parent changed during enclosure proposal")
                captured = json.loads((work / "enclosures.json").read_text())
                for name, entry in captured.items():
                    item = work / entry["file"]
                    if item.parent != work or (entry["outer"], name) not in settings["observed_enclosures"]:
                        raise ValueError("Unexpected motion data")
                    with np.load(item, allow_pickle=False) as data:
                        result = _confinement_proposal(data)
                    if result:
                        result["info"]["outer"] = entry["outer"]
                        changes[name] = result
            request.write_text(json.dumps(dict(confined_motion=changes), allow_nan=False))
        proc = subprocess.run(cmd, env=build_headless_blender_env(exe), timeout=timeout, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"Geometry preparation failed: {proc.stderr[-800:]} {proc.stdout[-1200:]}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise RuntimeError("Parent changed during geometry preparation")
        records = json.loads((work / "geometry.json").read_text())
        if not any(r["changed"] for r in records.values()):
            shutil.copyfile(path, work / "result.blend")
        result = dict(
            operation="contact_fit"
            if pad_fit_from is not None
            else "transit"
            if transit_from is not None
            else "confinement"
            if enclosure_from is not None
            else "links"
            if links_from is not None
            else "feedback"
            if feedback_from is not None
            else "articulation"
            if joint_from is not None
            else "return"
            if connect_transfers or limit_overshoot
            else "transport"
            if plan_carry or plan_clearance
            else ("approach" if approach_from is not None else ("layout" if layout_from is not None else "shell")),
            parent_sha256=sha,
            records=records,
            blend_sha256=hashlib.sha256((work / "result.blend").read_bytes()).hexdigest(),
        )
        (work / "geometry.json").write_text(json.dumps(result, allow_nan=False))
        (work / "result.blend").replace(dest)
        (work / "geometry.json").replace(root / "geometry.json")
    return result
