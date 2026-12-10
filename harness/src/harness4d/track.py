"""On-demand multi-turn sub-part or region tracking (`track4d`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .foreground import SalientMaskFn, estimate_foreground_masks
from .observe import _propagate_mask_and_points, lift_entity_to_4d, read_video_rgb_frames


def track_region_on_demand(
    video_path: str | Path,
    ref_dir: str | Path,
    *,
    name: str,
    frame_idx: int = 0,
    box_xyxy: list[float] | None = None,
    point_uv: list[float] | None = None,
    foreground_mode: str = "auto",
    salient_fn: SalientMaskFn | None = None,
    prefer_gpu: bool = False,
) -> dict[str, Any]:
    """Track a prompted 2D box or point across the clip and lift it with cached 3D pointmaps."""
    r_dir = Path(ref_dir)
    meta = json.loads((r_dir / "scene_ref.json").read_text(encoding="utf-8"))
    h_work, w_work = meta["working_hw"]
    w_orig, h_orig = meta["resolution_wh"]

    frames_rgb, _, _ = read_video_rgb_frames(Path(video_path), max_side=max(h_work, w_work))
    t_len = len(frames_rgb)
    f_clamped = int(np.clip(frame_idx, 0, t_len - 1))

    seed_mask = np.zeros((h_work, w_work), dtype=bool)
    if box_xyxy is not None and len(box_xyxy) == 4:
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.05:
            px0, px1 = int(round(x0 * w_work)), int(round(x1 * w_work))
            py0, py1 = int(round(y0 * h_work)), int(round(y1 * h_work))
        else:
            px0 = int(round(x0 * w_work / max(1, w_orig)))
            px1 = int(round(x1 * w_work / max(1, w_orig)))
            py0 = int(round(y0 * h_work / max(1, h_orig)))
            py1 = int(round(y1 * h_work / max(1, h_orig)))
        px0, px1 = max(0, min(px0, px1)), min(w_work, max(px0, px1))
        py0, py1 = max(0, min(py0, py1)), min(h_work, max(py0, py1))

        fg_all = estimate_foreground_masks(
            frames_rgb[f_clamped : f_clamped + 1],
            mode=foreground_mode,
            salient_fn=salient_fn,
        )[0]
        roi_fg = fg_all[py0:py1, px0:px1]
        if int(np.sum(roi_fg)) >= 16:
            seed_mask[py0:py1, px0:px1] = roi_fg
        elif (px1 - px0) >= 4 and (py1 - py0) >= 4:
            gc_mask = np.zeros((h_work, w_work), np.uint8)
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    frames_rgb[f_clamped],
                    gc_mask,
                    (px0, py0, max(2, px1 - px0), max(2, py1 - py0)),
                    bgd,
                    fgd,
                    3,
                    cv2.GC_INIT_WITH_RECT,
                )
                seed_mask = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
            except Exception:
                seed_mask[py0:py1, px0:px1] = True
    elif point_uv is not None and len(point_uv) == 2:
        u_in, v_in = float(point_uv[0]), float(point_uv[1])
        pu = int(round(u_in * w_work)) if u_in <= 1.05 else int(round(u_in * w_work / max(1, w_orig)))
        pv = int(round(v_in * h_work)) if v_in <= 1.05 else int(round(v_in * h_work / max(1, h_orig)))
        pu, pv = int(np.clip(pu, 0, w_work - 1)), int(np.clip(pv, 0, h_work - 1))
        seed_col = frames_rgb[f_clamped, pv, pu].astype(np.float32)
        col_dist = np.linalg.norm(frames_rgb[f_clamped].astype(np.float32) - seed_col[None, None, :], axis=-1)
        cand = col_dist < 38.0
        _, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        if labels[pv, pu] > 0:
            seed_mask = labels == labels[pv, pu]
        else:
            radius = max(8, min(h_work, w_work) // 16)
            seed_mask[max(0, pv - radius) : min(h_work, pv + radius), max(0, pu - radius) : min(w_work, pu + radius)] = True
    else:
        raise ValueError("Provide `box_xyxy` or `point_uv` for `track_region_on_demand`.")

    with np.load(r_dir / "scene_ref.npz", allow_pickle=False) as data:
        pts_world = data["pointmaps_world"].astype(np.float32)
        conf_map = data["pointmaps_conf"].astype(np.float32)
        c2w_bl = data["camera_c2w"].astype(np.float64)

    masks_e, tracks_uv, vis_uv, tracker_used = _propagate_mask_and_points(
        frames_rgb, f_clamped, seed_mask, prefer_gpu=prefer_gpu
    )
    safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in name).strip("_") or "part_track"
    arrs, summary = lift_entity_to_4d(safe_name, masks_e, tracks_uv, vis_uv, pts_world, conf_map, c2w_bl)

    tracks_dir = r_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    out_npz = tracks_dir / f"{safe_name}.npz"
    np.savez_compressed(out_npz, **arrs)

    vis_indices = sorted({0, f_clamped, t_len // 2, t_len - 1})
    while len(vis_indices) < min(4, t_len):
        for ci in range(t_len):
            if ci not in vis_indices:
                vis_indices.append(ci)
                break
        vis_indices.sort()

    pw, ph = 256, 192
    strip = Image.new("RGB", (pw * len(vis_indices), ph), (20, 20, 20))
    for i, fi in enumerate(vis_indices[:4]):
        im = frames_rgb[fi].copy()
        if np.any(masks_e[fi]):
            cnts, _ = cv2.findContours(masks_e[fi].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnts, -1, (40, 230, 120), 2)
        for ki in range(len(tracks_uv)):
            if vis_uv[ki, fi]:
                u, v = int(round(float(tracks_uv[ki, fi, 0]))), int(round(float(tracks_uv[ki, fi, 1])))
                cv2.circle(im, (u, v), 3, (255, 210, 40), -1)
        pil_p = Image.fromarray(im).resize((pw, ph), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(pil_p)
        state_lbl = "VIS" if arrs["visible"][fi] else "OCC"
        draw.rectangle([4, 4, 140, 22], fill=(15, 15, 15))
        color = (80, 255, 150) if arrs["visible"][fi] else (255, 110, 110)
        draw.text((8, 6), f"f={fi} [{state_lbl}] {safe_name}", fill=color)
        strip.paste(pil_p, (i * pw, 0))

    verify_jpg = tracks_dir / f"{safe_name}_verify.jpg"
    strip.save(verify_jpg, quality=88)

    summary["tracker"] = tracker_used
    summary["npz_path"] = str(out_npz)
    summary["verify_image"] = str(verify_jpg)
    return summary
