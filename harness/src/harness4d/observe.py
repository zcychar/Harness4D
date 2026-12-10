"""4D visual and motion reference extractor (`obs4d`).

Design principles:
1. Honest uncertainty: erode depth-discontinuity edges to strip flying pixels; mark occluded frames
   explicitly as `NaN` rather than interpolating unverified coordinates; fall back cleanly when
   support-plane evidence is weak.
2. Visual verification first: emits overlay sheets (`ref_overview.jpg` and `event_sheet.jpg`) so the
   agent can inspect masks, tracks, and sampled frames directly.
3. Domain-general: exposes only universal geometric and kinematic summaries plus configurable
   event-window sampling (`base_frames` + `extra_frames`).
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .config import EventSamplingConfig, resolve_runtime_paths
from .foreground import SalientMaskFn, estimate_foreground_masks, route_foreground_masks
from .ref4d_io import DEFAULT_FOVY_DEG, intrinsics_to_fovy_deg, opencv_cam_to_blender_matrix_world

PALETTE_RGB = [
    (230, 57, 70),
    (29, 133, 225),
    (42, 157, 143),
    (244, 162, 97),
    (155, 93, 229),
    (233, 196, 106),
    (0, 180, 216),
    (255, 107, 107),
]


# ---------------------------------------------------------------------------
# 1. Video decoding & temporal motion landmark analysis
# ---------------------------------------------------------------------------


def read_video_rgb_frames(video_path: Path, max_side: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Decode video into `(T, H, W, 3)` uint8 RGB array, `fps`, and `(orig_W, orig_H)`."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frames_rgb: list[np.ndarray] = []
    fps = 8.0
    orig_wh = (640, 480)

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps_val > 0.5:
            fps = fps_val
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w0 > 0 and h0 > 0:
            orig_wh = (w0, h0)
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()

    if not frames_rgb:
        try:
            import imageio.v3 as iio

            raw = iio.imread(video_path)
            if raw.ndim == 4:
                frames_rgb = [np.asarray(f[..., :3], dtype=np.uint8) for f in raw]
                orig_wh = (frames_rgb[0].shape[1], frames_rgb[0].shape[0])
        except Exception:
            pass

    if not frames_rgb:
        raise RuntimeError(f"Failed to decode any frames from {video_path}")

    h, w = frames_rgb[0].shape[:2]
    orig_wh = (w, h)
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 0.999:
        nh = max(32, int(round(h * scale / 8.0)) * 8)
        nw = max(32, int(round(w * scale / 8.0)) * 8)
        frames_rgb = [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames_rgb]

    return np.stack(frames_rgb, axis=0), fps, orig_wh


def detect_motion_landmarks(frames_rgb: np.ndarray) -> dict[str, Any]:
    """Compute optical-flow motion energy curve and extract key phase/inflection timestamps."""
    t_len = len(frames_rgb)
    if t_len <= 1:
        return {
            "motion_energy": [0.0],
            "peak_motion_frames": [0],
            "inflection_frames": [0],
            "active_intervals": [],
        }

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
    energies = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len - 1):
        flow = cv2.calcOpticalFlowFarneback(
            grays[t], grays[t + 1], None, 0.5, 2, 13, 2, 5, 1.1, 0
        )
        mag = np.hypot(flow[..., 0], flow[..., 1])
        energies[t] = float(np.percentile(mag, 95))
    energies[-1] = energies[-2]

    accel = np.abs(np.gradient(energies))
    min_sep = max(2, t_len // 8)

    def _pick_peaks(score: np.ndarray, k: int = 3) -> list[int]:
        order = np.argsort(-score)
        chosen: list[int] = []
        for idx in order:
            i = int(idx)
            if score[i] <= 1e-3:
                break
            if all(abs(i - c) >= min_sep for c in chosen):
                chosen.append(i)
            if len(chosen) >= k:
                break
        return sorted(chosen)

    peaks = _pick_peaks(energies, k=3)
    inflections = _pick_peaks(accel, k=3)

    thresh = max(0.35, 0.20 * float(np.max(energies)))
    active_mask = energies >= thresh
    intervals: list[list[int]] = []
    in_seg = False
    s_idx = 0
    for idx, val in enumerate(active_mask):
        if val and not in_seg:
            in_seg = True
            s_idx = idx
        elif not val and in_seg:
            in_seg = False
            intervals.append([s_idx, idx - 1])
    if in_seg:
        intervals.append([s_idx, t_len - 1])

    return {
        "motion_energy": [round(float(x), 4) for x in energies],
        "peak_motion_frames": peaks,
        "inflection_frames": inflections,
        "active_intervals": intervals,
    }


# ---------------------------------------------------------------------------
# 2. Depth hygiene & honest support-plane alignment
# ---------------------------------------------------------------------------


def erode_depth_discontinuities(
    depth: np.ndarray,
    mask: np.ndarray,
    conf: np.ndarray | None = None,
    grad_thresh: float = 0.045,
    conf_thresh: float = 0.25,
    radius: int = 4,
) -> np.ndarray:
    """Strip flying pixels at depth discontinuities and mask borders."""
    d = np.asarray(depth, dtype=np.float32)
    finite_d = np.where(np.isfinite(d), d, 0.0)
    gx = cv2.Sobel(finite_d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(finite_d, cv2.CV_32F, 0, 1, ksize=3)
    jump = np.hypot(gx, gy) > (grad_thresh * np.maximum(np.abs(finite_d), 0.1) * 4.0)

    valid = np.asarray(mask, dtype=bool) & np.isfinite(d) & (d > 0.05) & (~jump)
    if conf is not None:
        valid &= np.asarray(conf, dtype=np.float32) >= conf_thresh

    if radius > 0 and np.any(valid):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        eroded = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)
        # Keep un-eroded interior if object is tiny (< 25 px) so thin rods aren't wiped to zero
        if int(eroded.sum()) >= 12:
            valid = eroded
    return valid


def fit_and_align_support_plane(
    pointmaps_raw: np.ndarray,
    camera_c2w_raw: np.ndarray,
    static_bg_mask: np.ndarray,
    fg_mask: np.ndarray,
    rng_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Align raw OpenCV-world pointmaps `(T, H, W, 3)` and OpenCV cameras `(T, 4, 4)` into canonical Blender world.

    First maps initial camera frame `(X right, Y down, Z forward)` into canonical horizontal world
    `(+X right, +Y forward, +Z up)` centered around foreground median depth. Then attempts RANSAC
    horizontal support-plane alignment on `static_bg_mask` points:
      - If strong planar support exists, aligns plane normal -> `+Z` and plane height -> `z = 0.0`.
      - If weak/absent (e.g. uniform backdrop or mid-air shot), preserves camera-level
        coordinates and explicitly reports `support_plane_status = "uncertain"`.
    """
    pts = np.asarray(pointmaps_raw, dtype=np.float64)
    cams = np.asarray(camera_c2w_raw, dtype=np.float64)

    # Express everything relative to camera 0 first, then map CV (+X, +Y down, +Z fwd) -> World (+X, +Y fwd, +Z up)
    cam0_inv = np.linalg.inv(cams[0])
    r_cv_to_world = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_init = r_cv_to_world @ cam0_inv

    def _apply_se3(tf: np.ndarray, p_grid: np.ndarray, c_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rot = tf[:3, :3]
        trans = tf[:3, 3]
        p_out = np.einsum("ij,...j->...i", rot, p_grid) + trans
        c_out = np.einsum("ij,tjk->tik", tf, c_mats)
        return p_out, c_out

    pts_w, cams_w = _apply_se3(t_init, pts, cams)

    # Recenter XY around foreground median at early frames so scene sits near origin (0, 0, z)
    fg_valid = np.asarray(fg_mask, dtype=bool) & np.all(np.isfinite(pts_w), axis=-1)
    if np.any(fg_valid):
        fg_pts = pts_w[fg_valid]
        med_xy = np.median(fg_pts[:, :2], axis=0)
        min_fg_z = float(np.percentile(fg_pts[:, 2], 5))
    else:
        valid_all = np.all(np.isfinite(pts_w), axis=-1)
        fg_pts = pts_w[valid_all] if np.any(valid_all) else np.zeros((1, 3))
        med_xy = np.median(fg_pts[:, :2], axis=0)
        min_fg_z = float(np.percentile(fg_pts[:, 2], 10))

    t_center = np.eye(4, dtype=np.float64)
    t_center[0, 3] = -float(med_xy[0])
    t_center[1, 3] = -float(med_xy[1])
    pts_w, cams_w = _apply_se3(t_center, pts_w, cams_w)

    # Attempt RANSAC plane fit on static background points
    bg_valid = np.asarray(static_bg_mask, dtype=bool) & np.all(np.isfinite(pts_w), axis=-1)
    bg_pts = pts_w[bg_valid]

    rng = np.random.default_rng(rng_seed)
    plane_info: dict[str, Any] = {
        "support_plane_status": "uncertain",
        "support_z": None,
        "ransac_inlier_ratio": 0.0,
        "tilt_deg": 0.0,
    }

    if len(bg_pts) >= 600:
        sample_n = min(len(bg_pts), 4000)
        sub = bg_pts[rng.choice(len(bg_pts), size=sample_n, replace=False)]
        best_inliers = 0
        best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best_d = 0.0

        for _ in range(120):
            tri = sub[rng.choice(sample_n, size=3, replace=False)]
            v1 = tri[1] - tri[0]
            v2 = tri[2] - tri[0]
            n = np.cross(v1, v2)
            norm = float(np.linalg.norm(n))
            if norm < 1e-6:
                continue
            n /= norm
            if n[2] < 0:
                n = -n
            # Reject steep wall planes (> 40 deg from camera-up +Z)
            if n[2] < math.cos(math.radians(40.0)):
                continue
            d = -float(np.dot(n, tri[0]))
            dists = np.abs(sub @ n + d)
            inliers = int(np.sum(dists < 0.025))
            if inliers > best_inliers:
                best_inliers = inliers
                best_normal = n
                best_d = d

        inlier_ratio = float(best_inliers) / float(sample_n)
        if inlier_ratio >= 0.45 and best_inliers >= 300:
            inlier_mask = np.abs(sub @ best_normal + best_d) < 0.025
            inlier_pts = sub[inlier_mask]
            centroid = np.mean(inlier_pts, axis=0)
            _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
            n_ref = vt[-1]
            if n_ref[2] < 0:
                n_ref = -n_ref
            tilt_deg = float(math.degrees(math.acos(np.clip(n_ref[2], -1.0, 1.0))))
            if tilt_deg <= 40.0:
                # Build minimal rotation aligning n_ref -> [0, 0, 1]
                z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                axis = np.cross(n_ref, z_axis)
                sin_a = float(np.linalg.norm(axis))
                cos_a = float(np.dot(n_ref, z_axis))
                if sin_a > 1e-6:
                    k = axis / sin_a
                    kx = np.array(
                        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
                        dtype=np.float64,
                    )
                    r_align = np.eye(3) + sin_a * kx + (1.0 - cos_a) * (kx @ kx)
                else:
                    r_align = np.eye(3, dtype=np.float64)

                z_plane = float((r_align @ centroid)[2])
                t_plane = np.eye(4, dtype=np.float64)
                t_plane[:3, :3] = r_align
                t_plane[2, 3] = -z_plane
                pts_w, cams_w = _apply_se3(t_plane, pts_w, cams_w)
                plane_info = {
                    "support_plane_status": "calibrated_z0",
                    "support_z": 0.0,
                    "ransac_inlier_ratio": round(inlier_ratio, 3),
                    "tilt_deg": round(tilt_deg, 2),
                }
                return pts_w.astype(np.float32), cams_w, plane_info

    # Fallback when planar support is absent or unobservable (e.g. uniform backdrop or mid-air shot):
    # Shift Z gently so lowest early foreground sits near z=0.0 without claiming a calibrated floor plane.
    t_shift_z = np.eye(4, dtype=np.float64)
    t_shift_z[2, 3] = -float(min_fg_z)
    pts_w, cams_w = _apply_se3(t_shift_z, pts_w, cams_w)
    return pts_w.astype(np.float32), cams_w, plane_info


# ---------------------------------------------------------------------------
# 3. Pluggable 3D Pointmap & 2D Segmentation/Tracking Backends
# ---------------------------------------------------------------------------


def _predict_pointmaps_and_cameras(
    frames_rgb: np.ndarray,
    fg_union_mask: np.ndarray,
    prefer_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
    """Return `(pointmaps_cv (T,H,W,3), conf (T,H,W), camera_c2w_cv (T,4,4), fovy_deg, backend_name)`."""
    t_len, h, w, _ = frames_rgb.shape
    paths = resolve_runtime_paths()
    os.environ.setdefault("HF_HOME", str(paths.hf_home))
    os.environ.setdefault("TORCH_HOME", str(paths.torch_home))

    if prefer_gpu:
        try:
            import torch
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            if device != "cpu" or os.environ.get("HARNESS4D_FORCE_VGGT") == "1":
                dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
                if device == "cpu":
                    dtype = torch.float32
                model_id = os.environ.get("HARNESS4D_VGGT_ID", "facebook/VGGT-1B")
                model = VGGT.from_pretrained(model_id).to(device).eval()

                # VGGT expects (1, T, 3, H_in, W_in) divisible by 14 in [0, 1]
                h14 = max(140, (h // 14) * 14)
                w14 = max(140, (w // 14) * 14)
                resized = np.stack([cv2.resize(f, (w14, h14), interpolation=cv2.INTER_LINEAR) for f in frames_rgb], axis=0)
                inp = torch.from_numpy(resized).permute(0, 3, 1, 2).float().div(255.0).unsqueeze(0).to(device)

                with torch.no_grad():
                    if device == "cuda":
                        with torch.cuda.amp.autocast(dtype=dtype):
                            preds = model(inp)
                    else:
                        preds = model(inp)

                extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], (h14, w14))
                extri_np = extri[0].float().cpu().numpy()  # (T, 3, 4) world-to-cam
                intri_np = intri[0].float().cpu().numpy()  # (T, 3, 3)
                pts_raw = preds["world_points"][0].float().cpu().numpy()  # (T, h14, w14, 3)
                conf_raw = preds["world_points_conf"][0].float().cpu().numpy()  # (T, h14, w14)

                # Upsample pointmaps & confidence back to (h, w)
                pts_full = np.stack(
                    [cv2.resize(pts_raw[t], (w, h), interpolation=cv2.INTER_NEAREST) for t in range(t_len)],
                    axis=0,
                )
                conf_full = np.stack(
                    [cv2.resize(conf_raw[t], (w, h), interpolation=cv2.INTER_LINEAR) for t in range(t_len)],
                    axis=0,
                )
                # Convert raw conf (often >=1 in VGGT) to normalized [0, 1]
                c_norm = 1.0 - 1.0 / np.maximum(conf_full, 1.0)
                if np.max(c_norm) < 1e-3:
                    c_norm = np.clip(conf_full, 0.0, 1.0)

                c2w = np.repeat(np.eye(4, dtype=np.float64)[None, ...], t_len, axis=0)
                for t in range(t_len):
                    w2c = np.eye(4, dtype=np.float64)
                    w2c[:3, :4] = extri_np[t]
                    c2w[t] = np.linalg.inv(w2c)

                fy = float(np.median(intri_np[:, 1, 1])) * (float(h) / float(h14))
                fovy_deg = intrinsics_to_fovy_deg(fy, h)

                # Normalize arbitrary monocular scale so initial foreground median depth is unit-friendly (1.5 m)
                cam0_pos = c2w[0, :3, 3]
                fg0 = fg_union_mask[0]
                if np.any(fg0):
                    med_dist = float(np.median(np.linalg.norm(pts_full[0][fg0] - cam0_pos[None, :], axis=-1)))
                else:
                    med_dist = float(np.median(np.linalg.norm(pts_full[0].reshape(-1, 3) - cam0_pos[None, :], axis=-1)))
                if med_dist > 1e-3:
                    scale_factor = 1.5 / med_dist
                    pts_full = pts_full * scale_factor
                    c2w[:, :3, 3] *= scale_factor

                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
                return pts_full.astype(np.float32), c_norm.astype(np.float32), c2w, fovy_deg, "vggt_1b"
        except Exception as exc:
            if os.environ.get("HARNESS4D_STRICT_GPU") == "1":
                raise RuntimeError(f"VGGT inference failed: {exc}") from exc

    # Fallback pinhole geometry prior when GPU pointmap backend is unavailable
    fovy_deg = DEFAULT_FOVY_DEG
    fy = 0.5 * float(h) / math.tan(math.radians(0.5 * fovy_deg))
    fx = fy
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    pts_out = np.zeros((t_len, h, w, 3), dtype=np.float32)
    conf_out = np.full((t_len, h, w), 0.65, dtype=np.float32)
    for t in range(t_len):
        # Smooth relative depth cue from vertical ground-plane contact & local luminance shading
        row_norm = (vv - cy) / max(1.0, float(h))
        z_map = np.full((h, w), 1.50, dtype=np.float32) - 0.22 * row_norm
        fg_t = fg_union_mask[t]
        if np.any(fg_t):
            # Objects lower in the image frame sit closer on a tabletop perspective view
            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_t.astype(np.uint8), connectivity=8)
            for lbl in range(1, num_lbl):
                if stats[lbl, cv2.CC_STAT_AREA] < 25:
                    continue
                bottom_v = float(stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT])
                obj_depth = 1.58 - 0.32 * ((bottom_v - 0.5 * h) / max(1.0, float(h)))
                z_map[labels == lbl] = float(np.clip(obj_depth, 1.05, 1.95))
        x_map = (uu - cx) * z_map / fx
        y_map = (vv - cy) * z_map / fy
        pts_out[t] = np.stack([x_map, y_map, z_map], axis=-1)

    c2w = np.repeat(np.eye(4, dtype=np.float64)[None, ...], t_len, axis=0)
    return pts_out, conf_out, c2w, fovy_deg, "pinhole_prior_uncalibrated"


def _track_points_bidirectional_lk(
    frames_rgb: np.ndarray,
    seed_frame: int,
    seed_pts_uv: np.ndarray,
    fb_thresh: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Track `(K, 2)` 2D points forward & backward from `seed_frame` with forward-backward occlusion gating."""
    t_len, h, w, _ = frames_rgb.shape
    k_pts = len(seed_pts_uv)
    tracks = np.full((k_pts, t_len, 2), np.nan, dtype=np.float32)
    vis = np.zeros((k_pts, t_len), dtype=bool)
    if k_pts == 0:
        return tracks, vis

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
    tracks[:, seed_frame, :] = seed_pts_uv
    vis[:, seed_frame] = True
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def _propagate(step: int) -> None:
        curr_pts = seed_pts_uv.reshape(-1, 1, 2).astype(np.float32)
        alive = np.ones(k_pts, dtype=bool)
        t = seed_frame
        while 0 <= t + step < t_len and np.any(alive):
            nxt_pts, st1, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + step], curr_pts, None, **lk_params)
            back_pts, st2, _ = cv2.calcOpticalFlowPyrLK(grays[t + step], grays[t], nxt_pts, None, **lk_params)
            if nxt_pts is None or back_pts is None:
                break
            fb_err = np.linalg.norm((curr_pts - back_pts).reshape(-1, 2), axis=-1)
            xy = nxt_pts.reshape(-1, 2)
            in_bounds = (xy[:, 0] >= 1) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 1) & (xy[:, 1] < h - 1)
            ok = alive & (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err <= fb_thresh) & in_bounds
            tracks[ok, t + step, :] = xy[ok]
            vis[ok, t + step] = True
            alive = ok
            curr_pts = nxt_pts
            t += step

    _propagate(+1)
    _propagate(-1)
    return tracks, vis


def _sample_interior_points(mask: np.ndarray, max_pts: int = 24) -> np.ndarray:
    """Sample well-spaced `(K, 2)` `(u, v)` pixels strictly inside `mask`."""
    m_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 3)
    ys, xs = np.where(dist >= 1.5)
    if len(xs) < 4:
        ys, xs = np.where(m_u8 > 0)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.stack([xs, ys], axis=-1).astype(np.float32)
    if len(pts) <= max_pts:
        return pts
    # Farthest-point / stride subsampling for even spatial coverage across the whole object
    chosen = [int(np.argmax(dist[ys, xs]))]
    min_d2 = np.sum((pts - pts[chosen[0]]) ** 2, axis=-1)
    for _ in range(max_pts - 1):
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] < 4.0:
            break
        chosen.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((pts - pts[nxt]) ** 2, axis=-1))
    return pts[chosen]


def _propagate_mask_and_points(
    frames_rgb: np.ndarray,
    seed_frame: int,
    seed_mask: np.ndarray,
    prefer_gpu: bool = True,
    max_pts: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Propagate `(T, H, W)` boolean mask and `(K, T, 2)` 2D surface tracks from `(seed_frame, seed_mask)`."""
    t_len, h, w, _ = frames_rgb.shape
    seed_pts = _sample_interior_points(seed_mask, max_pts=max_pts)
    tracker_name = "opencv_pyr_lk"

    # Try SAM 2.1 + CoTracker3 on GPU if available
    if prefer_gpu:
        try:
            import tempfile

            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                from sam2.sam2_video_predictor import SAM2VideoPredictor

                sam_id = os.environ.get("HARNESS4D_SAM2_ID", "facebook/sam2.1-hiera-large")
                predictor = SAM2VideoPredictor.from_pretrained(sam_id, device=device)
                with tempfile.TemporaryDirectory() as tmp_jpg_dir:
                    for ti in range(t_len):
                        Image.fromarray(frames_rgb[ti]).save(Path(tmp_jpg_dir) / f"{ti:05d}.jpg", quality=92)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        state = predictor.init_state(video_path=tmp_jpg_dir)
                        ys, xs = np.where(seed_mask)
                        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
                        predictor.add_new_points_or_box(state, frame_idx=seed_frame, obj_id=1, box=box)
                        masks_out = np.zeros((t_len, h, w), dtype=bool)
                        for f_idx, _, mask_logits in predictor.propagate_in_video(state):
                            masks_out[f_idx] = (mask_logits[0, 0].cpu().numpy() > 0.0)
                        for f_idx, _, mask_logits in predictor.propagate_in_video(state, reverse=True):
                            masks_out[f_idx] = (mask_logits[0, 0].cpu().numpy() > 0.0)
                del predictor
                tracker_name = "sam2.1"

                # Try CoTracker3 for dense surface trajectories
                try:
                    from cotracker.predictor import CoTrackerPredictor

                    paths = resolve_runtime_paths()
                    ct_ckpt = paths.hf_home / "cotracker3" / "scaled_offline.pth"
                    ct_model = (
                        CoTrackerPredictor(checkpoint=str(ct_ckpt)).to(device)
                        if ct_ckpt.is_file()
                        else torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
                    )
                    vid_t = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float().unsqueeze(0).to(device)
                    if len(seed_pts) > 0:
                        queries = torch.cat(
                            [
                                torch.full((len(seed_pts), 1), float(seed_frame), device=device),
                                torch.from_numpy(seed_pts).to(device),
                            ],
                            dim=-1,
                        ).unsqueeze(0)
                        with torch.no_grad():
                            pred_tracks, pred_vis = ct_model(vid_t, queries=queries, backward_tracking=True)
                        tracks_uv = pred_tracks[0].permute(1, 0, 2).cpu().numpy().astype(np.float32)
                        vis_uv = (pred_vis[0].permute(1, 0).cpu().numpy() > 0.5)
                        del ct_model
                        torch.cuda.empty_cache()
                        return masks_out, tracks_uv, vis_uv, "sam2.1+cotracker3"
                except Exception:
                    pass

                tracks_uv, vis_uv = _track_points_bidirectional_lk(frames_rgb, seed_frame, seed_pts)
                return masks_out, tracks_uv, vis_uv, tracker_name
        except Exception:
            pass

    # Pure-CPU fallback: color appearance likelihood + spatial continuity + optical-flow guidance
    tracks_uv, vis_uv = _track_points_bidirectional_lk(frames_rgb, seed_frame, seed_pts, fb_thresh=4.5)
    masks_out = np.zeros((t_len, h, w), dtype=bool)
    masks_out[seed_frame] = seed_mask

    lab_frames = [cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32) for f in frames_rgb]
    fg_all_seq = estimate_foreground_masks(frames_rgb, mode="auto")
    fg_lab = lab_frames[seed_frame][seed_mask]
    fg_med_lab = np.median(fg_lab, axis=0) if len(fg_lab) else np.array([128.0, 128.0, 128.0], dtype=np.float32)
    fg_mad_lab = np.maximum(np.std(fg_lab, axis=0), 14.0) if len(fg_lab) else np.array([25.0, 25.0, 25.0], dtype=np.float32)

    ys0, xs0 = np.where(seed_mask)
    base_h = float(ys0.max() - ys0.min() + 1) if len(ys0) else 24.0
    base_w = float(xs0.max() - xs0.min() + 1) if len(xs0) else 24.0
    seed_area = max(1, int(np.sum(seed_mask)))

    def _step_dir(step: int) -> None:
        prev_m = seed_mask.copy()
        t = seed_frame + step
        while 0 <= t < t_len:
            v_pts = tracks_uv[vis_uv[:, t], t]
            if len(v_pts) >= 3:
                cx, cy = np.median(v_pts, axis=0)
            elif np.any(prev_m):
                py, px = np.where(prev_m)
                cx, cy = float(np.mean(px)), float(np.mean(py))
            else:
                t += step
                continue

            pad_w = max(24.0, 1.25 * base_w)
            pad_h = max(24.0, 1.25 * base_h)
            x0 = max(0, int(round(cx - pad_w)))
            x1 = min(w, int(round(cx + pad_w)))
            y0 = max(0, int(round(cy - pad_h)))
            y1 = min(h, int(round(cy + pad_h)))
            if x1 > x0 and y1 > y0:
                crop_lab = lab_frames[t][y0:y1, x0:x1]
                # Weight chrominance (a, b) stronger than luminance (L) to survive metallic specular shifts
                diff_l = np.abs(crop_lab[..., 0] - fg_med_lab[0]) / max(28.0, 2.2 * fg_mad_lab[0])
                diff_ab = np.linalg.norm(crop_lab[..., 1:] - fg_med_lab[1:], axis=-1) / max(16.0, 2.0 * float(np.mean(fg_mad_lab[1:])))
                color_ok = (0.35 * diff_l + 0.65 * diff_ab) < 1.35
                local_m = fg_all_seq[t, y0:y1, x0:x1] & color_ok
                local_m = cv2.morphologyEx(local_m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                local_m = cv2.morphologyEx(local_m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
                if int(np.sum(local_m)) >= max(12, int(0.12 * seed_area)):
                    masks_out[t, y0:y1, x0:x1] = local_m
                    prev_m = masks_out[t]
                else:
                    prev_m = np.zeros_like(seed_mask)
            t += step

    _step_dir(+1)
    _step_dir(-1)
    return masks_out, tracks_uv, vis_uv, tracker_name


# ---------------------------------------------------------------------------
# 4. 3D Lifting, Explicit Occlusion Ledger & Kinematic Signatures
# ---------------------------------------------------------------------------


def lift_entity_to_4d(
    entity_id: str,
    masks: np.ndarray,
    tracks_uv: np.ndarray,
    vis_uv: np.ndarray,
    pointmaps_world: np.ndarray,
    conf_map: np.ndarray,
    camera_c2w_bl: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Lift 2D masks & point tracks into eroded 3D trajectories with explicit `NaN` occlusion intervals."""
    t_len, h, w, _ = pointmaps_world.shape
    k_pts = tracks_uv.shape[0]

    visible = np.zeros(t_len, dtype=bool)
    mask_areas = np.sum(masks.reshape(t_len, -1), axis=-1)
    peak_area = max(1, int(np.percentile(mask_areas[mask_areas > 0], 90)) if np.any(mask_areas > 0) else 1)

    centroid_3d = np.full((t_len, 3), np.nan, dtype=np.float32)
    bbox_min_3d = np.full((t_len, 3), np.nan, dtype=np.float32)
    bbox_max_3d = np.full((t_len, 3), np.nan, dtype=np.float32)
    principal_axis_3d = np.zeros((t_len, 3), dtype=np.float32)
    principal_axis_3d[:, 0] = 1.0
    comp_counts = np.zeros(t_len, dtype=np.int32)
    cam_depths = np.full(t_len, np.nan, dtype=np.float32)

    for t in range(t_len):
        m = masks[t]
        area = int(mask_areas[t])
        if area < max(16, int(0.15 * peak_area)):
            continue

        # Count 2D connected components (to detect topological splitting 1 -> 2)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        sig_cc = sum(1 for c in range(1, n_cc) if stats[c, cv2.CC_STAT_AREA] >= max(15, int(0.08 * area)))
        comp_counts[t] = sig_cc

        # Depth proxy along camera ray for discontinuity erosion
        cam_pos = camera_c2w_bl[t, :3, 3]
        ray_dist = np.linalg.norm(pointmaps_world[t] - cam_pos[None, None, :], axis=-1)
        clean_m = erode_depth_discontinuities(ray_dist, m, conf=conf_map[t], radius=3)
        pts_t = pointmaps_world[t][clean_m]
        pts_t = pts_t[np.all(np.isfinite(pts_t), axis=-1)]
        if len(pts_t) < 8:
            continue

        visible[t] = True
        centroid_3d[t] = np.median(pts_t, axis=0)
        bbox_min_3d[t] = np.percentile(pts_t, 5, axis=0)
        bbox_max_3d[t] = np.percentile(pts_t, 95, axis=0)
        cam_depths[t] = float(np.median(ray_dist[clean_m]))

        if len(pts_t) >= 12:
            centered = pts_t - np.mean(pts_t, axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            ax = vt[0]
            # Stabilize sign of principal axis across time
            if t > 0 and np.any(visible[:t]):
                prev_t = int(np.where(visible[:t])[0][-1])
                if float(np.dot(ax, principal_axis_3d[prev_t])) < 0:
                    ax = -ax
            principal_axis_3d[t] = ax.astype(np.float32)

    # Lift 2D tracked keypoints to 3D where both point track AND eroded neighborhood are valid
    surface_pts_3d = np.full((k_pts, t_len, 3), np.nan, dtype=np.float32)
    surface_pts_vis = np.zeros((k_pts, t_len), dtype=bool)
    for t in range(t_len):
        if not visible[t]:
            continue
        for ki in range(k_pts):
            if not vis_uv[ki, t]:
                continue
            u, v = int(round(float(tracks_uv[ki, t, 0]))), int(round(float(tracks_uv[ki, t, 1])))
            if 0 <= u < w and 0 <= v < h and masks[t, v, u]:
                p3 = pointmaps_world[t, v, u]
                if np.all(np.isfinite(p3)):
                    surface_pts_3d[ki, t] = p3
                    surface_pts_vis[ki, t] = True

    # Class-agnostic internal deformation / articulation dispersion:
    # Measure drift in pairwise 3D distances among mutually visible tracked surface points relative to first clear frame
    pairwise_dispersion = np.zeros(t_len, dtype=np.float32)
    vis_frames = np.where(visible)[0]
    if len(vis_frames) >= 2 and k_pts >= 4:
        ref_t = int(vis_frames[0])
        for t in vis_frames:
            both = surface_pts_vis[:, ref_t] & surface_pts_vis[:, t]
            if int(np.sum(both)) >= 4:
                p0 = surface_pts_3d[both, ref_t]
                pt = surface_pts_3d[both, t]
                d0 = np.linalg.norm(p0[:, None, :] - p0[None, :, :], axis=-1)
                dt = np.linalg.norm(pt[:, None, :] - pt[None, :, :], axis=-1)
                pairwise_dispersion[t] = float(np.std(dt - d0))

    # Summarize visibility & occlusion intervals
    vis_intervals: list[list[int]] = []
    occ_intervals: list[list[int]] = []
    curr_state = bool(visible[0])
    s_i = 0
    for ti in range(1, t_len):
        st = bool(visible[ti])
        if st != curr_state:
            (vis_intervals if curr_state else occ_intervals).append([s_i, ti - 1])
            curr_state = st
            s_i = ti
    (vis_intervals if curr_state else occ_intervals).append([s_i, t_len - 1])

    max_disp = 0.0
    if len(vis_frames) >= 2:
        c_valid = centroid_3d[vis_frames]
        max_disp = float(np.max(np.linalg.norm(c_valid - c_valid[0], axis=-1)))

    first_f = int(vis_frames[0]) if len(vis_frames) else 0
    init_ext = (
        (bbox_max_3d[first_f] - bbox_min_3d[first_f]).tolist()
        if len(vis_frames)
        else [0.1, 0.1, 0.1]
    )
    init_yaw_deg = (
        float(math.degrees(math.atan2(float(principal_axis_3d[first_f, 1]), float(principal_axis_3d[first_f, 0]))))
        if len(vis_frames)
        else 0.0
    )

    split_frames = [int(t) for t in range(1, t_len) if comp_counts[t] >= 2 and comp_counts[t - 1] == 1]

    arrays = {
        "frames": np.arange(t_len, dtype=np.int32),
        "visible": visible,
        "occluded": ~visible,
        "centroid_3d": centroid_3d,
        "bbox_min_3d": bbox_min_3d,
        "bbox_max_3d": bbox_max_3d,
        "extent_3d": np.where(visible[:, None], bbox_max_3d - bbox_min_3d, np.nan).astype(np.float32),
        "principal_axis_3d": principal_axis_3d,
        "surface_pts_3d": surface_pts_3d,
        "surface_pts_vis": surface_pts_vis,
        "pairwise_dispersion": pairwise_dispersion,
        "cam_ray_depth": cam_depths,
    }
    summary = {
        "id": entity_id,
        "first_observed_frame": first_f,
        "initial_centroid_xyz": [round(float(x), 4) for x in centroid_3d[first_f]] if len(vis_frames) else None,
        "initial_visible_extent_xyz": [round(float(x), 4) for x in init_ext],
        "initial_principal_yaw_deg": round(init_yaw_deg, 1),
        "median_cam_depth_m": round(float(np.nanmedian(cam_depths)), 3) if np.any(np.isfinite(cam_depths)) else None,
        "max_centroid_displacement_m": round(max_disp, 4),
        "max_internal_point_dispersion_m": round(float(np.max(pairwise_dispersion)), 4),
        "visible_intervals": vis_intervals,
        "unobserved_intervals": occ_intervals,
        "mask_split_frames": split_frames,
    }
    return arrays, summary


def _split_touching_color_components(rgb: np.ndarray, comp_mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    """Split a binary foreground component into distinct sub-instances when strong chrominance modes exist."""
    ys, xs = np.where(comp_mask)
    if len(xs) < min_area * 2:
        return [comp_mask]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ab_samples = lab[ys, xs, 1:3]
    if float(np.max(np.std(ab_samples, axis=0))) < 11.0:
        return [comp_mask]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels_k, centers = cv2.kmeans(ab_samples, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    if float(np.linalg.norm(centers[0] - centers[1])) < 26.0:
        return [comp_mask]

    sub_masks: list[np.ndarray] = []
    for k_id in (0, 1):
        m_k = np.zeros_like(comp_mask)
        sel = labels_k.reshape(-1) == k_id
        m_k[ys[sel], xs[sel]] = True
        m_k = cv2.morphologyEx(m_k.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        n_sub, sub_lbl, sub_stats, _ = cv2.connectedComponentsWithStats(m_k.astype(np.uint8), connectivity=8)
        for sc in range(1, n_sub):
            if sub_stats[sc, cv2.CC_STAT_AREA] >= min_area:
                sub_masks.append(sub_lbl == sc)
    return sub_masks if len(sub_masks) >= 2 else [comp_mask]


def _discover_initial_entity_seeds(frames_rgb: np.ndarray, fg_masks: np.ndarray, peak_frames: list[int]) -> list[tuple[int, np.ndarray]]:
    """Discover up to 5 salient foreground instance seeds across frame 0 and peak interaction frames."""
    t_len, h, w = fg_masks.shape
    min_area = max(45, int(0.0012 * h * w))
    seeds: list[tuple[int, np.ndarray]] = []

    candidate_frames = [0] + [f for f in peak_frames if f != 0] + [t_len - 1]
    seen_f: set[int] = set()
    for f_idx in candidate_frames:
        if f_idx in seen_f or not (0 <= f_idx < t_len):
            continue
        seen_f.add(f_idx)
        m_f = fg_masks[f_idx]
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m_f.astype(np.uint8), connectivity=8)
        order = sorted(range(1, n_lbl), key=lambda c: int(stats[c, cv2.CC_STAT_AREA]), reverse=True)
        for c in order[:4]:
            if stats[c, cv2.CC_STAT_AREA] < min_area:
                continue
            raw_cand = labels == c
            for cand in _split_touching_color_components(frames_rgb[f_idx], raw_cand, min_area):
                if f_idx == 0:
                    seeds.append((0, cand))
                elif len(seeds) < 5:
                    overlap_any = any(
                        float(np.sum(cand & s_m)) / float(max(1, np.sum(cand))) > 0.35 for _, s_m in seeds
                    )
                    if not overlap_any:
                        seeds.append((f_idx, cand))
                if len(seeds) >= 5:
                    break
            if len(seeds) >= 5:
                break
        if len(seeds) >= 5:
            break
    return seeds


def _compute_occlusion_and_proximity_ledgers(
    entity_arrays: dict[str, dict[str, np.ndarray]],
    entity_masks: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify pre/post-occlusion anchors (with probable occluder) and surface proximity intervals."""
    names = list(entity_arrays.keys())
    occlusion_ledger: list[dict[str, Any]] = []
    proximity_ledger: list[dict[str, Any]] = []
    if not names:
        return occlusion_ledger, proximity_ledger

    t_len = len(entity_arrays[names[0]]["visible"])

    # 1. Occlusion episodes bounded on at least one side by observation
    for name in names:
        vis = entity_arrays[name]["visible"]
        cent = entity_arrays[name]["centroid_3d"]
        masks_a = entity_masks[name]

        t = 0
        while t < t_len:
            if not vis[t]:
                s = t
                while t < t_len and not vis[t]:
                    t += 1
                e = t - 1
                pre_f = s - 1 if s > 0 and vis[s - 1] else None
                post_f = e + 1 if e + 1 < t_len and vis[e + 1] else None
                if pre_f is not None or post_f is not None:
                    ref_2d = masks_a[pre_f] if pre_f is not None else masks_a[post_f]
                    dil_ref = cv2.dilate(ref_2d.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                    occluder = None
                    best_ov = 0.10
                    mid_occ = (s + e) // 2
                    for other in names:
                        if other == name or not entity_arrays[other]["visible"][mid_occ]:
                            continue
                        ov = float(np.sum(entity_masks[other][mid_occ] & dil_ref)) / float(max(1, np.sum(dil_ref)))
                        if ov > best_ov:
                            best_ov = ov
                            occluder = other
                    occ_delta = None
                    if occluder and pre_f is not None and post_f is not None:
                        c_occ = entity_arrays[occluder]["centroid_3d"]
                        if np.all(np.isfinite(c_occ[pre_f])) and np.all(np.isfinite(c_occ[post_f])):
                            occ_delta = [round(float(x), 4) for x in (c_occ[post_f] - c_occ[pre_f])]

                    occlusion_ledger.append(
                        {
                            "entity": name,
                            "unobserved_frames": [int(s), int(e)],
                            "probable_occluder": occluder,
                            "pre_occlusion_frame": pre_f,
                            "pre_occlusion_xyz": [round(float(x), 4) for x in cent[pre_f]] if pre_f is not None else None,
                            "post_reappear_frame": post_f,
                            "post_reappear_xyz": [round(float(x), 4) for x in cent[post_f]] if post_f is not None else None,
                            "occluder_displacement_xyz": occ_delta,
                        }
                    )
            else:
                t += 1

    # 2. Pairwise surface proximity (< 4.0 cm between observed surface/bbox bounds)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            va, vb = entity_arrays[na]["visible"], entity_arrays[nb]["visible"]
            bmin_a, bmax_a = entity_arrays[na]["bbox_min_3d"], entity_arrays[na]["bbox_max_3d"]
            bmin_b, bmax_b = entity_arrays[nb]["bbox_min_3d"], entity_arrays[nb]["bbox_max_3d"]
            near = np.zeros(t_len, dtype=bool)
            min_gap = 999.0
            for t in range(t_len):
                if not (va[t] and vb[t]):
                    continue
                gap_xyz = np.maximum(0.0, np.maximum(bmin_a[t] - bmax_b[t], bmin_b[t] - bmax_a[t]))
                gap = float(np.linalg.norm(gap_xyz))
                min_gap = min(min_gap, gap)
                if gap <= 0.04:
                    near[t] = True
            if np.any(near):
                segs: list[list[int]] = []
                in_s = False
                st = 0
                for ti, flag in enumerate(near):
                    if flag and not in_s:
                        in_s = True
                        st = ti
                    elif not flag and in_s:
                        in_s = False
                        segs.append([st, ti - 1])
                if in_s:
                    segs.append([st, t_len - 1])
                proximity_ledger.append(
                    {
                        "pair": [na, nb],
                        "proximity_intervals": segs,
                        "min_observed_gap_m": round(min_gap, 4),
                    }
                )

    return occlusion_ledger, proximity_ledger


# ---------------------------------------------------------------------------
# 5. Visual Overview & Concise Markdown Brief Renderers
# ---------------------------------------------------------------------------


def select_event_window_frames(
    frames_rgb: np.ndarray,
    fps: float,
    landmarks: dict[str, Any],
    occ_ledger: list[dict[str, Any]],
    prox_ledger: list[dict[str, Any]],
    entity_summaries: list[dict[str, Any]],
    *,
    sampling: EventSamplingConfig | None = None,
    strategy: str | None = None,
    base_frames: int | None = None,
    extra_frames: int | None = None,
    min_frame_gap: int | None = None,
) -> list[dict[str, Any]]:
    """Select initial contact-sheet keyframes using configurable event-window or uniform allocation.

    In `event_window` mode:
    - Picks up to `base_frames` sharpness-weighted representative anchors (one per equal-duration window,
      retaining frame `0` and frame `T - 1` when `base_frames >= 2`).
    - Allocates up to `extra_frames` additional transition frames ranked by occlusion boundaries,
      proximity onset/release, mask splits, motion inflections, and peak velocity, filling remaining
      slots at the midpoints of the largest temporal gaps.
    In `uniform` mode:
    - Picks `min(base_frames + extra_frames, T)` evenly spaced frames across `0..T - 1`.
    """
    t_len = len(frames_rgb)
    if t_len == 0:
        return []

    cfg = sampling or EventSamplingConfig()
    eff_strategy = cfg.strategy if strategy is None else strategy
    eff_base = cfg.base_frames if base_frames is None else base_frames
    eff_extra = cfg.extra_frames if extra_frames is None else extra_frames
    eff_gap = cfg.min_frame_gap if min_frame_gap is None else min_frame_gap
    eff_cfg = EventSamplingConfig(
        strategy=eff_strategy,
        base_frames=eff_base,
        extra_frames=eff_extra,
        min_frame_gap=eff_gap,
        sheet_cols=cfg.sheet_cols,
    )

    target_total = min(eff_cfg.total_frames, t_len)
    if eff_cfg.strategy == "uniform" or eff_cfg.base_frames == 0:
        indices = sorted({int(round(v)) for v in np.linspace(0, t_len - 1, target_total)})
        return [
            {
                "frame_idx": fi,
                "time_s": round(float(fi) / max(fps, 1e-3), 3),
                "window": idx + 1,
                "role": "BASE",
                "evidence_note": "uniform_sample",
            }
            for idx, fi in enumerate(indices)
        ]

    n_win = min(eff_cfg.base_frames, t_len)
    sharpness = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        gray = cv2.cvtColor(frames_rgb[t], cv2.COLOR_RGB2GRAY)
        sharpness[t] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    win_groups: list[list[int]] = [[] for _ in range(n_win)]
    for fi in range(t_len):
        w_id = min(n_win - 1, (fi * n_win) // t_len)
        win_groups[w_id].append(fi)

    chosen_base: dict[int, tuple[int, str]] = {}
    for w_id, grp in enumerate(win_groups):
        if not grp:
            continue
        if w_id == 0:
            pick, note = grp[0], "initial_state_anchor"
        elif w_id == n_win - 1:
            pick, note = grp[-1], "final_state_anchor"
        else:
            mid = 0.5 * (grp[0] + grp[-1])
            pick = max(grp, key=lambda idx: sharpness[idx] / (1.0 + 0.15 * abs(idx - mid)))
            note = f"window_{w_id + 1:02d}_rep"
        chosen_base[pick] = (w_id + 1, note)

    event_candidates: list[tuple[float, int, str]] = []
    for occ in occ_ledger:
        ent = occ.get("entity", "obj")
        occluder = occ.get("probable_occluder") or "occluder"
        pre_f = occ.get("pre_occlusion_frame")
        post_f = occ.get("post_reappear_frame")
        if pre_f is not None and 0 <= int(pre_f) < t_len:
            event_candidates.append((100.0, int(pre_f), f"pre_occlusion:{ent}_behind_{occluder}"))
        if post_f is not None and 0 <= int(post_f) < t_len:
            event_candidates.append((98.0, int(post_f), f"post_reappear:{ent}_from_{occluder}"))

    for pr in prox_ledger:
        pair_s = "-".join(pr.get("pair", ["a", "b"]))
        for seg in pr.get("proximity_intervals", [])[:2]:
            s_f, e_f = int(seg[0]), int(seg[1])
            event_candidates.append((85.0, s_f, f"contact_onset:{pair_s}"))
            if e_f > s_f + 1:
                event_candidates.append((82.0, e_f, f"contact_end:{pair_s}"))

    for ent_s in entity_summaries:
        for sp_f in ent_s.get("mask_split_frames", [])[:2]:
            if 0 <= int(sp_f) < t_len:
                event_candidates.append((80.0, int(sp_f), f"mask_split:{ent_s['id']}"))

    for inf_f in landmarks.get("inflection_frames", []):
        if 0 <= int(inf_f) < t_len:
            event_candidates.append((72.0, int(inf_f), "motion_inflection_extremum"))
    for pk_f in landmarks.get("peak_motion_frames", []):
        if 0 <= int(pk_f) < t_len:
            event_candidates.append((68.0, int(pk_f), "peak_velocity_instant"))

    event_candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen_extra: dict[int, tuple[int, str]] = {}
    used = set(chosen_base.keys())
    max_extra = min(eff_cfg.extra_frames, max(0, t_len - len(chosen_base)))

    gap_floor = eff_cfg.min_frame_gap if eff_cfg.min_frame_gap is not None else (2 if t_len >= 40 else 1)
    for _, cand_f, reason in event_candidates:
        if len(chosen_extra) >= max_extra:
            break
        if cand_f in used or any(abs(cand_f - prev) < gap_floor for prev in used):
            continue
        w_id = min(n_win - 1, (cand_f * n_win) // t_len) + 1
        chosen_extra[cand_f] = (w_id, reason)
        used.add(cand_f)

    while len(chosen_extra) < max_extra and len(used) < t_len:
        s_used = sorted(used)
        best_f = None
        best_gap = -1
        for i in range(len(s_used) - 1):
            mid = (s_used[i] + s_used[i + 1]) // 2
            gap = min(mid - s_used[i], s_used[i + 1] - mid)
            if mid not in used and gap >= gap_floor and gap > best_gap:
                best_gap = gap
                best_f = mid
        if best_f is None:
            candidates = [ci for ci in range(t_len) if ci not in used and all(abs(ci - prev) >= gap_floor for prev in used)]
            if not candidates:
                candidates = [ci for ci in range(t_len) if ci not in used]
            best_f = candidates[0] if candidates else None
        if best_f is None:
            break
        w_id = min(n_win - 1, (best_f * n_win) // t_len) + 1
        chosen_extra[best_f] = (w_id, "largest_interval_midpoint")
        used.add(best_f)

    schedule: list[dict[str, Any]] = []
    for fi in sorted(used):
        if fi in chosen_base:
            w_id, note = chosen_base[fi]
            role = "BASE"
        else:
            w_id, note = chosen_extra[fi]
            role = "EXTRA"
        schedule.append(
            {
                "frame_idx": int(fi),
                "time_s": round(float(fi) / max(fps, 1e-3), 3),
                "window": int(w_id),
                "role": role,
                "evidence_note": note,
            }
        )
    return schedule


def render_event_sheet(
    frames_rgb: np.ndarray,
    schedule: list[dict[str, Any]],
    out_path: Path,
    *,
    cols: int = 4,
) -> None:
    """Render a labeled contact sheet (`event_sheet.jpg`) covering every frame in `schedule`."""
    if not schedule:
        return
    eff_cols = max(1, min(int(cols), len(schedule)))
    rows = int(math.ceil(len(schedule) / float(eff_cols)))
    cell_w, cell_h = 280, 224
    img_h = 196
    sheet = Image.new("RGB", (eff_cols * cell_w, rows * cell_h), (238, 240, 243))
    draw = ImageDraw.Draw(sheet)

    for idx, item in enumerate(schedule):
        r_i, c_i = divmod(idx, eff_cols)
        x0, y0 = c_i * cell_w, r_i * cell_h
        fi = int(item["frame_idx"])
        is_extra = item["role"] == "EXTRA"
        hdr_bg = (168, 56, 12) if is_extra else (26, 38, 52)
        draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + 26], fill=hdr_bg)
        lbl = f"W{item['window']:02d} f={fi} ({item['time_s']:.2f}s) [{item['role']}]"
        draw.text((x0 + 7, y0 + 7), lbl, fill=(255, 255, 255))

        frame_img = Image.fromarray(frames_rgb[fi])
        frame_img.thumbnail((cell_w - 6, img_h - 4), Image.Resampling.BILINEAR)
        px = x0 + (cell_w - frame_img.width) // 2
        py = y0 + 27 + (img_h - frame_img.height) // 2
        sheet.paste(frame_img, (px, py))
        if is_extra:
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(215, 75, 20), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def _render_ref_overview_image(
    frames_rgb: np.ndarray,
    entity_masks: dict[str, np.ndarray],
    entity_arrays: dict[str, dict[str, np.ndarray]],
    key_frames: list[int],
    out_path: Path,
) -> None:
    """Create `ref_overview.jpg`: Left = 3 labeled video keyframes; Right = Top (XY) & Side (XZ) 3D trajectory plots."""
    panel_w, panel_h = 360, 270
    canvas = Image.new("RGB", (panel_w * 2, panel_h * 3), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)

    names = list(entity_arrays.keys())
    # Left column: 3 key video frames with instance contours & ID labels
    for r_i, f_idx in enumerate(key_frames[:3]):
        vis_img = frames_rgb[f_idx].copy()
        for idx, name in enumerate(names):
            col = PALETTE_RGB[idx % len(PALETTE_RGB)]
            m = entity_masks[name][f_idx]
            if np.any(m):
                contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis_img, contours, -1, col, 2)
        pil_f = Image.fromarray(vis_img).resize((panel_w, panel_h), Image.Resampling.BILINEAR)
        d_f = ImageDraw.Draw(pil_f)
        d_f.rectangle([4, 4, 150, 24], fill=(20, 20, 20))
        d_f.text((8, 7), f"Source Frame {f_idx}", fill=(255, 255, 255))
        for idx, name in enumerate(names):
            m = entity_masks[name][f_idx]
            if np.any(m):
                ys, xs = np.where(m)
                ux = int(np.mean(xs) * panel_w / frames_rgb.shape[2])
                uy = int(np.mean(ys) * panel_h / frames_rgb.shape[1])
                col = PALETTE_RGB[idx % len(PALETTE_RGB)]
                d_f.rectangle([ux - 22, uy - 9, ux + 24, uy + 9], fill=(15, 15, 15))
                d_f.text((ux - 19, uy - 6), name, fill=col)
        canvas.paste(pil_f, (0, r_i * panel_h))

    # Gather global 3D bounds for Top (XY) and Side (XZ) plots
    all_pts = []
    for name in names:
        c = entity_arrays[name]["centroid_3d"]
        v = entity_arrays[name]["visible"]
        if np.any(v):
            all_pts.append(c[v])
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.array([[-0.3, -0.3, 0.0], [0.3, 0.3, 0.4]])
    span = float(max(0.5, np.max(np.ptp(pts_cat, axis=0)) * 1.45))
    mid_xyz = 0.5 * (np.min(pts_cat, axis=0) + np.max(pts_cat, axis=0))

    def _draw_proj_panel(ax_h: int, ax_v: int, title: str, top_y: int, show_z0: bool = False) -> None:
        box = [panel_w + 8, top_y + 8, panel_w * 2 - 8, top_y + panel_h - 8]
        draw.rectangle(box, fill=(255, 255, 255), outline=(180, 185, 190), width=1)
        draw.text((box[0] + 8, box[1] + 6), title, fill=(30, 30, 30))

        def _to_px(val_h: float, val_v: float) -> tuple[int, int]:
            nh = (val_h - float(mid_xyz[ax_h])) / span + 0.5
            nv = 0.5 - (val_v - float(mid_xyz[ax_v])) / span
            px = int(round(box[0] + 24 + np.clip(nh, 0.02, 0.98) * (box[2] - box[0] - 48)))
            py = int(round(box[1] + 28 + np.clip(nv, 0.02, 0.98) * (box[3] - box[1] - 40)))
            return px, py

        if show_z0:
            _, py0 = _to_px(0.0, 0.0)
            draw.line([(box[0] + 16, py0), (box[2] - 16, py0)], fill=(190, 190, 190), width=1)
            draw.text((box[0] + 18, py0 + 2), "z=0", fill=(130, 130, 130))

        for idx, name in enumerate(names):
            col = PALETTE_RGB[idx % len(PALETTE_RGB)]
            c = entity_arrays[name]["centroid_3d"]
            v = entity_arrays[name]["visible"]
            vis_idx = np.where(v)[0]
            if len(vis_idx) == 0:
                continue
            prev_pt = None
            prev_f = -1
            for fi in vis_idx:
                pt = _to_px(float(c[fi, ax_h]), float(c[fi, ax_v]))
                if prev_pt is not None:
                    # Solid line for contiguous observation; thin gray connector across occlusion gap
                    line_col = col if (fi - prev_f) <= 2 else (180, 180, 180)
                    draw.line([prev_pt, pt], fill=line_col, width=2 if (fi - prev_f) <= 2 else 1)
                prev_pt = pt
                prev_f = int(fi)
            p_start = _to_px(float(c[vis_idx[0], ax_h]), float(c[vis_idx[0], ax_v]))
            p_end = _to_px(float(c[vis_idx[-1], ax_h]), float(c[vis_idx[-1], ax_v]))
            draw.ellipse([p_start[0] - 4, p_start[1] - 4, p_start[0] + 4, p_start[1] + 4], outline=col, width=2)
            draw.rectangle([p_end[0] - 4, p_end[1] - 4, p_end[0] + 4, p_end[1] + 4], fill=col)
            draw.text((p_start[0] + 6, p_start[1] - 8), f"{name}(t={vis_idx[0]})", fill=col)

    _draw_proj_panel(0, 1, "Approx 3D Top-Down Plan (X right, Y depth) [o=start, box=end]", 0, show_z0=False)
    _draw_proj_panel(0, 2, "Approx 3D Side Elevation (X right, Z up)", panel_h, show_z0=True)
    _draw_proj_panel(1, 2, "Approx 3D Depth-Height View (Y depth, Z up)", panel_h * 2, show_z0=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def _format_brief_markdown(meta: dict[str, Any]) -> str:
    """Generate a compact (<60 lines) cognitive summary for the VLM prompt."""
    lines = [
        f"# 4D Observation Reference Brief (`{meta['scene_name']}`)",
        "",
        f"- **Video**: `{meta['num_frames']}` frames @ `{meta['fps']:.1f}` fps (`{meta['resolution_wh'][0]}x{meta['resolution_wh'][1]}`), Blender timeline `1..{meta['num_frames']}`.",
        f"- **3D Depth Backend**: `{meta['depth_backend']}` | **Support Plane**: `{meta['support_plane']['support_plane_status']}` (`+Z` up, scene centered near `(0, 0, z)`).",
        f"- **Camera**: `fovy = {meta['camera_fovy_deg']:.1f} deg` (exact Blender `matrix_world` saved in `/workspace/ref_4d/scene_ref.npz`).",
        f"- **Motion Phase Landmarks (0-based frame idx)**: peaks `{meta['landmarks']['peak_motion_frames']}`, inflections `{meta['landmarks']['inflection_frames']}`, active `{meta['landmarks']['active_intervals']}`.",
        "",
        "> **Uncertainty Notice**: 3D coordinates are approximate front-surface observations (back-side thickness is unobserved). Occluded frames are stored as `NaN` — visually verify against video frames!",
        "",
        "## Tracked Foreground Entities",
        "| ID | Init Pos `(x, y, z)` m | Visible Span `(dx, dy, dz)` | Yaw (deg) | Cam Depth | Max Move | Internal Deform/Open | Visible Frames | Splits |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in meta.get("entities", []):
        pos = e["initial_centroid_xyz"] or [0, 0, 0]
        ext = e["initial_visible_extent_xyz"] or [0, 0, 0]
        lines.append(
            f"| `{e['id']}` | `({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})` | "
            f"`({ext[0]:.2f}, {ext[1]:.2f}, {ext[2]:.2f})` | `{e['initial_principal_yaw_deg']:.0f}` | "
            f"`{e['median_cam_depth_m'] or 0:.2f}m` | `{e['max_centroid_displacement_m']:.2f}m` | "
            f"`{e['max_internal_point_dispersion_m']:.3f}m` | `{e['visible_intervals']}` | `{e['mask_split_frames']}` |"
        )

    if meta.get("occlusion_ledger"):
        lines += ["", "## Occlusion Anchors (Unobserved Intervals)"]
        for occ in meta["occlusion_ledger"][:6]:
            lines.append(
                f"- `{occ['entity']}` unobserved at frames `{occ['unobserved_frames']}` "
                f"(occluder: `{occ['probable_occluder']}`): pre={occ['pre_occlusion_xyz']} (f={occ['pre_occlusion_frame']}), "
                f"post={occ['post_reappear_xyz']} (f={occ['post_reappear_frame']}), occluder_delta={occ['occluder_displacement_xyz']}"
            )

    if meta.get("proximity_ledger"):
        lines += ["", "## Observed Surface Proximity Candidates (< 4cm)"]
        for pr in meta["proximity_ledger"][:6]:
            lines.append(
                f"- `{pr['pair'][0]} <-> {pr['pair'][1]}` close during frames `{pr['proximity_intervals']}` (min gap `{pr['min_observed_gap_m']:.3f}m`)"
            )

    schedule = meta.get("event_schedule") or []
    if schedule:
        n_base = sum(1 for item in schedule if item.get("role") == "BASE")
        extras = [item for item in schedule if item.get("role") == "EXTRA"]
        samp = meta.get("event_sampling") or {}
        strat = samp.get("strategy", "event_window")
        ts_str = ", ".join(f"{item['time_s']:.2f}" for item in schedule)
        heading = (
            f"## Keyframe Schedule (`{strat}`: {n_base} base + {len(extras)} extra)"
            if strat == "event_window"
            else f"## Keyframe Schedule (`uniform`: {len(schedule)} frames)"
        )
        lines += [
            "",
            heading,
            f"- **{len(schedule)} Sampled Timestamps (s)**: `{ts_str}`",
        ]
        for ex in extras:
            lines.append(
                f"- **EXTRA `f={ex['frame_idx']}` (`{ex['time_s']:.2f}s`, W{ex['window']:02d})**: `{ex['evidence_note']}`"
            )

    lines += [
        "",
        "## Reading Reference Arrays in Python (`build.py`)",
        "```python",
        "import sys; sys.path.insert(0, '/workspace/ref_4d')",
        "import ref4d_io",
        "fovy_deg, cam_mats = ref4d_io.get_camera_blender_matrices()  # (T, 4, 4) Blender matrix_world",
        "keys = ref4d_io.get_observed_keyframes('obj_1')              # clean non-NaN keyframes",
        "```",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. Public Entrypoints: `init_scene_reference` & `track_region_on_demand`
# ---------------------------------------------------------------------------


def init_scene_reference(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    scene_name: str | None = None,
    prefer_gpu: bool = True,
    max_side: int = 512,
    foreground_mode: str = "auto",
    salient_fn: SalientMaskFn | None = None,
    event_sampling: EventSamplingConfig | None = None,
) -> dict[str, Any]:
    """Extract initial 4D visual and motion reference bundle into `out_dir`."""
    v_path = Path(video_path)
    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)
    (o_dir / "tracks").mkdir(parents=True, exist_ok=True)
    sampling_cfg = event_sampling or EventSamplingConfig()

    helper_src = Path(__file__).resolve().parent / "ref4d_io.py"
    shutil.copy2(helper_src, o_dir / "ref4d_io.py")

    frames_rgb, fps, orig_wh = read_video_rgb_frames(v_path, max_side=max_side)
    t_len, h, w, _ = frames_rgb.shape
    landmarks = detect_motion_landmarks(frames_rgb)
    fg_masks, fg_route = route_foreground_masks(frames_rgb, mode=foreground_mode, salient_fn=salient_fn)

    pts_cv, conf_map, c2w_cv, fovy_deg, depth_backend = _predict_pointmaps_and_cameras(
        frames_rgb, fg_masks, prefer_gpu=prefer_gpu
    )

    ever_fg = np.any(fg_masks, axis=0)
    ever_fg_dil = cv2.dilate(ever_fg.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    static_bg_mask = np.broadcast_to(~ever_fg_dil, (t_len, h, w)) & (conf_map >= 0.30)

    pts_world, c2w_world_cv, plane_info = fit_and_align_support_plane(
        pts_cv, c2w_cv, static_bg_mask=static_bg_mask, fg_mask=fg_masks
    )
    c2w_blender = opencv_cam_to_blender_matrix_world(c2w_world_cv)

    seeds = _discover_initial_entity_seeds(frames_rgb, fg_masks, landmarks["peak_motion_frames"])
    entity_arrays: dict[str, dict[str, np.ndarray]] = {}
    entity_masks: dict[str, np.ndarray] = {}
    entity_summaries: list[dict[str, Any]] = []
    tracker_used = "none"

    for idx, (seed_f, seed_m) in enumerate(seeds):
        eid = f"obj_{idx + 1}"
        masks_e, tracks_uv, vis_uv, tracker_used = _propagate_mask_and_points(
            frames_rgb, seed_f, seed_m, prefer_gpu=prefer_gpu
        )
        arrs, summ = lift_entity_to_4d(eid, masks_e, tracks_uv, vis_uv, pts_world, conf_map, c2w_blender)
        if np.any(arrs["visible"]):
            entity_arrays[eid] = arrs
            entity_masks[eid] = masks_e
            entity_summaries.append(summ)

    occ_ledger, prox_ledger = _compute_occlusion_and_proximity_ledgers(entity_arrays, entity_masks)
    event_schedule = select_event_window_frames(
        frames_rgb, fps, landmarks, occ_ledger, prox_ledger, entity_summaries, sampling=sampling_cfg
    )
    render_event_sheet(frames_rgb, event_schedule, o_dir / "event_sheet.jpg", cols=sampling_cfg.sheet_cols)

    mid_peak = landmarks["peak_motion_frames"][0] if landmarks["peak_motion_frames"] else (t_len // 2)
    key_vis_frames = sorted({0, mid_peak, t_len - 1})
    while len(key_vis_frames) < min(3, t_len):
        for cand in range(t_len):
            if cand not in key_vis_frames:
                key_vis_frames.append(cand)
                break
        key_vis_frames.sort()

    _render_ref_overview_image(frames_rgb, entity_masks, entity_arrays, key_vis_frames, o_dir / "ref_overview.jpg")

    npz_payload: dict[str, np.ndarray] = {
        "frames": np.arange(t_len, dtype=np.int32),
        "camera_c2w": c2w_blender.astype(np.float64),
        "pointmaps_world": pts_world.astype(np.float16),
        "pointmaps_conf": conf_map.astype(np.float16),
    }
    for eid, arrs in entity_arrays.items():
        for k, v in arrs.items():
            if k != "frames":
                npz_payload[f"ent_{eid}_{k}"] = v

    np.savez_compressed(o_dir / "scene_ref.npz", **npz_payload)

    meta = {
        "scene_name": scene_name or v_path.stem,
        "num_frames": t_len,
        "fps": round(fps, 3),
        "resolution_wh": list(orig_wh),
        "working_hw": [h, w],
        "camera_convention": "blender",
        "camera_fovy_deg": round(fovy_deg, 3),
        "depth_backend": depth_backend,
        "tracker_backend": tracker_used,
        "foreground_route": fg_route,
        "support_plane": plane_info,
        "landmarks": landmarks,
        "event_sampling": {
            "strategy": sampling_cfg.strategy,
            "base_frames": sampling_cfg.base_frames,
            "extra_frames": sampling_cfg.extra_frames,
            "min_frame_gap": sampling_cfg.min_frame_gap,
            "sheet_cols": sampling_cfg.sheet_cols,
        },
        "event_schedule": event_schedule,
        "entities": entity_summaries,
        "occlusion_ledger": occ_ledger,
        "proximity_ledger": prox_ledger,
    }
    (o_dir / "scene_ref.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (o_dir / "BRIEF.md").write_text(_format_brief_markdown(meta), encoding="utf-8")
    return meta
