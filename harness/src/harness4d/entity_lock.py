"""Source-camera one-to-one reprojection check preventing entity-merging shortcuts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ref4d_io import DEFAULT_FOVY_DEG


def extract_source_motion_tracks(
    ref_dir: str | Path,
    *,
    min_valid_frames: int = 8,
    min_travel: float = 0.04,
    dedup_median_dist: float = 0.065,
) -> dict[str, np.ndarray]:
    """Project tracked 3D reference centroids onto normalized source-camera coordinates `[0, 1]^2`."""
    ref_path = Path(ref_dir)
    meta = json.loads((ref_path / "scene_ref.json").read_text(encoding="utf-8"))
    height, width = meta["working_hw"]
    fovy_deg = float(meta.get("camera_fovy_deg", DEFAULT_FOVY_DEG))
    focal = 0.5 / np.tan(np.radians(fovy_deg) * 0.5)

    result: dict[str, np.ndarray] = {}
    with np.load(ref_path / "scene_ref.npz", allow_pickle=False) as data:
        world_to_cam = np.linalg.inv(data["camera_c2w"])
        for ent in meta.get("entities", []):
            name = str(ent["id"])
            key = f"ent_{name}_centroid_3d"
            if key not in data.files:
                continue
            pts = data[key]
            homog = np.c_[pts, np.ones(len(pts), dtype=np.float64)]
            cam_pts = np.einsum("tij,tj->ti", world_to_cam, homog)
            denom = -cam_pts[:, 2:3]
            with np.errstate(divide="ignore", invalid="ignore"):
                xy = 0.5 + cam_pts[:, :2] / denom * np.array([focal * height / width, -focal])
            invalid = (cam_pts[:, 2] >= 0) | ~np.isfinite(xy).all(axis=1) | (xy < 0).any(axis=1) | (xy > 1).any(axis=1)
            xy[invalid] = np.nan
            valid = np.isfinite(xy).all(axis=1)
            if int(valid.sum()) < min_valid_frames:
                continue
            if float(np.linalg.norm(np.ptp(xy[valid], axis=0))) < min_travel:
                continue
            is_duplicate = False
            for existing in result.values():
                dists = np.linalg.norm(existing - xy, axis=1)
                if int(np.isfinite(dists).sum()) >= 6 and float(np.nanmedian(dists)) < dedup_median_dist:
                    is_duplicate = True
                    break
            if not is_duplicate:
                result[name] = xy
    return result


def verify_entity_lock(
    source_tracks: dict[str, np.ndarray],
    candidate_projected: dict[str, Any],
    *,
    threshold: float = 0.22,
    min_candidate_travel: float = 0.01,
) -> dict[str, Any]:
    """Match moving source tracks one-to-one against projected candidate entity groups."""
    ids = list(source_tracks.keys())
    groups = list(candidate_projected.keys())
    if not ids:
        return {
            "passed": True,
            "source_movers": [],
            "group_count": len(groups),
            "matches": [],
            "missing": [],
            "threshold": float(threshold),
        }

    cost = np.full((len(ids), len(groups)), 10.0, dtype=np.float64)
    for i, ent_id in enumerate(ids):
        src_xy = np.asarray(source_tracks[ent_id], dtype=np.float64)
        src_valid = np.isfinite(src_xy).all(axis=1)
        min_overlap = max(6, int(np.ceil(0.6 * int(src_valid.sum()))))
        for j, grp in enumerate(groups):
            cand_xy = np.asarray(candidate_projected[grp], dtype=np.float64)
            if cand_xy.shape != src_xy.shape:
                continue
            ok = src_valid & np.isfinite(cand_xy).all(axis=1)
            if int(ok.sum()) < min_overlap:
                continue
            if float(np.linalg.norm(np.ptp(cand_xy[ok], axis=0))) < min_candidate_travel:
                continue
            d_src = src_xy[ok] - src_xy[ok][0]
            d_cand = cand_xy[ok] - cand_xy[ok][0]
            cost[i, j] = float(np.median(np.linalg.norm(src_xy[ok] - cand_xy[ok], axis=1))) + 0.35 * float(
                np.median(np.linalg.norm(d_src - d_cand, axis=1))
            )

    if len(groups) == 0:
        return {
            "passed": False,
            "source_movers": ids,
            "group_count": 0,
            "matches": [],
            "missing": sorted(ids),
            "threshold": float(threshold),
        }

    row_idx, col_idx = linear_sum_assignment(cost + 100.0 * (cost > threshold))
    matches = [(ids[i], groups[j], round(float(cost[i, j]), 4)) for i, j in zip(row_idx, col_idx, strict=True)]
    matched_ids = {ids[i] for i, j in zip(row_idx, col_idx, strict=True) if cost[i, j] <= threshold}
    missing = sorted(set(ids) - matched_ids)
    return {
        "passed": len(missing) == 0,
        "source_movers": ids,
        "group_count": len(groups),
        "matches": matches,
        "missing": missing,
        "threshold": float(threshold),
    }


def _resample_track(track_xy: np.ndarray, target_len: int) -> np.ndarray:
    if len(track_xy) == target_len or len(track_xy) == 0 or target_len == 0:
        return track_xy
    idx = np.clip(np.round(np.linspace(0, len(track_xy) - 1, target_len)).astype(int), 0, len(track_xy) - 1)
    return track_xy[idx]


def evaluate_entity_lock_from_ref(
    ref_dir: str | Path,
    candidate_projected: dict[str, Any],
    *,
    threshold: float = 0.22,
) -> dict[str, Any]:
    """Load source motion tracks from `ref_dir`, align frame length if needed, and verify entity lock."""
    src_tracks = extract_source_motion_tracks(ref_dir)
    if not src_tracks or not candidate_projected:
        return verify_entity_lock(src_tracks, candidate_projected, threshold=threshold)
    first_cand = np.asarray(next(iter(candidate_projected.values())), dtype=np.float64)
    target_len = len(first_cand)
    aligned = {k: _resample_track(v, target_len) for k, v in src_tracks.items()}
    return verify_entity_lock(aligned, candidate_projected, threshold=threshold)
