"""Standalone read-only helper for loading `ref_4d` arrays inside Blender/Python scripts.

Copied verbatim into each workspace `ref_4d/` directory so generated `bpy` code has zero
dependency on the host `harness4d` installation.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FOVY_DEG = 50.0

# 180-deg rotation about local +X converting OpenCV camera (+X right, +Y down, +Z forward)
# into Blender/OpenGL camera (+X right, +Y up, -Z forward).
_CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def _default_ref_dir(ref_dir: str | Path | None) -> Path:
    if ref_dir is not None:
        return Path(ref_dir)
    env_dir = os.environ.get("HARNESS4D_REF_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent


def opencv_cam_to_blender_matrix_world(cam_to_world_cv: np.ndarray) -> np.ndarray:
    """Convert `(..., 4, 4)` OpenCV camera-to-world matrices into right-handed Blender `matrix_world`."""
    arr = np.asarray(cam_to_world_cv, dtype=np.float64)
    if arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) camera matrix, got {arr.shape}")
    out = arr @ _CV_TO_BLENDER_CAM
    rot = out[..., :3, :3]
    u, _, vt = np.linalg.svd(rot)
    r_clean = u @ vt
    det = np.linalg.det(r_clean)
    if np.any(det < 0):
        u_fix = u.copy()
        u_fix[..., :, -1] *= np.where(det < 0, -1.0, 1.0)[..., None]
        r_clean = u_fix @ vt
    out = out.copy()
    out[..., :3, :3] = r_clean
    out[..., 3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def intrinsics_to_fovy_deg(fy: float, height: int, default: float = DEFAULT_FOVY_DEG) -> float:
    if fy <= 0 or height <= 0:
        return float(default)
    return float(math.degrees(2.0 * math.atan(0.5 * float(height) / float(fy))))


def load_scene_meta(ref_dir: str | Path | None = None) -> dict[str, Any]:
    ref_path = _default_ref_dir(ref_dir)
    meta_path = ref_path / "scene_ref.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"scene_ref.json not found in {ref_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def get_camera_blender_matrices(ref_dir: str | Path | None = None) -> tuple[float, np.ndarray]:
    """Return `(fovy_deg, cam_matrices_world)` with shape `(T, 4, 4)` in Blender camera convention."""
    ref_path = _default_ref_dir(ref_dir)
    meta = load_scene_meta(ref_path)
    npz_path = ref_path / "scene_ref.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"scene_ref.npz not found in {ref_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        raw_poses = np.asarray(data["camera_c2w"], dtype=np.float64)

    convention = str(meta.get("camera_convention", "blender")).lower()
    poses_bl = opencv_cam_to_blender_matrix_world(raw_poses) if convention == "opencv" else raw_poses.copy()
    fovy_deg = float(meta.get("camera_fovy_deg", DEFAULT_FOVY_DEG))
    return fovy_deg, poses_bl


def list_entities(ref_dir: str | Path | None = None) -> list[str]:
    """List available tracked entity and sub-part identifiers."""
    ref_path = _default_ref_dir(ref_dir)
    names: list[str] = []
    meta_file = ref_path / "scene_ref.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        for ent in meta.get("entities", []):
            eid = ent.get("id")
            if eid and eid not in names:
                names.append(str(eid))
    tracks_dir = ref_path / "tracks"
    if tracks_dir.is_dir():
        for path in sorted(tracks_dir.glob("*.npz")):
            if path.stem not in names:
                names.append(path.stem)
    return names


def get_entity_track(name: str, ref_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load 4D reference arrays for entity or sub-part `name`.

    Unobserved/occluded frames contain `NaN` in 3D geometry arrays and `False` in `visible`.
    """
    ref_path = _default_ref_dir(ref_dir)
    part_npz = ref_path / "tracks" / f"{name}.npz"
    if part_npz.is_file():
        with np.load(part_npz, allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}

    scene_npz = ref_path / "scene_ref.npz"
    if not scene_npz.is_file():
        raise FileNotFoundError(f"Neither {part_npz} nor {scene_npz} exists")

    prefix = f"ent_{name}_"
    out: dict[str, np.ndarray] = {}
    with np.load(scene_npz, allow_pickle=False) as data:
        if "frames" in data.files:
            out["frames"] = data["frames"].copy()
        for key in data.files:
            if key.startswith(prefix):
                out[key[len(prefix) :]] = data[key].copy()

    if "centroid_3d" not in out:
        raise KeyError(f"Track '{name}' not found in {ref_path}. Available: {list_entities(ref_path)}")
    return out


def get_observed_keyframes(
    name: str,
    ref_dir: str | Path | None = None,
    max_keys: int = 10,
) -> list[dict[str, Any]]:
    """Return up to `max_keys` non-occluded keyframes with 3D centroid, extent, and yaw."""
    track = get_entity_track(name, ref_dir=ref_dir)
    vis = np.asarray(track["visible"], dtype=bool)
    centroids = np.asarray(track["centroid_3d"], dtype=np.float64)
    bmin = np.asarray(track.get("bbox_min_3d", centroids), dtype=np.float64)
    bmax = np.asarray(track.get("bbox_max_3d", centroids), dtype=np.float64)
    axes = np.asarray(track.get("principal_axis_3d", np.tile([1.0, 0.0, 0.0], (len(vis), 1))), dtype=np.float64)
    frames = np.asarray(track.get("frames", np.arange(len(vis))), dtype=int)

    valid_idx = np.where(vis & np.all(np.isfinite(centroids), axis=-1))[0]
    if len(valid_idx) == 0:
        return []
    if len(valid_idx) > max_keys:
        pick = np.linspace(0, len(valid_idx) - 1, max_keys, dtype=int)
        valid_idx = valid_idx[np.unique(pick)]

    records: list[dict[str, Any]] = []
    for idx in valid_idx:
        ext = np.maximum(bmax[idx] - bmin[idx], 1e-3)
        ax = axes[idx]
        records.append(
            {
                "frame_idx": int(frames[idx]),
                "blender_frame": int(frames[idx]) + 1,
                "centroid_xyz": [round(float(v), 4) for v in centroids[idx]],
                "visible_extent_xyz": [round(float(v), 4) for v in ext],
                "yaw_rad": round(float(math.atan2(float(ax[1]), float(ax[0]))), 4),
            }
        )
    return records
