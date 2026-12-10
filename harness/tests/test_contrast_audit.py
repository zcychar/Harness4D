"""Tests verifying boundary contrast audit operates relative to the actual background (not pure white)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from harness4d.check import compute_visual_and_contour_audit


def _write_frame_pair(work_dir: Path, bg_rgb: tuple[int, int, int], fg_rgb: tuple[int, int, int]) -> np.ndarray:
    h, w = 64, 64
    src = np.full((4, h, w, 3), bg_rgb, dtype=np.uint8)
    src[:, 16:48, 16:48] = (200, 160, 60)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[16:48, 16:48, :3] = fg_rgb
    rgba[16:48, 16:48, 3] = 255
    Image.fromarray(rgba, mode="RGBA").save(work_dir / "cam_f0001.png")

    opaque = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    opaque[16:48, 16:48] = fg_rgb
    Image.fromarray(opaque, mode="RGB").save(work_dir / "cam_rgb_f0001.png")
    return src


def test_dark_object_on_dark_background_flags_low_contrast(tmp_path: Path) -> None:
    src = _write_frame_pair(tmp_path, bg_rgb=(20, 20, 20), fg_rgb=(24, 24, 24))
    audit = compute_visual_and_contour_audit({"diagnostic_frames": [1], "frame_range": [1, 4]}, tmp_path, src)
    assert audit["fg_silhouette_iou"] >= 0.98
    assert audit["low_contrast_boundary_rate"] == 1.0


def test_bright_object_on_dark_background_passes_contrast(tmp_path: Path) -> None:
    src = _write_frame_pair(tmp_path, bg_rgb=(20, 20, 20), fg_rgb=(235, 235, 235))
    audit = compute_visual_and_contour_audit({"diagnostic_frames": [1], "frame_range": [1, 4]}, tmp_path, src)
    assert audit["fg_silhouette_iou"] >= 0.98
    assert audit["low_contrast_boundary_rate"] == 0.0
