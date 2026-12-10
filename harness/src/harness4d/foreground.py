"""Background-agnostic adaptive foreground mask routing (RGB-only, no category labels)."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

SalientMaskFn = Callable[[np.ndarray], np.ndarray]


def _border_pixels(frames: np.ndarray, margin: int = 5) -> np.ndarray:
    m = max(1, min(margin, frames.shape[1] // 4, frames.shape[2] // 4))
    ch = frames.shape[-1]
    return np.concatenate(
        [
            frames[:, :m, :, :].reshape(-1, ch),
            frames[:, -m:, :, :].reshape(-1, ch),
            frames[:, :, :m, :].reshape(-1, ch),
            frames[:, :, -m:, :].reshape(-1, ch),
        ],
        axis=0,
    )


def _is_uniform_background(frames_rgb: np.ndarray, max_std: float = 18.0) -> bool:
    """Detect low-variance uniform backgrounds of any color (light, mid, or dark)."""
    border = _border_pixels(frames_rgb).astype(np.float32)
    return float(border.std(axis=0).mean()) < max_std


def _uniform_bg_mask(frames_rgb: np.ndarray) -> np.ndarray:
    border = _border_pixels(frames_rgb, margin=6).astype(np.float32)
    bg_med = np.median(border, axis=0)
    border_std = float(border.std(axis=0).mean())
    diff = np.linalg.norm(frames_rgb.astype(np.float32) - bg_med[None, None, None, :], axis=-1)
    fg = diff > max(18.0, 2.2 * border_std)
    return _clean_masks(fg)


def _temporal_motion_mask(frames_rgb: np.ndarray, threshold: float = 22.0) -> np.ndarray:
    med_frame = np.median(frames_rgb.astype(np.float32), axis=0)
    diff = np.linalg.norm(frames_rgb.astype(np.float32) - med_frame[None, ...], axis=-1)
    return _clean_masks(diff > threshold)


def _border_palette_mask(frames_rgb: np.ndarray, clusters: int = 4, max_q90_spread: float = 15.0) -> np.ndarray | None:
    """Exclude repeated flat/patterned borders when border colors form tight RGB clusters."""
    border = _border_pixels(frames_rgb).astype(np.float32)
    stride = max(1, len(border) // 4096)
    sample = np.ascontiguousarray(border[::stride])
    k = min(clusters, len(sample))
    if k < 1:
        return None
    cv2.setRNGSeed(29)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.1)
    _, labels, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    spread = np.linalg.norm(sample - centers[labels.ravel()], axis=1)
    if float(np.quantile(spread, 0.90)) > max_q90_spread:
        return None
    threshold = max(18.0, float(np.quantile(spread, 0.98)) * 1.5)
    open_k = np.ones((3, 3), dtype=np.uint8)
    close_k = np.ones((5, 5), dtype=np.uint8)
    out: list[np.ndarray] = []
    for frame in frames_rgb:
        f32 = frame.astype(np.float32)
        dist = np.minimum.reduce([np.linalg.norm(f32 - center, axis=2) for center in centers])
        fg = (dist > threshold).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, open_k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_k)
        _, comp_labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        keep = (stats[:, cv2.CC_STAT_AREA] > fg.size * 0.0003)[comp_labels] & (comp_labels != 0)
        out.append(keep)
    return np.stack(out, axis=0)


def _clean_masks(masks: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = np.zeros(masks.shape, dtype=bool)
    for idx in range(len(masks)):
        m = cv2.morphologyEx(masks[idx].astype(np.uint8), cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        cleaned[idx] = m.astype(bool)
    return cleaned


def route_foreground_masks(
    frames_rgb: np.ndarray,
    *,
    mode: str = "auto",
    salient_masks: np.ndarray | None = None,
    salient_fn: SalientMaskFn | None = None,
) -> tuple[np.ndarray, str]:
    """Return `(masks_bool[T, H, W], route_name)` without assuming a white studio backdrop."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) RGB video array, got {frames_rgb.shape}")
    if mode == "uniform_bg":
        return _uniform_bg_mask(frames_rgb), "uniform_bg"
    if mode == "motion":
        return _temporal_motion_mask(frames_rgb), "motion"

    sal = salient_masks
    if sal is None and salient_fn is not None:
        sal = np.asarray(salient_fn(frames_rgb), dtype=bool)

    if mode == "salient":
        if sal is None:
            raise ValueError("foreground_mode='salient' requires `salient_masks` or `salient_fn`.")
        return sal.astype(bool), "salient"
    if mode != "auto":
        raise ValueError(f"Unsupported foreground mode: {mode!r}")

    if _is_uniform_background(frames_rgb):
        return _uniform_bg_mask(frames_rgb), "uniform_bg"

    if sal is not None:
        sal_b = sal.astype(bool)
        area_med = float(np.median(sal_b.mean(axis=(1, 2))))
        border_frac = float(_border_pixels(sal_b[..., None].astype(np.float32)).mean())
        if area_med <= 0.65 and border_frac <= 0.18:
            return sal_b, "salient"

    palette_fg = _border_palette_mask(frames_rgb)
    if palette_fg is not None:
        return palette_fg, "border_palette"

    return _temporal_motion_mask(frames_rgb), "temporal_fallback"


def estimate_foreground_masks(
    frames_rgb: np.ndarray,
    *,
    mode: str = "auto",
    salient_masks: np.ndarray | None = None,
    salient_fn: SalientMaskFn | None = None,
) -> np.ndarray:
    """Convenience wrapper returning only the boolean `(T, H, W)` foreground masks."""
    masks, _ = route_foreground_masks(frames_rgb, mode=mode, salient_masks=salient_masks, salient_fn=salient_fn)
    return masks
