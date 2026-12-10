"""Tests for background-agnostic foreground routing and source-view entity lock."""

from __future__ import annotations

import numpy as np
import pytest

from harness4d.entity_lock import verify_entity_lock
from harness4d.foreground import route_foreground_masks


@pytest.mark.parametrize("bg_color,fg_color", [((25, 30, 38), (220, 180, 70)), ((245, 245, 245), (40, 90, 180)), ((30, 140, 60), (200, 45, 45))])
def test_uniform_background_any_color(bg_color: tuple[int, int, int], fg_color: tuple[int, int, int]) -> None:
    frames = np.full((6, 64, 64, 3), bg_color, dtype=np.uint8)
    frames[:, 20:44, 22:42] = fg_color
    masks, route = route_foreground_masks(frames, mode="auto")
    assert route == "uniform_bg"
    assert masks[:, 24:40, 26:38].all()
    assert not masks[:, :10, :10].any()


def test_auto_routes_to_salient_when_textured_and_clean() -> None:
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 255, size=(6, 64, 64, 3), dtype=np.uint8)
    sal = np.zeros((6, 64, 64), dtype=bool)
    sal[:, 18:46, 18:46] = True
    masks, route = route_foreground_masks(frames, mode="auto", salient_masks=sal)
    assert route == "salient"
    assert np.array_equal(masks, sal)


def test_auto_switches_to_border_palette_on_checkerboard_flood() -> None:
    yy, xx = np.indices((64, 64))
    checker = (((yy // 4) + (xx // 4)) % 2) == 0
    base = np.where(checker[..., None], np.array([20, 20, 20]), np.array([235, 235, 235])).astype(np.uint8)
    frames = np.repeat(base[None, ...], 5, axis=0)
    frames[:, 22:44, 22:44] = np.array([210, 40, 40], dtype=np.uint8)
    flooded_sal = np.ones((5, 64, 64), dtype=bool)
    masks, route = route_foreground_masks(frames, mode="auto", salient_masks=flooded_sal)
    assert route == "border_palette"
    assert masks[:, 26:40, 26:40].mean() > 0.9
    assert masks[:, :10, :10].mean() < 0.05


def test_entity_lock_one_to_one_matching() -> None:
    track_a = np.c_[np.linspace(0.1, 0.4, 32), np.full(32, 0.3)]
    track_b = track_a + np.array([0.4, 0.4])
    source = {"obj_1": track_a, "obj_2": track_b}

    assert verify_entity_lock(source, {"grp_b": track_b, "grp_a": track_a})["passed"]
    assert not verify_entity_lock(source, {"grp_only": track_b})["passed"]
    assert not verify_entity_lock(source, {"grp_1": track_b, "grp_2": track_b})["passed"]
    assert not verify_entity_lock(source, {"grp_1": track_a, "grp_static": np.tile(track_b[0], (32, 1))})["passed"]
    assert verify_entity_lock({}, {})["passed"]
