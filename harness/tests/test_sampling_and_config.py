"""Tests for YAML configuration loading and parameterized event-window frame sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from harness4d.config import EventSamplingConfig, load_config
from harness4d.observe import render_event_sheet, select_event_window_frames


def _dummy_video(t_len: int = 48, h: int = 48, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(7)
    frames = np.full((t_len, h, w, 3), 40, dtype=np.uint8)
    for t in range(t_len):
        x = 6 + int((w - 20) * t / max(1, t_len - 1))
        frames[t, 14:34, x : x + 12] = rng.integers(140, 240, size=(20, 12, 3), dtype=np.uint8)
    return frames


def test_load_default_and_override_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS4D_MODEL", "demo-vlm")
    monkeypatch.setenv("BLENDER_BIN", "custom-blender")
    override = tmp_path / "custom.yaml"
    override.write_text(
        """
perception:
  foreground_mode: motion
  event_sampling:
    strategy: event_window
    base_frames: 6
    extra_frames: 3
    min_frame_gap: 2
    sheet_cols: 3
loop:
  max_turns: 7
""",
        encoding="utf-8",
    )
    cfg = load_config(override)
    assert cfg.model.name == "demo-vlm"
    assert cfg.sandbox.blender_bin == "custom-blender"
    assert cfg.perception.foreground_mode == "motion"
    assert cfg.perception.event_sampling == EventSamplingConfig(
        strategy="event_window", base_frames=6, extra_frames=3, min_frame_gap=2, sheet_cols=3
    )
    assert cfg.loop.max_turns == 7
    assert cfg.verification.enable_entity_lock is True


def test_event_sampling_validation() -> None:
    with pytest.raises(ValueError):
        EventSamplingConfig(strategy="invalid")
    with pytest.raises(ValueError):
        EventSamplingConfig(base_frames=0, extra_frames=0)
    with pytest.raises(ValueError):
        EventSamplingConfig(base_frames=-1, extra_frames=4)
    with pytest.raises(ValueError):
        EventSamplingConfig(base_frames=4, extra_frames=2, min_frame_gap=0)


@pytest.mark.parametrize("base_frames,extra_frames", [(4, 2), (8, 0), (12, 4), (14, 6)])
def test_event_window_custom_counts(tmp_path: Path, base_frames: int, extra_frames: int) -> None:
    frames = _dummy_video(t_len=60)
    occ = [{"entity": "obj_1", "probable_occluder": "obj_2", "pre_occlusion_frame": 11, "post_reappear_frame": 27}]
    prox = [{"pair": ["obj_1", "obj_2"], "proximity_intervals": [[18, 24]]}]
    landmarks = {"peak_motion_frames": [35, 44], "inflection_frames": [51]}
    cfg = EventSamplingConfig(strategy="event_window", base_frames=base_frames, extra_frames=extra_frames, min_frame_gap=1)

    schedule = select_event_window_frames(frames, 10.0, landmarks, occ, prox, [], sampling=cfg)
    assert len(schedule) == base_frames + extra_frames
    assert schedule[0]["frame_idx"] == 0
    assert schedule[-1]["frame_idx"] == 59
    assert sum(1 for s in schedule if s["role"] == "BASE") == base_frames
    assert sum(1 for s in schedule if s["role"] == "EXTRA") == extra_frames

    sheet = tmp_path / f"sheet_{base_frames}_{extra_frames}.jpg"
    render_event_sheet(frames, schedule, sheet, cols=5)
    assert sheet.is_file()
    with Image.open(sheet) as im:
        expected_rows = (len(schedule) + 4) // 5
        assert im.size == (min(5, len(schedule)) * 280, expected_rows * 224)


def test_uniform_sampling_strategy() -> None:
    frames = _dummy_video(t_len=31)
    cfg = EventSamplingConfig(strategy="uniform", base_frames=5, extra_frames=2)
    schedule = select_event_window_frames(frames, 10.0, {}, [], [], [], sampling=cfg)
    assert [item["frame_idx"] for item in schedule] == [0, 5, 10, 15, 20, 25, 30]
    assert all(item["role"] == "BASE" for item in schedule)
