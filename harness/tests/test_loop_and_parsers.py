"""Offline unit tests for action parsing, prompt rendering, and SHA-256 / entity-lock DONE gating."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from harness4d.config import EventSamplingConfig, HarnessConfig
from harness4d.loop import parse_frames_request, parse_track4d_request, render_system_prompt, run_episode
from harness4d.model import MockClient
from harness4d.sandbox import LocalSandbox


def _make_video(path: Path, n_frames: int = 12, fps: float = 6.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n_frames):
        frame = np.full((48, 64, 3), 35, dtype=np.uint8)
        x = 6 + i * 3
        frame[14:32, x : x + 12] = (70, 180, 230)
        writer.write(frame)
    writer.release()


def test_parsers() -> None:
    assert parse_frames_request("start=0.0 end=2.0 count=3", duration=4.0) == [0.0, 1.0, 2.0]
    assert parse_frames_request("0.2, 1.5, 9.9", duration=2.0) == [0.2, 1.5, 1.98]
    req_kv = parse_track4d_request("name=hinge_lid\nframe=5\nbox=[0.1, 0.2, 0.8, 0.9]")
    assert req_kv == {"name": "hinge_lid", "frame_idx": 5, "box_xyxy": [0.1, 0.2, 0.8, 0.9], "point_uv": None}
    req_json = parse_track4d_request('{"name": "p1", "frame": 3, "point": [0.4, 0.5]}')
    assert req_json == {"name": "p1", "frame_idx": 3, "box_xyxy": None, "point_uv": [0.4, 0.5]}


def test_prompt_template_toggles_and_generality() -> None:
    full_prompt = render_system_prompt(HarnessConfig())
    assert "```track4d" in full_prompt
    assert "```check4d" in full_prompt
    assert "film_transparent = False" in full_prompt
    assert "49.1" not in full_prompt
    assert "studio" not in full_prompt.lower()

    bare_cfg = HarnessConfig()
    bare_cfg = replace(
        bare_cfg,
        perception=replace(bare_cfg.perception, enabled=False),
        verification=replace(bare_cfg.verification, enabled=False),
    )
    bare_prompt = render_system_prompt(bare_cfg)
    assert "```track4d" not in bare_prompt
    assert "```check4d" not in bare_prompt


def test_grasp_cannot_disappear_during_scene_repair(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _make_video(video)
    sandbox = LocalSandbox(tmp_path / "ws", video_path=video)
    roles = [["p", "a", "b"], ["q", "d", "c"]]
    data = [
        {"grasp_roles": roles, "pickup": {"blocked": True}},
        {"grasp_roles": roles[:1]},
        {},
        {"grasp_roles": [["q", "c", "d"], ["p", "b", "a"]]},
    ]
    client = MockClient(
        [
            text
            for i in range(len(data))
            for text in (f"```bash\nprintf '{i}' > /workspace/output/result.blend\n```", "DONE")
        ]
    )
    cfg = HarnessConfig()
    cfg = replace(
        cfg,
        perception=replace(
            cfg.perception, prefer_gpu=False, event_sampling=EventSamplingConfig(base_frames=4, extra_frames=2)
        ),
        loop=replace(cfg.loop, max_turns=10),
    )
    records = [dict(status="clean", report_md="Mock report", interaction=row) for row in data]
    with patch("harness4d.loop.run_check4d", side_effect=records):
        meta = run_episode(
            scene_name="demo", video_path=video, sandbox=sandbox, client=client,
            work_log_dir=tmp_path / "logs", config=cfg
        )
    assert meta["done"] and meta["turns"] == 8 and meta["checks_run"] == 4
    assert meta["last_check_summary"]["missing_grasps"] == []
    assert "Restore the missing grasp" in (tmp_path / "logs" / "conversation_slim.json").read_text()


def test_episode_enforces_sha256_and_entity_lock_gates(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _make_video(video)
    sandbox = LocalSandbox(tmp_path / "ws", video_path=video)

    call_count = 0

    def fake_check4d(blend_path: Path, out_dir: Path, **_: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        passed_lock = call_count >= 2
        return {
            "status": "clean" if passed_lock else "needs_refinement",
            "violation_frame_rate": 0.0,
            "solid_containment_frame_rate": 0.0,
            "exceptions": [],
            "moving_groups": ["Entity_A"],
            "entity_lock": {"passed": passed_lock, "missing": [] if passed_lock else ["obj_2"]},
            "report_md": f"# Mock report #{call_count}\n",
        }

    client = MockClient(
        [
            "```bash\nprintf 'v1' > /workspace/output/result.blend\n```",
            "DONE",  # rejected because entity_lock failed on v1
            "```bash\nprintf 'v2' > /workspace/output/result.blend\n```",
            "DONE",  # accepted because v2 passed check4d + entity_lock
        ]
    )
    cfg = HarnessConfig()
    cfg = replace(
        cfg,
        perception=replace(cfg.perception, prefer_gpu=False, event_sampling=EventSamplingConfig(base_frames=4, extra_frames=2)),
        loop=replace(cfg.loop, max_turns=6),
    )
    with patch("harness4d.loop.run_check4d", side_effect=fake_check4d):
        meta = run_episode(scene_name="demo", video_path=video, sandbox=sandbox, client=client, work_log_dir=tmp_path / "logs", config=cfg)

    assert meta["done"] is True
    assert meta["checks_run"] == 2
    assert meta["frames_seen"] == 6
    assert meta["turns"] == 4


def test_frozen_repair_must_keep_target_and_evidence(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    _make_video(video)
    workspace = LocalSandbox(tmp_path / "work", video_path=video)
    groups = [["x"], ["p", "q"]]
    roles = [["x", "p", "q"]]
    parent = dict(
        actor_groups=groups, grasp_roles=roles, start=1, substeps=2, samples=3, fps=6,
        windows=[[1, 2]], blend_sha256="a" * 64,
        payload_motion={"x": dict(stable=True, topology="closed", vertices=5, centers_mm=[[0, 0, 0]] * 3)},
    )
    opts = HarnessConfig()
    cfg = replace(
        opts, loop=replace(opts.loop, require_verified_sha_for_done=False, max_turns=14),
        perception=replace(
            opts.perception, prefer_gpu=False, event_sampling=EventSamplingConfig(base_frames=4, extra_frames=2)
        ),
    )
    failures = ["partial", "changed", "old", "missing", "drift", "ok"]
    client = MockClient(
        [msg for s in failures for msg in (f"```bash\nprintf {s} > /workspace/output/result.blend\n```", "DONE")]
    )

    def inspect(blend, _, **kw):
        assert kw["motion_reference"] == parent and kw["motion_budget_mm"] == 2 and kw["interaction_substeps"] == 2
        phase = blend.read_text()
        digest = hashlib.sha256(blend.read_bytes()).hexdigest()
        f = dict(
            parent_sha256="b" * 64 if phase == "changed" else parent["blend_sha256"],
            candidate_sha256="c" * 64 if phase == "old" else digest,
            limit_mm=2, animation_passed=phase != "drift", passed=True,
            replays={"direct": dict(passed=True, complete=phase != "partial")},
        )
        data = {"grasp_roles": roles}
        if phase != "missing":
            data["frozen_motion"] = f
        return dict(report_md="Report", blend_sha256=digest, interaction=data, status="clean")

    args = dict(
        scene_name="episode", video_path=video, sandbox=workspace, client=client, work_log_dir=tmp_path / "out",
        motion_reference=parent,
    )
    with pytest.raises(ValueError, match="together"):
        run_episode(**args, config=cfg)
    off = replace(cfg, verification=replace(cfg.verification, enabled=False))
    with pytest.raises(ValueError, match="verification"):
        run_episode(**args, config=off, motion_budget_mm=2)
    with patch("harness4d.loop.run_check4d", side_effect=inspect):
        meta = run_episode(**args, config=cfg, motion_budget_mm=2)
    assert meta["done"] and meta["turns"] == 12 and meta["checks_run"] == 6
    assert meta["last_check_summary"]["frozen_motion_passed"]
    history = (tmp_path / "out" / "conversation_slim.json").read_text()
    assert history.count("frozen motion check did not pass") == 5
