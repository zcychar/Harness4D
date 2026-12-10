"""Unified command-line interface for `harness4d` (`observe`, `track`, `check`, `run`)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .check import run_check4d
from .config import EventSamplingConfig, HarnessConfig, load_config
from .loop import run_episode
from .model import OpenAICompatClient
from .observe import init_scene_reference
from .sandbox import LocalSandbox
from .track import track_region_on_demand


def _apply_sampling_overrides(cfg: HarnessConfig, args: argparse.Namespace) -> EventSamplingConfig:
    ev = cfg.perception.event_sampling
    return replace(
        ev,
        strategy=args.sampling_strategy or ev.strategy,
        base_frames=ev.base_frames if args.base_frames is None else args.base_frames,
        extra_frames=ev.extra_frames if args.extra_frames is None else args.extra_frames,
        min_frame_gap=ev.min_frame_gap if args.min_frame_gap is None else args.min_frame_gap,
        sheet_cols=ev.sheet_cols if args.sheet_cols is None else args.sheet_cols,
    )


def _add_sampling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sampling-strategy", choices=["event_window", "uniform"], default=None)
    parser.add_argument("--base-frames", type=int, default=None, help="Equal-duration window anchor count (default: 12)")
    parser.add_argument("--extra-frames", type=int, default=None, help="Additional transition event frames (default: 4)")
    parser.add_argument("--min-frame-gap", type=int, default=None, help="Minimum index gap between selected frames")
    parser.add_argument("--sheet-cols", type=int, default=None, help="Columns in event_sheet.jpg (default: 4)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness4d", description="Minimal 4D perception & physical verification harness.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config overriding defaults.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_obs = sub.add_parser("observe", help="Extract initial 4D reference bundle for a monocular video.")
    p_obs.add_argument("video", type=Path)
    p_obs.add_argument("--out", type=Path, required=True)
    p_obs.add_argument("--scene-name", type=str, default=None)
    p_obs.add_argument("--foreground-mode", choices=["auto", "uniform_bg", "salient", "motion"], default=None)
    p_obs.add_argument("--max-side", type=int, default=None)
    p_obs.add_argument("--cpu-only", action="store_true")
    _add_sampling_args(p_obs)

    p_trk = sub.add_parser("track", help="Track a prompted 2D box or point using a cached ref_4d bundle.")
    p_trk.add_argument("video", type=Path)
    p_trk.add_argument("--ref-dir", type=Path, required=True)
    p_trk.add_argument("--name", type=str, required=True)
    p_trk.add_argument("--frame", type=int, default=0)
    p_trk.add_argument("--box", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    p_trk.add_argument("--point", type=float, nargs=2, default=None, metavar=("U", "V"))
    p_trk.add_argument("--foreground-mode", choices=["auto", "uniform_bg", "salient", "motion"], default=None)
    p_trk.add_argument("--gpu", action="store_true")

    p_chk = sub.add_parser("check", help="Run full-timeline headless Blender physical & visual audit.")
    p_chk.add_argument("blend", type=Path)
    p_chk.add_argument("--out", type=Path, required=True)
    p_chk.add_argument("--video", type=Path, default=None)
    p_chk.add_argument("--ref-dir", type=Path, default=None)
    p_chk.add_argument("--blender-bin", type=str, default=None)
    p_chk.add_argument("--foreground-mode", choices=["auto", "uniform_bg", "salient", "motion"], default=None)
    p_chk.add_argument("--no-render", action="store_true")

    p_run = sub.add_parser("run", help="Run the full multi-turn reconstruction agent loop on a video.")
    p_run.add_argument("video", type=Path)
    p_run.add_argument("--workspace", type=Path, required=True)
    p_run.add_argument("--log-dir", type=Path, required=True)
    p_run.add_argument("--scene-name", type=str, default=None)
    p_run.add_argument("--ref-dir", type=Path, default=None, help="Reuse a precomputed ref_4d directory.")
    p_run.add_argument("--model", type=str, default=None)
    p_run.add_argument("--base-url", type=str, default=None)
    p_run.add_argument("--blender-bin", type=str, default=None)
    p_run.add_argument("--foreground-mode", choices=["auto", "uniform_bg", "salient", "motion"], default=None)
    p_run.add_argument("--max-turns", type=int, default=None)
    p_run.add_argument("--no-obs", action="store_true", help="Disable initial obs4d reference extraction.")
    p_run.add_argument("--no-check", action="store_true", help="Disable check4d verification loop.")
    p_run.add_argument("--cpu-only", action="store_true")
    _add_sampling_args(p_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "observe":
        sampling = _apply_sampling_overrides(cfg, args)
        meta = init_scene_reference(
            args.video,
            args.out,
            scene_name=args.scene_name,
            prefer_gpu=False if args.cpu_only else cfg.perception.prefer_gpu,
            max_side=args.max_side or cfg.perception.max_side,
            foreground_mode=args.foreground_mode or cfg.perception.foreground_mode,
            event_sampling=sampling,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "scene": meta["scene_name"],
                    "entities": len(meta["entities"]),
                    "sampled_frames": len(meta.get("event_schedule", [])),
                    "foreground_route": meta.get("foreground_route"),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "track":
        res = track_region_on_demand(
            args.video,
            args.ref_dir,
            name=args.name,
            frame_idx=args.frame,
            box_xyxy=args.box,
            point_uv=args.point,
            foreground_mode=args.foreground_mode or cfg.perception.foreground_mode,
            prefer_gpu=args.gpu,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "check":
        res = run_check4d(
            args.blend,
            args.out,
            video_path=args.video,
            ref_dir=args.ref_dir,
            blender_bin=args.blender_bin or cfg.sandbox.blender_bin,
            config=cfg.verification,
            foreground_mode=args.foreground_mode or cfg.perception.foreground_mode,
            no_render=True if args.no_render else None,
        )
        print(res["report_md"])
        return 0

    if args.command == "run":
        sampling = _apply_sampling_overrides(cfg, args)
        cfg = replace(
            cfg,
            model=replace(
                cfg.model,
                name=args.model or cfg.model.name,
                base_url=args.base_url or cfg.model.base_url,
            ),
            sandbox=replace(cfg.sandbox, blender_bin=args.blender_bin or cfg.sandbox.blender_bin),
            perception=replace(
                cfg.perception,
                enabled=False if args.no_obs else cfg.perception.enabled,
                prefer_gpu=False if args.cpu_only else cfg.perception.prefer_gpu,
                foreground_mode=args.foreground_mode or cfg.perception.foreground_mode,
                event_sampling=sampling,
            ),
            verification=replace(cfg.verification, enabled=False if args.no_check else cfg.verification.enabled),
            loop=replace(cfg.loop, max_turns=args.max_turns or cfg.loop.max_turns),
        )
        client = OpenAICompatClient(cfg.model)
        sandbox = LocalSandbox(args.workspace, video_path=args.video, blender_bin=cfg.sandbox.blender_bin)
        summary = run_episode(
            scene_name=args.scene_name or args.video.stem,
            video_path=args.video,
            sandbox=sandbox,
            client=client,
            work_log_dir=args.log_dir,
            config=cfg,
            precomputed_ref_dir=args.ref_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
