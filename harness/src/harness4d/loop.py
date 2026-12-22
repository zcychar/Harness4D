"""Minimal multi-turn 4D reconstruction agent loop governed by SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from .check import compare_payload_motion, run_check4d
from .config import DEFAULT_PROMPTS_DIR, HarnessConfig
from .model import CompletionClient, encode_image_file_part, text_part
from .observe import init_scene_reference
from .sandbox import Sandbox
from .track import track_region_on_demand

BASH_BLOCK_RE = re.compile(r"```bash\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FRAMES_BLOCK_RE = re.compile(r"```frames\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
TRACK4D_BLOCK_RE = re.compile(r"```track4d\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
CHECK4D_BLOCK_RE = re.compile(r"```check4d(?:\s*\n(.*?))?```", re.DOTALL | re.IGNORECASE)

_KV_FLOAT_RE = re.compile(r"(count|start|end)\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_FLOAT_RE = re.compile(r"-?[0-9]+\.?[0-9]*|-?\.[0-9]+")


def _truncate_output(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_video_duration(video_path: Path) -> tuple[float, int, float]:
    """Return `(duration_sec, num_frames, fps)` using OpenCV with an ffprobe fallback."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 8.0)
        cap.release()
        if n_frames > 0 and fps > 0:
            return round(n_frames / fps, 3), n_frames, fps

    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        duration = float(res.stdout.strip())
    except ValueError:
        duration = 4.0
    return duration, max(1, int(round(duration * 8.0))), 8.0


def parse_frames_request(content: str, duration: float, *, max_frames: int = 32) -> list[float]:
    """Parse a ```frames block into sorted timestamps in seconds."""
    kv = {k.lower(): float(v) for k, v in _KV_FLOAT_RE.findall(content)}
    max_t = max(0.0, duration - 0.02) if duration > 0 else 4.0
    if "count" in kv:
        cnt = min(max(1, int(kv["count"])), max_frames)
        start = max(0.0, min(kv.get("start", 0.0), max_t))
        end = max(start, min(kv.get("end", max_t), max_t))
        if cnt == 1:
            return [round(0.5 * (start + end), 3)]
        step = (end - start) / float(cnt - 1)
        return [round(start + i * step, 3) for i in range(cnt)]

    nums = [float(x) for x in _FLOAT_RE.findall(content)]
    return sorted({round(max(0.0, min(t, max_t)), 3) for t in nums})[:max_frames]


def extract_video_frames_jpeg(
    video_path: Path, timestamps: list[float], out_dir: Path
) -> list[tuple[float, int, Path]]:
    """Extract requested timestamps into JPEG images using OpenCV."""
    import cv2
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    n_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 8.0)

    extracted: list[tuple[float, int, Path]] = []
    for ts in timestamps:
        f_idx = int(min(max(0, round(ts * fps)), n_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / float(max(h, w))
            rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        jpg = out_dir / f"frame_{f_idx:04d}_{ts:.2f}s.jpg"
        Image.fromarray(rgb).save(jpg, quality=88)
        extracted.append((ts, f_idx, jpg))
    cap.release()
    return extracted


def parse_track4d_request(content: str) -> dict[str, Any]:
    """Parse a ```track4d block accepting JSON or `key=value` lines."""
    stripped = content.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        return {
            "name": str(data.get("name", "part_track")),
            "frame_idx": int(data.get("frame", data.get("frame_idx", 0))),
            "box_xyxy": data.get("box", data.get("box_xyxy")),
            "point_uv": data.get("point", data.get("point_uv")),
        }

    name_m = re.search(r"name\s*=\s*([A-Za-z0-9_\-]+)", stripped)
    frame_m = re.search(r"frame(?:_idx)?\s*=\s*([0-9]+)", stripped)
    box_m = re.search(r"box(?:_xyxy)?\s*=\s*\[?([^\n\]]+)\]?", stripped)
    pt_m = re.search(r"point(?:_uv)?\s*=\s*\[?([^\n\]]+)\]?", stripped)

    box_vals = [float(x) for x in _FLOAT_RE.findall(box_m.group(1))][:4] if box_m else None
    pt_vals = [float(x) for x in _FLOAT_RE.findall(pt_m.group(1))][:2] if pt_m else None
    return {
        "name": name_m.group(1) if name_m else "part_track",
        "frame_idx": int(frame_m.group(1)) if frame_m else 0,
        "box_xyxy": box_vals if (box_vals and len(box_vals) == 4) else None,
        "point_uv": pt_vals if (pt_vals and len(pt_vals) == 2) else None,
    }


def render_system_prompt(config: HarnessConfig, *, prompts_dir: Path | None = None) -> str:
    """Render the system prompt from Jinja2 using structured capability flags."""
    template_ref = Path(config.loop.prompt_template)
    if template_ref.is_file():
        search_dir, template_name = template_ref.parent, template_ref.name
    else:
        search_dir, template_name = prompts_dir or DEFAULT_PROMPTS_DIR, config.loop.prompt_template
    env = Environment(loader=FileSystemLoader(str(search_dir)), autoescape=False, trim_blocks=True, lstrip_blocks=True)
    tmpl = env.get_template(template_name)
    return tmpl.render(
        enable_obs4d=config.perception.enabled,
        enable_track4d=config.perception.enable_on_demand_track,
        enable_check4d=config.verification.enabled,
        enable_entity_lock=config.verification.enable_entity_lock,
        require_opaque_rgb_world=config.verification.require_opaque_rgb_world,
        max_frames_per_request=config.perception.max_frames_per_request,
    ).strip()


def run_episode(
    *,
    scene_name: str,
    video_path: Path,
    sandbox: Sandbox,
    client: CompletionClient,
    work_log_dir: Path,
    config: HarnessConfig | None = None,
    precomputed_ref_dir: Path | None = None,
    motion_reference: dict[str, Any] | None = None,
    motion_budget_mm: float | None = None,
) -> dict[str, Any]:
    """Run a monocular episode, optionally repairing a frozen manipulation.

    During repair supply a trusted run_interaction_pass and an explicit displacement
    budget. All revisions must preserve its actor groups, grasp roles and timing.
    """
    cfg = config or HarnessConfig()
    frozen_args = {}
    if (motion_reference is None) != (motion_budget_mm is None):
        raise ValueError("Supply the frozen interaction and motion budget together")
    if motion_reference is not None:
        if not cfg.verification.enabled:
            raise ValueError("Frozen motion requires verification")
        compare_payload_motion(motion_reference, motion_reference, limit_mm=motion_budget_mm)
        if len(motion_reference.get("windows", [])) != len(motion_reference["grasp_roles"]):
            raise ValueError("Supply observation windows for all frozen grasp roles")
        frozen_args = dict(
            motion_reference=motion_reference,
            motion_budget_mm=motion_budget_mm,
            interaction_substeps=motion_reference["substeps"],
        )
    t_start = time.time()
    work_log_dir.mkdir(parents=True, exist_ok=True)
    frames_cache_dir = work_log_dir / "extracted_frames"
    checks_log_dir = work_log_dir / "checks"
    checks_log_dir.mkdir(parents=True, exist_ok=True)

    duration_s, n_vid_frames, vid_fps = probe_video_duration(video_path)
    ws_root = sandbox.local_root
    ws_ref4d = ws_root / "ref_4d"
    ws_output_blend = ws_root / "output" / "result.blend"
    max_side = cfg.model.max_image_side

    has_obs = cfg.perception.enabled
    has_track = has_obs and cfg.perception.enable_on_demand_track
    has_check = cfg.verification.enabled
    init_parts: list[dict[str, Any]] = []
    frames_seen = 0

    if has_obs:
        if precomputed_ref_dir and (precomputed_ref_dir / "scene_ref.json").is_file():
            if ws_ref4d.exists():
                shutil.rmtree(ws_ref4d)
            shutil.copytree(precomputed_ref_dir, ws_ref4d)
            ref_meta = json.loads((ws_ref4d / "scene_ref.json").read_text(encoding="utf-8"))
        else:
            ref_meta = init_scene_reference(
                video_path,
                ws_ref4d,
                scene_name=scene_name,
                prefer_gpu=cfg.perception.prefer_gpu,
                max_side=cfg.perception.max_side,
                foreground_mode=cfg.perception.foreground_mode,
                event_sampling=cfg.perception.event_sampling,
            )
        brief_md = (ws_ref4d / "BRIEF.md").read_text(encoding="utf-8")
        ev_schedule = ref_meta.get("event_schedule", [])
        ev_sheet = ws_ref4d / "event_sheet.jpg"
        attachments = ["`ref_overview.jpg` (keyframe masks and approximate 3D orthographic tracks)"]
        if ev_sheet.is_file() and ev_schedule:
            n_base = sum(1 for item in ev_schedule if item.get("role") == "BASE")
            n_extra = sum(1 for item in ev_schedule if item.get("role") == "EXTRA")
            attachments.append(
                f"`event_sheet.jpg` ({len(ev_schedule)} sampled frames: {n_base} base + {n_extra} extra)"
            )
            frames_seen = len(ev_schedule)
        init_text = (
            f"Scene `{scene_name}`: duration `{duration_s:.2f}s` (`{n_vid_frames}` frames @ `{vid_fps:.1f}` fps, "
            f"Blender timeline `1..{n_vid_frames}`).\n"
            f"Source video inside sandbox: `/workspace/video/video.mp4`.\n\n"
            f"{brief_md}\n"
            f"Attached: " + "; ".join(attachments) + ".\n"
            "Request any additional high-resolution source timestamps with a ```frames block before writing `/workspace/scratch/build.py`."
        )
        init_parts.append(text_part(init_text))
        overview_jpg = ws_ref4d / "ref_overview.jpg"
        if overview_jpg.is_file():
            init_parts.append(encode_image_file_part(overview_jpg, max_side=max_side))
        if ev_sheet.is_file():
            init_parts.append(encode_image_file_part(ev_sheet, max_side=max_side))
    else:
        init_parts.append(
            text_part(
                f"Scene `{scene_name}`: duration `{duration_s:.2f}s` (`{n_vid_frames}` frames @ `{vid_fps:.1f}` fps, "
                f"Blender timeline `1..{n_vid_frames}`).\n"
                "Source video inside sandbox: `/workspace/video/video.mp4`.\n"
                "Inspect source video frames using a ```frames block before writing `/workspace/scratch/build.py`."
            )
        )

    if motion_reference is not None:
        init_parts.append(
            text_part(
                f"[motion] Preserve the original motion within {motion_budget_mm:g} mm. "
                "The original observation windows will be replayed. Keep the following groups and grasp roles "
                "in their original order. "
                + json.dumps({k: motion_reference[k] for k in ("actor_groups", "grasp_roles")})
            )
        )
    system_prompt = render_system_prompt(cfg)
    messages: list[dict[str, Any]] = [{"role": "user", "parts": init_parts}]

    cost_usd = 0.0
    in_tokens = 0
    out_tokens = 0
    turns = 0
    commands_run = 0
    tracks_queried = 0
    checks_run = 0
    reviewed_blend_sha: str | None = None
    last_lock_passed = True
    last_grip_passed = True
    last_motion_passed = motion_reference is None
    reviewed_roles: set[tuple[str, ...]] = set()
    missing_roles: list[tuple[str, ...]] = []
    last_check_summary: dict[str, Any] | None = None
    done = False
    error_msg: str | None = None

    while turns < cfg.loop.max_turns and (cfg.loop.cost_limit_usd <= 0 or cost_usd < cfg.loop.cost_limit_usd):
        turns += 1
        try:
            reply, usage = client.complete(system_prompt, messages)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            break

        cost_usd += float(usage.get("cost", 0.0) or 0.0)
        in_tokens += int(usage.get("input_tokens", 0) or 0)
        out_tokens += int(usage.get("output_tokens", 0) or 0)
        messages.append({"role": "assistant", "parts": [text_part(reply)]})

        bash_blocks = BASH_BLOCK_RE.findall(reply)
        frame_blocks = FRAMES_BLOCK_RE.findall(reply)
        track_blocks = TRACK4D_BLOCK_RE.findall(reply) if has_track else []
        explicit_check = bool(CHECK4D_BLOCK_RE.search(reply)) if has_check else False
        wants_done = bool(re.search(r"(?:^|\s)DONE(?:\s|$|[.!])", reply.strip())) and not (
            bash_blocks or frame_blocks or track_blocks or explicit_check
        )

        feedback_parts: list[dict[str, Any]] = []
        blend_sha_before = _file_sha256(ws_output_blend)

        for fb in frame_blocks:
            ts_list = parse_frames_request(fb, duration_s, max_frames=cfg.perception.max_frames_per_request)
            extracted = extract_video_frames_jpeg(video_path, ts_list, frames_cache_dir)
            if not extracted:
                feedback_parts.append(text_part("[frames] Could not extract requested timestamps."))
                continue
            frames_seen += len(extracted)
            listing = ", ".join(f"f={fi} ({ts:.2f}s)" for ts, fi, _ in extracted)
            feedback_parts.append(text_part(f"[frames] Extracted {len(extracted)} source frames: {listing}"))
            for ts, fi, jpg_p in extracted:
                feedback_parts.append(text_part(f"[source frame f={fi}, t={ts:.2f}s]"))
                feedback_parts.append(encode_image_file_part(jpg_p, max_side=max_side))

        for tb in track_blocks:
            try:
                req = parse_track4d_request(tb)
                tr_res = track_region_on_demand(
                    video_path,
                    ws_ref4d,
                    name=req["name"],
                    frame_idx=req["frame_idx"],
                    box_xyxy=req["box_xyxy"],
                    point_uv=req["point_uv"],
                    foreground_mode=cfg.perception.foreground_mode,
                    prefer_gpu=cfg.perception.prefer_gpu,
                )
                tracks_queried += 1
                verify_img = Path(tr_res.pop("verify_image", ""))
                feedback_parts.append(
                    text_part(f"[track4d] Saved `{tr_res['npz_path']}`:\n```json\n{json.dumps(tr_res, indent=2)}\n```")
                )
                if verify_img.is_file():
                    feedback_parts.append(encode_image_file_part(verify_img, max_side=max_side))
            except Exception as exc:
                feedback_parts.append(text_part(f"[track4d error] {type(exc).__name__}: {exc}"))

        for cmd_str in bash_blocks:
            commands_run += 1
            exec_res = sandbox.exec(cmd_str, timeout=cfg.sandbox.exec_timeout_s)
            combined = exec_res.stdout + (f"\n[stderr]\n{exec_res.stderr}" if exec_res.stderr else "")
            feedback_parts.append(
                text_part(
                    f"[bash exit={exec_res.returncode}]\n{_truncate_output(combined, cfg.sandbox.max_stdout_chars)}"
                )
            )

        blend_sha_now = _file_sha256(ws_output_blend)
        if has_check:
            should_run = explicit_check or (blend_sha_now is not None and blend_sha_now != blend_sha_before)
            if wants_done and blend_sha_now is not None and blend_sha_now != reviewed_blend_sha:
                should_run = True
            if should_run:
                if blend_sha_now is None:
                    feedback_parts.append(text_part("[check4d] `/workspace/output/result.blend` does not exist yet."))
                else:
                    checks_run += 1
                    reviewed_blend_sha = None
                    last_motion_passed = motion_reference is None
                    try:
                        chk = run_check4d(
                            ws_output_blend,
                            checks_log_dir / f"turn_{turns:02d}",
                            video_path=video_path,
                            ref_dir=ws_ref4d if has_obs else None,
                            blender_bin=cfg.sandbox.blender_bin,
                            config=cfg.verification,
                            foreground_mode=cfg.perception.foreground_mode,
                            **frozen_args,
                        )
                        lock_info = chk.get("entity_lock")
                        last_lock_passed = True if lock_info is None else bool(lock_info.get("passed"))
                        interaction = chk.get("interaction") or {}
                        if motion_reference is not None:
                            motion = interaction.get("frozen_motion") or {}
                            trials = motion.get("replays") or {}
                            last_motion_passed = (
                                chk.get("blend_sha256") == blend_sha_now == motion.get("candidate_sha256")
                                and motion.get("parent_sha256") == motion_reference["blend_sha256"]
                                and motion.get("limit_mm") == motion_budget_mm
                                and motion.get("passed") is True
                                and motion.get("animation_passed") is True
                                and "direct" in trials
                                and all(t.get("complete") is True and t.get("passed") is True for t in trials.values())
                            )
                        roles = {
                            (body, *sorted((a, b))) for body, a, b in interaction.get("grasp_roles", [])
                        }
                        missing_roles = sorted(reviewed_roles - roles)
                        reviewed_roles.update(roles)
                        probes = interaction.get("probes", [])
                        last_grip_passed = (
                            not interaction.get("unobserved")
                            and not interaction.get("pickup", {}).get("blocked")
                            and all(p["held"] and p.get("moving", {}).get("held", False) for p in probes)
                            and interaction.get("expected", 0) == interaction.get("paired", 0)
                        )
                        last_check_summary = {
                            "status": chk.get("status"),
                            "blend_sha256": blend_sha_now,
                            "violation_frame_rate": chk.get("violation_frame_rate"),
                            "solid_containment_frame_rate": chk.get("solid_containment_frame_rate"),
                            "entity_lock": lock_info,
                            "interaction": chk.get("interaction"),
                            "group_coverage": chk.get("group_coverage"),
                            "missing_grasps": missing_roles,
                            "frozen_motion_passed": last_motion_passed if motion_reference is not None else None,
                            "visual_audit": chk.get("visual_audit"),
                            "num_exceptions": len(chk.get("exceptions", [])),
                            "moving_groups": chk.get("moving_groups", []),
                        }
                        feedback_parts.append(text_part(chk["report_md"]))
                        if missing_roles:
                            feedback_parts.append(
                                text_part(
                                    f"[gate] Previously declared payload and face roles absent: {missing_roles}. "
                                    "Restore those mesh names and grasp declarations before the next check."
                                )
                            )
                        for key in ("review_sheet_path", "contact_sheet_path"):
                            sheet_p = Path(chk.get(key, ""))
                            if sheet_p.is_file():
                                feedback_parts.append(encode_image_file_part(sheet_p, max_side=max_side))
                        reviewed_blend_sha = blend_sha_now
                        if wants_done:
                            feedback_parts.append(
                                text_part(
                                    "[gate] Review the latest `check4d` report and visual sheet above before replying `DONE`."
                                )
                            )
                            wants_done = False
                    except Exception as exc:
                        feedback_parts.append(text_part(f"[check4d error] {type(exc).__name__}: {exc}"))
                        wants_done = False

        if wants_done:
            if frames_seen == 0:
                feedback_parts.append(
                    text_part("[gate] Inspect the source video with a ```frames block before finishing.")
                )
            elif blend_sha_now is None:
                feedback_parts.append(text_part("[gate] `/workspace/output/result.blend` has not been created yet."))
            elif has_check and (cfg.loop.require_verified_sha_for_done or frozen_args) and reviewed_blend_sha != blend_sha_now:
                feedback_parts.append(text_part("[gate] Run ```check4d and review its report before replying `DONE`."))
            elif has_check and missing_roles:
                feedback_parts.append(
                    text_part(f"[gate] Restore the missing grasp roles {missing_roles} and repeat check4d.")
                )
            elif not last_motion_passed:
                feedback_parts.append(
                    text_part(
                        "[gate] The frozen motion check did not pass. Review every missing or drifting interval, "
                        "preserve the original payload path and repeat check4d."
                    )
                )
            elif has_check and not last_grip_passed:
                feedback_parts.append(
                    text_part(
                        "[gate] A declared grasp remains unresolved. Inspect pad gaps, intersections and the free payload probes. "
                        "Correct the contact geometry or timing without removing roles, then run check4d again."
                    )
                )
            elif has_check and cfg.verification.enable_entity_lock and not last_lock_passed:
                feedback_parts.append(
                    text_part(
                        "[gate] Source-view entity lock failed (one or more tracked moving entities are missing or merged). "
                        "Separate distinct moving objects into their own Collections, re-run `build.py`, and re-verify."
                    )
                )
            else:
                done = True
                break

        if not feedback_parts:
            feedback_parts.append(text_part("Emit a fenced action block to continue, or reply `DONE` once finished."))

        messages.append({"role": "user", "parts": feedback_parts})

    slim_log = [
        {
            "role": msg["role"],
            "parts": [
                p["text"] if p["kind"] == "text" else f"<image:{p.get('media_type', 'image/jpeg')}>"
                for p in msg["parts"]
            ],
        }
        for msg in messages
    ]
    (work_log_dir / "conversation_slim.json").write_text(
        json.dumps(slim_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    meta_out = {
        "scene_name": scene_name,
        "done": done,
        "has_blend": ws_output_blend.is_file(),
        "blend_sha256": _file_sha256(ws_output_blend),
        "turns": turns,
        "commands_run": commands_run,
        "frames_seen": frames_seen,
        "tracks_queried": tracks_queried,
        "checks_run": checks_run,
        "cost_usd": round(cost_usd, 5),
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "elapsed_sec": round(time.time() - t_start, 2),
        "last_check_summary": last_check_summary,
        "error": error_msg,
    }
    (work_log_dir / "episode_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out
