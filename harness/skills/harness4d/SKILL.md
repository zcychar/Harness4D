---
name: harness4d
description: Extract uncertainty-aware 4D observations from a monocular RGB video and run full-timeline headless Blender collision, solid-containment, modality, and entity-lock audits.
---

# Harness4D Tool Skill

Use this skill when reconstructing a monocular video into an editable animated Blender `.blend` scene with any coding agent.

## Workflow

1. **Extract 4D observation workspace (optional without GPU; falls back to CPU cues):**
   ```bash
   harness4d observe path/to/video.mp4 --out workspace/ref_4d --base-frames 12 --extra-frames 4
   ```
   Tune `--sampling-strategy uniform|event_window`, `--base-frames N`, `--extra-frames K`, and `--foreground-mode auto|uniform_bg|salient|motion` as needed. Read `workspace/ref_4d/BRIEF.md`, inspect `ref_overview.jpg` and `event_sheet.jpg`, and remember occluded frames are stored as `NaN` in `scene_ref.npz`.

2. **Track a specific sub-part on demand when motion is ambiguous:**
   ```bash
   harness4d track path/to/video.mp4 --ref-dir workspace/ref_4d --name moving_part --frame 8 --box 0.25 0.20 0.70 0.65
   ```
   Inspect `workspace/ref_4d/tracks/moving_part_verify.jpg` before relying on the track.

3. **Author native editable `bpy` code:**
   - Place each distinct physical entity in its own top-level child `Collection` under `bpy.context.scene.collection`.
   - Model enclosing/concave containers as hollow walled shells (never closed solids swallowing inner objects).
   - Keep `scene.render.film_transparent = False` and preserve clear foreground-to-background contrast matching the source video.
   - Load camera matrices and observed non-`NaN` keyframes via `workspace/ref_4d/ref4d_io.py`.

4. **Verify every saved `.blend` before declaring completion:**
   ```bash
   harness4d check workspace/output/result.blend --out workspace/checks/latest --video path/to/video.mp4 --ref-dir workspace/ref_4d
   ```
   Review `report.md` and `review_4d_sheet.jpg`. Fix `SOLID_CONTAINMENT`, unintended `SURFACE_PENETRATION`, `TRANSPARENT_WORLD_BACKGROUND`, low boundary contrast, or failed `entity_lock` matches, re-run Blender, and confirm the SHA-256 matches the final saved `.blend`.
