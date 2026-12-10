# `harness4d` — Minimal 4D Real2Sim Harness

A lean, model-agnostic, background-agnostic harness that pairs monocular 4D sensing with headless Blender full-timeline physical and visual verification.

## Install

```bash
# Core host package (CPU-only, works with `check`, `loop`, and CPU fallback perception)
pip install -e ./harness

# Optional extras
pip install -e "./harness[openai]"   # OpenAI-compatible multimodal client
pip install -e "./harness[vision]"   # GPU vision backends (VGGT-1B, SAM 2.1, CoTracker3)
pip install -e "./harness[dev]"      # pytest & ruff
```

## Four Commands

| Command | Role |
|---|---|
| `harness4d observe <video> --out <ref_dir>` | Extract camera poses, approximate 3D pointmaps, adaptive foreground masks, explicit `NaN` occlusion ledger, `ref_overview.jpg`, and configurable `event_sheet.jpg`. |
| `harness4d track <video> --ref-dir <ref_dir> --name <id> --frame <idx> --box ...` | On-demand 2D-to-4D tracking for a region or sub-part using cached pointmaps. |
| `harness4d check <scene.blend> --out <out_dir> [--video <video>] [--ref-dir <ref_dir>]` | Headless Blender full-timeline audit: Collection-grouped BVH penetration, 6-ray Jordan–Brouwer solid containment, opaque RGB world check, background-relative CIE Lab silhouette contrast, optional source-view entity lock, `review_4d_sheet.jpg`, and SHA-256 receipt. |
| `harness4d run <video> --workspace <ws> --log-dir <logs>` | Minimal multi-turn coding-agent loop over ```` ```frames ````, ```` ```track4d ````, ```` ```bash ````, and ```` ```check4d ```` blocks, binding `DONE` to the verified `.blend` SHA-256. |

## Customizing Event-Window Sampling

Initial contact-sheet sampling is parameterized in [configs/default.yaml](./configs/default.yaml) and via CLI flags on `observe` and `run`:

```yaml
perception:
  foreground_mode: "auto"      # auto | uniform_bg | salient | motion
  event_sampling:
    strategy: "event_window"   # event_window | uniform
    base_frames: 12            # N equal-duration window anchor frames
    extra_frames: 4            # K extra transition frames (occlusion, proximity, splits, peaks)
    min_frame_gap: null        # null = auto (2 when T >= 40 else 1), or integer >= 1
    sheet_cols: 4
```

Example CLI override:

```bash
harness4d observe video.mp4 --out ws/ref_4d --sampling-strategy event_window --base-frames 8 --extra-frames 6 --min-frame-gap 2
```

## Using with External Coding Agents

You do not need to use the built-in `loop.py`. Any tool-using agent (Claude Code, Codex, Antigravity, etc.) can invoke `harness4d observe`, `harness4d track`, and `harness4d check` directly using [skills/harness4d/SKILL.md](./skills/harness4d/SKILL.md).
