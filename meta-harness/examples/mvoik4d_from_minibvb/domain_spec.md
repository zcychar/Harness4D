# Domain Spec — Evolving `Mini-BVB` on `MVOIK-4D`

## 1. Task & Success Criterion
- **Input**: One monocular RGB video of multi-object 3D interaction (e.g., rigid contact, articulation, occlusion permanence, deformation).
- **Output**: An editable, animated Blender scene (`/workspace/output/result.blend`) matching the clip's timeline, produced via native `bpy` with zero human clicks and zero multi-view ground truth at inference.
- **Success**: Retain ~100% executable `.blend` reliability while lowering full-timeline inter-entity penetration and closed-solid engulfment without regressing held-out 4-view masked appearance, spatiotemporal similarity, or semantic VQA retention.

## 2. Starting Seed
- **`00_minibvb_seed`** (`seed_config.yaml`): fixed multimodal coding agent given only `frames` inspection and headless `bash` Blender execution (`perception.enabled: false`, `verification.enabled: false`).
- **Promoted general result**: `harness/configs/default.yaml` (`observe` + `track` + `foreground` + `check` + `entity_lock` + `loop`).

## 3. Mutable vs. Frozen Boundary
- **Mutable (proposer may edit / add within general contract)**:
  - `harness/prompts/system.md.j2`
  - `harness/configs/default.yaml` (sampling `strategy`, `base_frames`, `extra_frames`, `min_frame_gap`, thresholds)
  - `harness/src/harness4d/{observe,track,foreground,blender_audit,check,entity_lock,loop}.py`
- **Frozen (read-only during iteration)**:
  - Base vision-language model checkpoint, decoding temperature, turn cap, and per-clip cost budget
  - Dataset splits (`Drive-20`, `Core-20`, and any sealed test split) — stored outside the agent workspace
  - Held-out 4-view renderer, physics evaluator, Dual-VQA questions/answers, and independent blind judge
  - `meta-harness/tools/gate.py`, `meta-harness/tools/validate_candidate.py`, and `forbidden_references.yaml`
  - *(If a verifier/metric shortcut is discovered — e.g., naive all-mesh BVH saturation — bump the evaluation version and re-score the parent before comparing.)*

## 4. Data Firewall & Cohorts
- Agent inputs, `obs4d`, `entity_lock`, and source-side checks may inspect **only the monocular input video** and candidate `.blend`.
- Held-out evaluation viewpoints and VQA ground truth stay outside the sandbox filesystem.
- Disjoint cohorts tracked separately in `evolution_summary.jsonl` (never merged into one unannotated column):
  - `drive-20`: 20-clip closed-loop comparison cohort.
  - `core-20`: 20-clip stratified reference cohort (also used for 12-clip stratified ablations and synthetic cluttered-background tests).
  - `dev-nonrigid`: separate interaction-specific development cohorts (12 slicing, 6 pressing, 2 grasping) — used to test and ultimately **prune** over-specific post-hoc editors.

## 5. Budgets, Smoke Check & Failure Evidence
- **Pre-eval smoke check**: `tools/validate_candidate.py` exits `0`, `pytest -v -m "not blender" harness/tests` passes, and (where Blender is installed) `pytest -v -m blender harness/tests` passes.
- **Per-episode defaults**: `max_turns: 12`, initial sampling budget `16` frames (`base_frames: 12`, `extra_frames: 4`, configurable), `exec_timeout_s: 240`.
- **Saved artifacts per run**: candidate config/SHA-256, `conversation_slim.json`, `episode_meta.json`, per-turn `check4d` `report.json` + `review_4d_sheet.jpg`, one line in `evolution_summary.jsonl`, and a ≤ 30-line `reports/<id>.md`.
- **Unknowns / external prerequisites**: raw `MVOIK-4D` video root, local API key/budget limit, and Blender 4.2+ path must be supplied via `.env` before running new evaluations.
