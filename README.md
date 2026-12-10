# Harness4D

**A minimal, general-purpose 4D Real2Sim harness — alongside the Meta-Harness prompts, verification tools, and `MVOIK-4D` iteration example showing how we evolved it from `Mini-BVB`.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](./harness/pyproject.toml)
[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-e87d0d.svg)](https://www.blender.org/)
[![CI](https://github.com/zcychar/Harness4D/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)

[中文概览](./README_zh.md) · [`harness4d` Docs](./harness/README.md) · [`meta-harness` Guide](./meta-harness/README.md) · [Proposer Skill](./meta-harness/skills/evolve-harness/SKILL.md) · [`Mini-BVB → Harness4D` Example](./meta-harness/examples/mvoik4d_from_minibvb/README.md)

![Harness4D qualitative comparison](./assets/teaser.jpg)

---

## What Is Inside

| Directory | Description | Setup |
| :--- | :--- | :--- |
| **[`harness/`](./harness)** (`harness4d`) | Minimal, domain-general monocular 4D Real2Sim harness (`observe`, `track`, `check`, `run`). | `pip install -e ./harness` *(optional `[openai]`, `[vision]`)* |
| **[`meta-harness/`](./meta-harness)** | Outer-loop prompts & rules ([`ONBOARDING.md`](./meta-harness/ONBOARDING.md), [`SKILL.md`](./meta-harness/skills/evolve-harness/SKILL.md), [`PROTOCOL.md`](./meta-harness/PROTOCOL.md), [`ANTI_PATTERNS.md`](./meta-harness/ANTI_PATTERNS.md)), two verification scripts ([`validate_candidate.py`](./meta-harness/tools/validate_candidate.py), [`gate.py`](./meta-harness/tools/gate.py)), and a reference `MVOIK-4D` example ([`examples/mvoik4d_from_minibvb/`](./meta-harness/examples/mvoik4d_from_minibvb/README.md)) documenting how `Mini-BVB` evolved into `Harness4D`. | Markdown skills + Python scripts (`PyYAML`) |

![Harness4D and Meta-Harness architecture](./assets/architecture.svg)

---

## Core Design

`harness/` provides domain-general 4D observation, verification, and closed-loop editing primitives:

- **`observe` / `track`**: feed-forward geometry & tracking with depth-edge erosion, explicit `NaN` occlusion intervals (never silently interpolated), background-agnostic adaptive foreground routing (`auto | uniform_bg | salient | motion`), and **configurable event-window sampling** (`strategy`, `base_frames`, `extra_frames`, `min_frame_gap`).
- **`check`**: headless Blender full-timeline verification — `Collection`-grouped BVH inter-entity penetration, 6-ray Jordan–Brouwer closed-solid containment, opaque RGB world check (`film_transparent = False`), background-relative CIE Lab silhouette contrast, optional source-view 1-to-1 entity reprojection lock, Blender 5.x-safe BMesh extraction, and **SHA-256-gated `DONE`**.
- **`run` (or bring your own agent)**: thin multi-turn loop over any OpenAI-compatible vision model — or invoke `observe` / `track` / `check` straight from Claude Code, Codex, or Antigravity via [`harness/skills/harness4d/SKILL.md`](./harness/skills/harness4d/SKILL.md).

---

## Quickstart

### 1. Run `harness4d check` offline (no GPU, requires Blender 4.2+)

```bash
pip install -e ./harness

blender --background -noaudio --factory-startup \
  --python harness/examples/minimal_check/generate_samples.py -- --out /tmp/h4d_demo

harness4d check /tmp/h4d_demo/penetrating.blend --out /tmp/h4d_demo/out --no-render
harness4d check /tmp/h4d_demo/contained.blend   --out /tmp/h4d_demo/out_solid --no-render
```

### 2. Run observation + multi-turn reconstruction on a video

```bash
pip install -e "./harness[openai]"          # add `[vision]` for VGGT-1B / SAM 2.1 / CoTracker3
cp .env.example .env                        # set OPENAI_API_KEY, HARNESS4D_MODEL, BLENDER_BIN

# Event-window sampling is configurable (defaults: 12 base + 4 extra)
harness4d observe video.mp4 --out ws/ref_4d --base-frames 12 --extra-frames 4 --foreground-mode auto
harness4d run video.mp4 --workspace ws --log-dir logs --ref-dir ws/ref_4d
```

### 3. Run the Meta-Harness static validator & paired gate

```bash
python meta-harness/tools/validate_candidate.py \
  --target harness/src \
  --target harness/prompts \
  --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml \
  --require-symbol loop.py:run_episode \
  --require-symbol check.py:run_check4d

python meta-harness/tools/gate.py \
  --parent parent_metrics.json \
  --candidate candidate_metrics.json \
  --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml
```

To inspect how `Mini-BVB` (`seed_config.yaml`) evolved step-by-step across `MVOIK-4D` (including a global-exposure `rollback`, a transparent-film modality fix, anonymized diagnostic `traces/*.json`, and why category-specific editors were `prune`d), see [`meta-harness/examples/mvoik4d_from_minibvb/`](./meta-harness/examples/mvoik4d_from_minibvb/LINEAGE.md).

---

## Repository Structure

```text
Harness4D/
├── harness/                                   # General-purpose 4D Real2Sim harness (`harness4d`)
│   ├── configs/default.yaml                   # All toggles & configurable event_sampling (base + extra)
│   ├── prompts/system.md.j2                   # Clean Jinja2 system prompt
│   ├── skills/harness4d/SKILL.md              # Skill for calling harness4d from external coding agents
│   ├── examples/minimal_check/                # Zero-GPU offline check4d sample scenes
│   └── src/harness4d/                         # observe, track, foreground, check, blender_audit, entity_lock, loop, model, sandbox, cli
├── meta-harness/                              # Outer-loop prompts, verification scripts & MVOIK-4D example
│   ├── ONBOARDING.md                          # Prompt to draft domain_spec.md for a new task
│   ├── PROTOCOL.md                            # 5 evolution rules
│   ├── ANTI_PATTERNS.md                       # 6 verifier/metric shortcuts observed in practice
│   ├── skills/evolve-harness/SKILL.md         # Single-iteration proposer prompt
│   ├── tools/                                 # validate_candidate.py & gate.py
│   └── examples/mvoik4d_from_minibvb/         # domain_spec, seed_config, evolution_summary.jsonl, <=30-line reports/, traces/
└── assets/                                    # Lightweight teaser & architecture figure
```

---

## Relation to Prior Work & Acknowledgments

- **Minimal agent harness design**: inspired by [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent).
- **Meta-Harness evolution workflow**: `meta-harness/` adapts the skill + filesystem-history + source-leakage-validation conventions of *Meta-Harness: End-to-End Optimization of Model Harnesses* ([arXiv:2603.28052](https://arxiv.org/abs/2603.28052), [`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness)) — paired with our own paired non-regression gate and human + agent co-evolution archive rather than an unattended search controller. Related works include **RRSI** ([arXiv:2609.24972](https://arxiv.org/abs/2609.24972), filtering benchmark-specific harness edits) and **VideoHarness-RSI** ([`Tencent/VideoHarness-RSI`](https://github.com/Tencent/VideoHarness-RSI), harness optimization for frozen-VLM long-video tasks).
- **4D perception & programmatic Real2Sim**: optionally uses `VGGT-1B`, `SAM 2.1`, and `CoTracker3`, and builds on programmatic Blender reconstruction benchmarks/ideas from `BVB`, `HAT-4D` (`MVOIK-4D`), and `AHa-3D`.

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for upstream weight licenses and the Blender GPLv3 subprocess boundary.

## License

Licensed under the [Apache License 2.0](./LICENSE).
