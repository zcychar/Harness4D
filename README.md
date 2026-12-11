# Harness4D

**Closed-loop 4D perception and physical verification harness for agentic monocular Real2Sim — accompanied by Meta-Harness prompts, verification tools, and our `Mini-BVB → Harness4D` iteration example on `MVOIK-4D`.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.08678-b31b1b.svg)](https://arxiv.org/abs/2612.08678)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](./harness/pyproject.toml)
[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-e87d0d.svg)](https://www.blender.org/)
[![CI](https://github.com/zcychar/Harness4D/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)

[Paper](https://arxiv.org/abs/2612.08678) · [中文概览](./README_zh.md) · [`harness4d` Docs](./harness/README.md) · [`meta-harness` Guide](./meta-harness/README.md) · [`MVOIK-4D` Example](./meta-harness/examples/mvoik4d_from_minibvb/LINEAGE.md)

![Harness4D qualitative comparison](./assets/teaser.jpg)

---

## Overview

Companion code for [*Harness4D: Closed-Loop 4D Perception, Physical Verification, and Interaction-Specific Refinement for Agentic Monocular Real2Sim*](https://arxiv.org/abs/2612.08678), organized into two parts:

- **[`harness/`](./harness) (`harness4d`)** — Minimal, model-agnostic harness (`pip install -e ./harness`) exposing 4 commands (or via [`SKILL.md`](./harness/skills/harness4d/SKILL.md) for Claude Code, Codex, and Antigravity):
  - `observe` / `track`: 4D geometry & tracking with depth-edge erosion, explicit `NaN` occlusion ledgers, adaptive foreground routing (`auto | uniform_bg | salient | motion`), and configurable event-window sampling (`strategy`, `base_frames`, `extra_frames`, `min_frame_gap`).
  - `check`: headless Blender timeline audit — `Collection`-grouped BVH penetration, 6-ray closed-solid containment, opaque RGB world check, background-relative CIE Lab boundary contrast, optional 1-to-1 source-view entity lock, and SHA-256-gated receipts.
  - `run`: thin multi-turn loop for any OpenAI-compatible vision-language model.
- **[`meta-harness/`](./meta-harness)** — Prompts & rules ([`SKILL.md`](./meta-harness/skills/evolve-harness/SKILL.md), [`ONBOARDING.md`](./meta-harness/ONBOARDING.md), [`PROTOCOL.md`](./meta-harness/PROTOCOL.md), [`ANTI_PATTERNS.md`](./meta-harness/ANTI_PATTERNS.md)), standalone validators ([`validate_candidate.py`](./meta-harness/tools/validate_candidate.py) for leakage/contracts and [`gate.py`](./meta-harness/tools/gate.py) for paired non-regression gating with bootstrap CI), and the [`MVOIK-4D` reference example](./meta-harness/examples/mvoik4d_from_minibvb/README.md) (`seed_config.yaml`, `evolution_summary.jsonl`, short reports, and diagnostic JSON traces).

![Harness4D and Meta-Harness architecture](./assets/architecture.svg)

---

## Quickstart

### Offline `check4d` smoke test (no GPU, Blender 4.2+)

```bash
pip install -e ./harness

blender --background -noaudio --factory-startup \
  --python harness/examples/minimal_check/generate_samples.py -- --out /tmp/h4d_demo

harness4d check /tmp/h4d_demo/penetrating.blend --out /tmp/h4d_demo/out --no-render
harness4d check /tmp/h4d_demo/contained.blend   --out /tmp/h4d_demo/out_solid --no-render
```

### Run on a monocular video

```bash
pip install -e "./harness[openai]"          # add `[vision]` for VGGT-1B / SAM 2.1 / CoTracker3
cp .env.example .env                        # set OPENAI_API_KEY, HARNESS4D_MODEL, BLENDER_BIN

harness4d observe video.mp4 --out ws/ref_4d --base-frames 12 --extra-frames 4 --foreground-mode auto
harness4d run video.mp4 --workspace ws --log-dir logs --ref-dir ws/ref_4d
```

### Static validator & paired gate

```bash
python meta-harness/tools/validate_candidate.py \
  --target harness/src --target harness/prompts \
  --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml \
  --require-symbol loop.py:run_episode --require-symbol check.py:run_check4d

python meta-harness/tools/gate.py \
  --parent parent_metrics.json --candidate candidate_metrics.json \
  --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml
```

---

## Structure

```text
Harness4D/
├── harness/                           # General-purpose 4D harness (`harness4d`)
│   ├── configs/default.yaml           # Toggles & configurable event_sampling
│   ├── prompts/system.md.j2           # System prompt template
│   ├── skills/harness4d/SKILL.md      # External coding-agent skill
│   ├── examples/minimal_check/        # Offline synthetic check4d samples
│   └── src/harness4d/                 # Core modules & CLI
├── meta-harness/                      # Outer-loop prompts, validators & example
│   ├── ONBOARDING.md · PROTOCOL.md · ANTI_PATTERNS.md
│   ├── skills/evolve-harness/SKILL.md # Single-iteration proposer prompt
│   ├── tools/                         # validate_candidate.py & gate.py
│   └── examples/mvoik4d_from_minibvb/ # domain_spec, seed_config, jsonl ledger, reports, traces
└── assets/                            # Teaser & architecture diagram
```

---

## Citation

```bibtex
@misc{lou2026harness4d,
  title         = {Harness4D: Closed-Loop 4D Perception, Physical Verification, and Interaction-Specific Refinement for Agentic Monocular Real2Sim},
  author        = {Hao Lou and Chengyu Zhang},
  year          = {2026},
  eprint        = {2612.08678},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.08678}
}
```

## License

Apache License 2.0 — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
