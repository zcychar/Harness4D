# AGENTS.md

Concise guide for coding agents working in this repository.

## Layout

- `harness/` (`harness4d`): Minimal, general-purpose monocular 4D Real2Sim Python package (`observe`, `track`, `check`, `run`).
- `meta-harness/`: Plain prompts/skills (`ONBOARDING.md`, `PROTOCOL.md`, `ANTI_PATTERNS.md`, `skills/evolve-harness/SKILL.md`), two lightweight verification scripts (`tools/validate_candidate.py`, `tools/gate.py`), and the `MVOIK-4D` `Mini-BVB → Harness4D` reference example (`examples/mvoik4d_from_minibvb/`).

## Rules

1. **Keep `harness/` domain-general.** Never add object-category heuristics, scene IDs, fixed dataset orbits, pure-white background hardcoding, or one-off ablation flags to `harness/`.
2. **Keep `meta-harness/tools/` dependency-light.** Pure Python + `PyYAML` only — zero imports from `harness4d`, `bpy`, `torch`, `cv2`, `numpy`, or `scipy`.
3. **Never hardcode local paths, internal hostnames, credentials, or model names.** Read runtime settings from YAML and `.env`.
4. **Follow `meta-harness/skills/evolve-harness/SKILL.md`** when proposing changes to `harness/`: inspect `evolution_summary.jsonl` and `traces/`, keep edits to ≤ 2 falsifiable changes, run `validate_candidate.py` before eval, and gate results with `gate.py`.

## Verification Commands

```bash
pip install -e "./harness[dev]"
ruff check harness/src harness/tests harness/scripts harness/examples meta-harness/tools meta-harness/tests
python meta-harness/tools/validate_candidate.py --target harness/src --target harness/prompts --target harness/configs --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml
pytest -v meta-harness/tests
pytest -v -m "not blender" harness/tests
```
