# `meta-harness/` — Prompts, Verification Tools & `Mini-BVB` Iteration Example

Inspired by [`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness) (*arXiv:2603.28052*), this directory contains outer-loop prompts, verification scripts, and a reference iteration history:

1. **Prompts & rules** for the outer-loop engineer or coding agent:
   - [skills/evolve-harness/SKILL.md](./skills/evolve-harness/SKILL.md) — Single-iteration proposer prompt (`CAN`/`CANNOT` boundaries, anti-overfitting check, trace-first diagnosis, and ≤ 30-line reporting).
   - [ONBOARDING.md](./ONBOARDING.md) — Pre-search onboarding prompt to produce a `domain_spec.md` for a new task.
   - [PROTOCOL.md](./PROTOCOL.md) — Five iteration rules (≤ 2 falsifiable changes, frozen parent fork & eval firewall, intermediate audit, equal-budget ablation, atomic `promote` / `rollback` / `distill` / `prune`).
   - [ANTI_PATTERNS.md](./ANTI_PATTERNS.md) — Six empirical verifier/metric shortcuts observed while evolving `Harness4D`.
2. **Two standalone verification scripts** (pure Python + `PyYAML`, zero CV / Blender dependencies):
   - [tools/validate_candidate.py](./tools/validate_candidate.py) — Pre-eval static scan for syntax errors, forbidden imports, missing entry symbols, eval-data leakage, and benchmark/category shortcut tokens.
   - [tools/gate.py](./tools/gate.py) — Paired candidate-vs-parent hard non-regression gate with exact coverage (`n/N`), win/loss/tie counts, and deterministic bootstrap 95% confidence intervals.
3. **Reference example — iterating `Mini-BVB` into `Harness4D` on `MVOIK-4D`**:
   - [examples/mvoik4d_from_minibvb/](./examples/mvoik4d_from_minibvb/README.md) — `domain_spec.md`, `Mini-BVB` starting seed (`seed_config.yaml`), `gate_policy.yaml`, `forbidden_references.yaml`, flat `evolution_summary.jsonl`, concise `reports/` (`00` → `09`), and 4 sanitized diagnostic JSON excerpts in `traces/`.

## Quick Commands

```bash
# 1. Verify the general harness passes leakage & anti-overfitting checks before eval
python meta-harness/tools/validate_candidate.py \
  --target harness/src \
  --target harness/prompts \
  --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml \
  --require-symbol loop.py:run_episode \
  --require-symbol check.py:run_check4d

# 2. Gate paired dev-split metrics (exit 0 = promote, exit 1 = rollback)
python meta-harness/tools/gate.py \
  --parent parent_metrics.json \
  --candidate candidate_metrics.json \
  --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml
```

> **Scope note**: This directory provides prompts, standalone validators, and our human + coding-agent co-evolution archive on `MVOIK-4D` (whose raw videos and multi-view ground truth are hosted externally). You can wire `validate_candidate.py` and `gate.py` into any automated benchmark script or drive iterations directly in Claude Code, Codex, or Antigravity via `SKILL.md`.
