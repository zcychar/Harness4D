# Reference Example: Iterating `Mini-BVB` → `Harness4D` on `MVOIK-4D`

This folder organizes how we started from a **`Mini-BVB`-style baseline** (2D video frames + headless shell exit codes only, [`seed_config.yaml`](./seed_config.yaml)) and evolved it into the general-purpose [`harness/`](../../../harness/README.md) using the Meta-Harness prompt + verification workflow.

> **Honest provenance**: Steps `00` → `09` in [`evolution_summary.jsonl`](./evolution_summary.jsonl) archive our **human + coding-agent co-evolution** history rather than an unattended single-command autonomous search run. Rows also come from **distinct cohorts** (labeled explicitly in the `cohort` field — never compare numbers directly across different cohorts). Internal model codenames are anonymized as `model_a` / `model_b`.

## Files

| File | Purpose |
| :--- | :--- |
| [domain_spec.md](./domain_spec.md) | Task definition, **mutable vs. frozen** boundaries, `MVOIK-4D` split firewall, and stopping rule. |
| [seed_config.yaml](./seed_config.yaml) | Starting `Mini-BVB`-equivalent configuration (`perception.enabled: false`, `verification.enabled: false`). |
| [gate_policy.yaml](./gate_policy.yaml) | Paired non-regression hard gate passed to `meta-harness/tools/gate.py`. |
| [forbidden_references.yaml](./forbidden_references.yaml) | Leakage & anti-overfitting denylist passed to `meta-harness/tools/validate_candidate.py`. |
| [evolution_summary.jsonl](./evolution_summary.jsonl) | Append-only flat log (one JSON object per step `00` → `09`, with explicit `cohort` and `status`). |
| [LINEAGE.md](./LINEAGE.md) | Visual Mermaid graph and index linking every report and trace excerpt. |
| `reports/00..09.md` | Short (≤ 30-line) per-iteration diagnosis notes. |
| `traces/*.json` | Four sanitized real diagnostic JSON excerpts backing steps `02`, `04`, `07`, and `08`. |

## Independent replay evaluation

[Core-20 judge scores](./evaluation/README.md) include all four views and three scoring rounds for Mini-BVB, AHa-3D, frozen v2 and the gated replay. The accompanying script recomputes the table and counts improvements and regressions by scene.

## Running the Next Iteration (`10_...`)

1. Point your coding agent to [skills/evolve-harness/SKILL.md](../../skills/evolve-harness/SKILL.md) together with [domain_spec.md](./domain_spec.md), [evolution_summary.jsonl](./evolution_summary.jsonl), and `traces/`.
2. Run the static validator before executing any model calls:
   ```bash
   python meta-harness/tools/validate_candidate.py \
     --target harness/src \
     --target harness/prompts \
     --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml \
     --require-symbol loop.py:run_episode \
     --require-symbol check.py:run_check4d
   ```
3. Run your local paired evaluation against the `Mini-BVB` seed (`harness4d run --config meta-harness/examples/mvoik4d_from_minibvb/seed_config.yaml ...`) or current promoted `harness/configs/default.yaml`.
4. Gate the resulting per-case JSONs with `python meta-harness/tools/gate.py --parent parent.json --candidate candidate.json --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml`, append one line to `evolution_summary.jsonl`, and add `reports/10_<slug>.md`.
