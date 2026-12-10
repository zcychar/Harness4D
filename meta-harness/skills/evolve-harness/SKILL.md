---
name: evolve-harness
description: Run one disciplined Meta-Harness proposal step — inspect evolution_summary.jsonl and raw failure traces, write a domain-general candidate edit, check leakage/contracts, and draft a <=30-line iteration report.
---

# Evolve Harness (One Iteration)

Run **one** iteration of harness improvement around a fixed base model.

**Separation of roles**: When an outer script executes the benchmark, do **not** run full held-out scoring yourself inside this proposal step. When iterating interactively with a human operator, run only the smoke check and static validator (`tools/validate_candidate.py`), wait for the paired dev-split evaluation outputs, then run `tools/gate.py`.

## Hard Rules (CAN / CANNOT)

- **CAN**:
  - Read `domain_spec.md`, `evolution_summary.jsonl`, `reports/*.md`, and raw dev-split files under `traces/` or `logs/`.
  - Propose **at most 2 focused changes** ranked by importance, stated as:
    `Change -> Predicted failure reduction -> Refutation criterion`.
  - Create a new candidate config/module (or edit only the mutable paths declared in `domain_spec.md`).
- **CANNOT**:
  - Modify or overwrite prior evaluated candidates, sealed test evaluators, dataset splits, or `tools/gate.py` / `tools/validate_candidate.py`.
  - Inspect held-out test inputs, held-out multi-view ground truth, or final test scores while choosing edits.
  - Import code from another unmerged experimental candidate; copy cleanly or build on the active promoted baseline.
  - Repeat a `rollback` or `prune` idea unless you explicitly diagnose and remove its previous failure mechanism.

## Anti-Overfitting Test

- Never mention task IDs, scene names, object categories (e.g., specific foods/toys), or benchmark constants in general harness code, prompts, or comments.
- Ask before editing: *"Would this mechanism still make sense to an engineer running this harness on 50 completely unfamiliar videos with different objects and backgrounds?"* If the answer is no, **reject or prune it** instead of editing `harness/`.
- Prefer **distilling diagnostics into the inner verifier** over stacking external post-hoc patch scripts.
- Check [ANTI_PATTERNS.md](../../ANTI_PATTERNS.md) before lengthening the prompt — many failures are verifier blindness or rendering-modality mismatches, not prompt wording.

## Single-Iteration Workflow

1. **Backfill missing short report (if any)**: For the most recent evaluated entry in `evolution_summary.jsonl` that lacks a report file under `reports/`, write one in **≤ 30 lines**: what changed, paired `n/N` deltas (improved and regressed), one mandatory failure case, and one lesson.
2. **Diagnose from raw evidence**: Read `evolution_summary.jsonl` (especially `rollback` and `prune` entries) plus raw failure JSONs/logs via direct file reads or `grep`. Do not rely on a single averaged score.
3. **Draft hypothesis & minimal edit**: Propose ≤ 2 domain-general changes in a short note, then implement the smallest clean diff inside the mutable boundary.
4. **Run provider-free checks before spending eval budget**:
   ```bash
   python meta-harness/tools/validate_candidate.py --target harness/src --target harness/prompts --forbidden <example>/forbidden_references.yaml
   pytest -v -m "not blender" harness/tests
   ```
5. **Gate & log after dev evaluation returns**:
   ```bash
   python meta-harness/tools/gate.py --parent parent.json --candidate candidate.json --policy <example>/gate_policy.yaml
   ```
   Append one line to `evolution_summary.jsonl` with verdict `promote`, `rollback`, `distill`, or `prune` (always including exact `cohort` and `n/N`). Keep failed entries permanently so future iterations do not repeat them.
