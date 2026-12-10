# Onboarding Prompt — Adapting This Meta-Harness to a New Task

Point your coding agent to this file **before** editing code. The goal is to produce a short `domain_spec.md` defining what can evolve, what stays frozen, and how candidates are verified — without starting any evaluation run yet.

## 1. Check Fit First

Confirm all three before writing a loop:
- [ ] You have a fixed set of repeated tasks (not a single one-off demo).
- [ ] Candidate harnesses can be compared under the same scoring script or rubric.
- [ ] Improving the surrounding harness (observations, prompts, tools, verifiers, loop contract) can plausibly lift performance with the **base model held fixed**.

## 2. Ask Focused Questions (1–2 at a Time)

Inspect the existing repo interfaces and baseline first so you do not ask the user for facts already on disk. Never invent baseline metrics or expected gains. Mark anything unresolved as `unknown` with a clear owner/next step.

## 3. Required Sections in `domain_spec.md`

1. **Task & Starting Seed**: What input enters the harness, what valid output looks like, and the exact runnable starting baseline (e.g., `Mini-BVB` equivalent with zero 4D tools).
2. **Mutable vs. Frozen Boundary**:
   - **Mutable**: exact files or directories a proposer may create or edit (e.g., prompt template, sampling config, new candidate module, verifier rules).
   - **Frozen (Read-Only)**: base model & decoding params, budget caps, dataset splits, held-out evaluation code, and grading rubrics.
3. **Evaluation & Leakage Firewall**: Separate development/search splits from sealed final tests. List `forbidden_references` (task IDs, filenames, verifier paths, category shortcut words) checked statically by `tools/validate_candidate.py` before running any candidate.
4. **Hard Non-Regression Gate**: Which metrics trigger an automatic `rollback` via `tools/gate.py`, which primary metric determines gain, and how timeouts, crashes, and missing runs (`n/N`) are counted.
5. **Saved Diagnostic Evidence**: Where candidate configs/snapshots, `evolution_summary.jsonl`, short `reports/*.md` (≤ 30 lines each), and raw failure traces live.
6. **Budget, Stopping Rule & Smoke Check**: Smallest single-instance sanity check to pass before spending budget on a cohort, max iterations/cost, and when to stop.

## 4. Handoff

Write `domain_spec.md`, list any open `unknown` items, and stop for user confirmation before running iteration 1.
