# 09_prune_specific_editors — Prune category-specific scripts (`prune`)

- **Parent**: `08_adaptive_foreground` | **Cohort**: `dev-nonrigid` (`12 + 6 + 2`) & `core-20` gated replay (`20/20`)
- **Resulting `harness/src` SHA-256**: `7cec44d7c776666501a7ac5fd31651a3244c5a4d3a5ac779f4e822aca23975c5`

## What Was Evaluated
Seven interaction-specific post-hoc geometry rounds improved pre-registered development subsets without retraining:
- Slicing (`12` clips, `7` dual-mesh edited): piece overlap `67 → 12 / 256`, opening timing error `5.17 → 2.00` ticks, quaternion pose rigidification shrinkage `5.77% → 0.00002%` (`0.46%` at half-frames).
- Pressing (`6` clips, `3` measurable): compression error `-27.8%` (`1.510 → 1.089` pp); tool contact `6/32 → 32/32` on one lagging clip (peak timing shifted `0 → 3`).
- Bilateral grasping (`2` clips, `1` edited): slip `3.81% → 1.88%`, post-stop opening `2/6 → 6/6`.

## Why It Was Pruned from `harness/`
On the broader `20`-clip gated cohort, combined contact operators changed only `4/20` scenes and the strict non-regression gate accepted **`0/4`** (1 penetration veto, 1 silhouette drop veto, 2 flat/worse). They also depended on pre-split dual meshes (`4/12` untouched) and fixed tool/receiver labels (`3/6` untouched).

## Takeaway
Local wins on narrow, pre-labeled subsets do not belong in a general harness. Strip category scripts and benchmark constants (`fovy=49.1°`, white compositing) so `harness/` stays minimal and general.
