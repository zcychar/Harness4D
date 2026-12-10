# 04_obs4d_grouped_check4d — 4D sensing + grouped topology verifier (`promote`)

- **Parent**: `03_event_window_sampling` | **Cohort**: `drive-20` (`20/20`) & `core-20` detector isolation (`19/20`, 608 frames)
- **Trace**: [04_naive_vs_grouped_bvh.json](../traces/04_naive_vs_grouped_bvh.json)

## Changes & Hypotheses
1. Add `obs4d` / on-demand `track4d` with depth-edge erosion and **explicit `NaN` during occlusion** (no interpolated fake coordinates).
2. Add headless `check4d` auditing `Collection`-grouped BVH surface penetration and 6-ray Jordan–Brouwer closed-solid containment, binding `DONE` to the verified `.blend` SHA-256.

## Results
- `drive-20` (`20/20`): combined violations **`78.23% → 11.15%`**; solid containment **`17.71% → 5.00%`**.
- Same-asset isolation (`19` multi-group scenes, `608` frames): flat per-mesh BVH flagged **`503`** frames vs. **`56`** with grouping (`413/447` extra frames were rigid intra-group seams).
- `core-20` native scan (`2 / 5 / 10 mm`): `77.66 / 71.13 / 59.91%` → **`12.66 / 9.21 / 9.05%`**; containment `30.24% → 0.00%` (`19/20` multi-group).

## Mandatory Regression Case
In this first closed-loop rollout (`v1`), `drive-20` `V-JEPA 2.1` visual similarity **dropped from `0.8528` to `0.6933`** due to unaligned transparent-film self-checks (fixed in step `05`).

## Takeaway
Honest uncertainty (`NaN`) plus non-saturated grouped topology feedback slashes physical violations, and multi-axis scoring immediately catches collateral regressions.
