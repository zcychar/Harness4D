# 03_event_window_sampling — Configurable `N + K` sampling (`promote`)

- **Parent**: `01_frame_budget` | **Cohort**: equal-budget allocation (`16` total frames by default)

## Change & Hypothesis
Replace purely uniform sampling with `N` equal-duration window anchor frames (keeping frame `0`, frame `T - 1`, and sharpness-weighted interior midpoints) plus `K` extra transition frames ranked by occlusion boundaries, proximity onset/end, mask splits, and velocity extrema, subject to `min_frame_gap`.

## Public Harness Generalization
Initially tested at `12 + 4 = 16` frames to match step `01`'s budget; generalized in `harness/configs/default.yaml` (`EventSamplingConfig`) so `strategy` (`event_window | uniform`), `base_frames`, `extra_frames`, `min_frame_gap`, and `sheet_cols` are all configurable via YAML or CLI.

## Failure / Boundary Case
On nearly static clips (or weak CPU-only occlusion signals), few event candidates fire and extra slots fall back deterministically to the midpoints of the largest unselected gaps, collapsing gracefully toward uniform spacing.

## Takeaway
Reallocating the same context budget toward rapid state transitions adds coverage without inflating prompt size — expose `(N, K)` rather than hardcoding `12+4`.
