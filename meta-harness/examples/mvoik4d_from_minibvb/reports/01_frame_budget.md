# 01_frame_budget — Uniform input frame sweep (`promote`)

- **Parent**: `00_minibvb_seed` | **Cohort**: `core-20` (`17/20` paired across 16 vs. 24 frames)

## Change & Hypothesis
Increase uniform source frames (`8 → 16 → 24 → 32`) with the same open-loop prompt to test whether denser raw RGB observations fix penetration and dynamics. *(Note: `8 → 16` also switched into the containerized agent driver, so `16` vs. `24` is the matched comparison.)*

## Paired Result (`17` shared completed clips)
- Completion: `16f` finished **`20/20`**; `24f` dropped to **`17/20`**.
- Relation / Deform: `6.10 → 6.37` / `6.50 → 6.87`.
- V-JEPA 2.1 visual: `0.8527 → 0.8497` (flat/slight dip).
- Scene BVH overlap: `83.09% → 83.27%` (no reduction).

## Failure / Non-Improved Case
`3/20` clips failed to complete at 24 frames, and collision overlap stayed above `83%` regardless of uniform frame density.

## Takeaway
Adopt `16` frames as the modest default budget, keep frame count configurable, and invest in **where** frames are placed (`03_event_window_sampling`).
