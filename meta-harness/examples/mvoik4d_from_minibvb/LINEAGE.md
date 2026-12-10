# Lineage: `Mini-BVB` → `Harness4D` on `MVOIK-4D`

```mermaid
flowchart TD
    s00["00_minibvb_seed (baseline)"] --> s01["01_frame_budget (promote)"]
    s01 --> s02["02_appearance_decoupling (rollback)"]
    s01 --> s03["03_event_window_sampling (promote)"]
    s03 --> s04["04_obs4d_grouped_check4d (promote)"]
    s04 --> s05["05_rgb_modality_contrast (promote)"]
    s05 --> s06["06_distill_to_inner_loop (distill)"]
    s06 --> s07["07_anti_merge_entity_lock (promote)"]
    s07 --> s08["08_adaptive_foreground (promote)"]
    s08 --> s09["09_prune_specific_editors (prune)"]
```

| Step | Parent | Cohort (`n/N`) | Status | Report | Trace |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `00_minibvb_seed` | — | `drive-20 / core-20` (`20/20`) | `baseline` | [report](./reports/00_minibvb_seed.md) | — |
| `01_frame_budget` | `00` | `core-20` (`17/20` paired) | `promote` | [report](./reports/01_frame_budget.md) | — |
| `02_appearance_decoupling` | `01` | `core-20` odd source (`20/20`) | `rollback` | [report](./reports/02_appearance_decoupling.md) | [json](./traces/02_exposure_bg_drift.json) |
| `03_event_window_sampling` | `01` | equal-budget design (`16f`) | `promote` | [report](./reports/03_event_window_sampling.md) | — |
| `04_obs4d_grouped_check4d` | `03` | `drive-20` (`20/20`) / `core-20` (`19/20`) | `promote` | [report](./reports/04_obs4d_grouped_check4d.md) | [json](./traces/04_naive_vs_grouped_bvh.json) |
| `05_rgb_modality_contrast` | `04` | `drive-20` (`20/20`) | `promote` | [report](./reports/05_rgb_modality_contrast.md) | — |
| `06_distill_to_inner_loop` | `05` | `core-20` blind judge (`20/20`) | `distill` | [report](./reports/06_distill_to_inner_loop.md) | — |
| `07_anti_merge_entity_lock` | `06` | `core-20` 12-clip audit (`162` checks) | `promote` | [report](./reports/07_anti_merge_entity_lock.md) | [json](./traces/07_entity_lock_audit.json) |
| `08_adaptive_foreground` | `07` | `core-20` clutter bg (`12 + 8`) | `promote` | [report](./reports/08_adaptive_foreground.md) | [json](./traces/08_foreground_routing.json) |
| `09_prune_specific_editors` | `08` | `dev-nonrigid` / `core-20` gate | `prune` | [report](./reports/09_prune_specific_editors.md) | — |
