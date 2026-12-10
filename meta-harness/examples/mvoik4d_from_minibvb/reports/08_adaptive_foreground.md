# 08_adaptive_foreground — Background-agnostic mask routing (`promote`)

- **Parent**: `07_anti_merge_entity_lock` | **Cohort**: `core-20` synthetic textured backgrounds (`12` dev + `8` held-out × `32` frames)
- **Trace**: [08_foreground_routing.json](../traces/08_foreground_routing.json)

## Change & Hypothesis
Replace the white-backdrop-biased border threshold with RGB-only adaptive routing (`foreground.py`): uniform background (any color with low border std) → optional salient mask (guarded against image/border flooding) → 4-cluster border palette k-means → temporal motion fallback.

## Results (strategy frozen on `dev_12` before scoring `heldout_8`)
- `dev_12` mean IoU: legacy `0.5785` → salient-only `0.8325` → routed **`0.9831`**.
- `heldout_8` mean IoU: legacy `0.3896` → salient-only `0.8235` → routed **`0.9210`**.
- `all_20` mean IoU: `0.5029` → **`0.9583`** (precision `0.9731`, recall `0.9849`).

## Failure / Boundary Case
The worst single held-out scene still scored `0.5518` IoU, and cleaner frontend masks alone do not eliminate downstream end-to-end reconstruction drops under cluttered textures (in-progress paired ablations still showed lower masked PSNR / higher FVD despite flat penetration).

## Takeaway
Remove implicit studio-white assumptions early; isolate foreground routing behind a small, unit-tested module with a pluggable `salient_fn`.
