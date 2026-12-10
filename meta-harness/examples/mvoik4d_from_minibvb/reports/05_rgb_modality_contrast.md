# 05_rgb_modality_contrast — Opaque RGB lock & boundary contrast (`promote`)

- **Parent**: `04_obs4d_grouped_check4d` | **Cohort**: `drive-20` (`20/20`)

## Changes & Hypotheses
1. Flag scenes saved with `scene.render.film_transparent = True` so verification matches opaque RGB input/evaluation modality.
2. Add source-camera framing IoU/area ratio and CIE Lab silhouette boundary contrast checks inside `check4d`.

## Paired Results (`drive-20`, `20/20`: `seed → v1 → v2`)
- V-JEPA 2.1 visual: `0.8528 → 0.6933 →` **`0.9003`**.
- 4-view masked PSNR / LPIPS: `14.34 → 14.89 →` **`15.03 dB`** / `0.1933 → 0.1810 →` **`0.1767`**.
- Combined violation rate / containment: `78.23% → 11.15% →` **`9.48%`** / `17.71% → 5.00% →` **`0.42%`**.

## Failure / Generalization Fix
The initial research implementation composited renders over hardcoded white `(255, 255, 255)`. The public `harness/src/harness4d/{blender_audit,check}.py` renders opaque `cam_rgb_f*.png` frames (falling back to source background pixels) so contrast checks work on dark, light, and textured backgrounds alike.

## Takeaway
A single render flag mismatch (`film_transparent = True`) cost `> 0.20` V-JEPA similarity; always lock self-check modality to real output modality.
