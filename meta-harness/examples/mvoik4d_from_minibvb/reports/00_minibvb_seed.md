# 00_minibvb_seed — Open-loop 2D baseline (`baseline`)

- **Parent**: `none` | **Cohort**: `drive-20` & `core-20` (`20/20`) | **Seed config**: [seed_config.yaml](../seed_config.yaml)

## What Started Here
A fixed multimodal coding agent (`model_a`) inspects 2D RGB video frames and runs headless Blender scripts via `bash`, receiving only stdout/stderr and exit codes (`perception.enabled: false`, `verification.enabled: false`).

## Measured Baseline
- Script execution success: `100.0%` (`20/20`).
- `drive-20`: `78.23%` combined physical violation rate; `17.71%` closed-solid containment; `14.34 dB` masked PSNR; `0.8528` V-JEPA 2.1 visual.
- `core-20` native-timeline scan (`3,862` frames): `77.66%` / `71.13%` / `59.91%` inter-entity penetration at `2 / 5 / 10 mm`; `30.24%` solid containment.

## Failure Pattern
Clean exit codes hid flattened 3D depth planes, severe cross-object penetration, closed solids enclosing inner objects, and low-contrast foreground edges disappearing into matching backgrounds.

## Takeaway
The bottleneck is blindness, not syntax. Future steps must improve observations and verification around the fixed model.
