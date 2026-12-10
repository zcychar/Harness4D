# 06_distill_to_inner_loop — Distill post-hoc patches inward (`distill`)

- **Parent**: `05_rgb_modality_contrast` | **Cohort**: `core-20` (`20/20`, 3-round anonymous `Qwen2.5-VL-7B-Instruct` blind judge)

## Change & Hypothesis
Replace multi-round open-loop host-side repair scripts with native `check4d` diagnostic feedback consumed inside a single reversible coding-agent loop.

## Results (3-round blind judge, `20/20`)
- Open-loop `Mini-BVB`: Relation `6.60 ± 0.04`, Deform `7.11 ± 0.02`, VQA acc `77.78%`, retention `93.76%`.
- Single-loop distilled harness: Relation **`6.92 ± 0.13`**, Deform **`7.34 ± 0.07`**, VQA acc **`83.33%`**, retention **`99.21%`**.
- Extra hard-gated post-hoc refinement: Relation `6.91 ± 0.12`, Deform `7.43 ± 0.09` (`98.15%` decision stability across a 729-config gate sweep; only 1/20 scene flipped).

## Failure / Trade-Off Case
Stacking extra post-hoc refinement left `FVD` (`441.08 → 446.51`) and `Long` (`0.4756 → 0.4689`) unimproved (`4/20` edits vetoed). Separate exploratory MuJoCo 3.3.7 rigid-body replay also failed strict drop-settle (`5/20` round 1, `4/20` round 2) and PD passive-motion screening (`0/11` eligible clips), leaving dynamics fidelity an open problem.

## Takeaway
Distill durable diagnostic signals into `check4d` and delete fragile external patch stacks instead of layering them forever.
