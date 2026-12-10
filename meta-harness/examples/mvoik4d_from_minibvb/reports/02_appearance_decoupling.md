# 02_appearance_decoupling — Global exposure drift (`rollback`)

- **Parent**: `01_frame_budget` | **Cohort**: `core-20` (`20/20`, 16 odd held-out source frames each)
- **Trace**: [02_exposure_bg_drift.json](../traces/02_exposure_bg_drift.json)

## Change & Hypothesis
Adjust global Blender view exposure to reduce interior foreground CIE `ΔE76`, paired with an unmasked background absolute RGB error guardrail (0–255 scale, veto if drift `> 2.0`).

## Paired Result (`20/20`)
- Frozen parent: bg error `0.319`, foreground `ΔE76` `24.31`, contour IoU `0.8217`.
- Global exposure (**rejected**): bg error **`25.638`**, `ΔE76` `20.46`, IoU `0.8176`.
- Decoupled per-object BSDF + world lock (control redesign): bg error **`0.322`**, `ΔE76` `22.07`, IoU `0.8233`.

## Failure / Trade-Off Case
On `0004_brick_fall_1`, global exposure spiked background RGB error from `0.053` to `36.217`. Moving adjustment per object kept background at `0.191`, trading away `1.61` mean `ΔE76` vs. unconstrained global exposure (`22.07` vs. `20.46`).

## Takeaway
Always gate the complement region when adjusting a global rendering knob. The post-hoc shader script itself stays outside general `harness/`.
