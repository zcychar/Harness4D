# 07_anti_merge_entity_lock — Anti-merge lock & BMesh safety fix (`promote`)

- **Parent**: `06_distill_to_inner_loop` | **Cohort**: `core-20` 12-clip ablation audit (`162` checks across `7` groups)
- **Trace**: [07_entity_lock_audit.json](../traces/07_entity_lock_audit.json)

## Changes & Hypotheses
1. Add `entity_lock.py`: one-to-one Hungarian matching from moving source reference tracks to projected candidate `Collection` centers before permitting `DONE`.
2. Replace `bm.from_mesh(me)` in `blender_audit.py` with explicit vertex/polygon copying to eliminate evaluated custom-data crashes on Blender 5.x.

## Results
- Across `7` audited groups (`162` checks, `model_a` & `model_b`, clean and cluttered inputs): **`0` false passes** (no `DONE` without a matching passed check hash), and `13` initially rejected runs revised and recovered.
- Explicit BMesh construction resolved the evaluated-mesh crash while matching reference JSON fields identically on unaffected scenes.

## Failure / Boundary Case
Clips with zero reliable moving reference tracks have no motion anchors and abstain (pass trivially), so dropped *static* objects are not caught by this check alone.

## Takeaway
Every entity-grouped collision verifier needs a paired cardinality/correspondence lock so agents cannot pass simply by merging moving objects.
