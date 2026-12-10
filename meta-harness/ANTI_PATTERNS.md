# Verifier & Metric Anti-Patterns

Empirical failure modes encountered while evolving `Harness4D`. Although each example comes from monocular 4D scene reconstruction, the underlying **Goodhart's Law / shortcut dynamics** generalize to most verifier-guided coding agents.

---

## 1. Naive All-Mesh Collision Saturation

- **Symptom**: Physical collision rate sat near `95%–100%` on almost every multi-part scene, giving the agent no gradient to distinguish clean geometry from severe overlap.
- **Root cause**: Testing raw pairwise mesh intersection flags every static intra-object construction seam (e.g., a rim joined to a body or panels forming a frame) as a collision.
- **Measured trap**: In a fixed-asset audit of 19 multi-group scenes (608 frames), switching from entity-grouped checks to naive per-mesh checks exploded flagged frames from **56** to **503**; **413** of the 447 added frames came from rigidly fixed intra-group seams.
- **General fix**: Group rigidly attached sub-parts by semantic entity (`Collection`), exempt static internal seams, and still audit *moving/articulated* sub-parts inside the same group.

## 2. Closed-Solid Engulfment Blind Spot

- **Symptom**: An agent achieved zero surface-intersection alarms by replacing a hollow enclosing object with a closed solid block completely swallowing the inner object.
- **Root cause**: Surface triangle overlap (`BVHTree.overlap`) only fires when boundaries cross; if mesh `A` lies strictly inside closed mesh `B`, zero triangles intersect.
- **Measured trap**: In open-loop 2D baseline runs, closed-solid containment occurred in **17.71%** of frames (and up to **30.24%** in an independent native-timeline cohort scan).
- **General fix**: Supplement surface overlap with a 6-direction jittered ray-parity test (Jordan–Brouwer inside/outside check): odd crossing count flags closed-solid engulfment, while genuine hollow walled shells yield even parity inside their cavity.

## 3. Rendering Modality Gap

- **Symptom**: Early inner-loop runs slashed physical violations dramatically, yet downstream spatiotemporal similarity plummeted unexpectedly.
- **Root cause**: Allowing the agent to inspect/save scenes with transparent alpha backgrounds (`film_transparent = True`) masked background and boundary legibility issues that surfaced once evaluated in opaque RGB.
- **Measured trap**: Spatiotemporal similarity dropped to **0.6933** under unaligned transparent-film self-checks and recovered to **0.9003** once opaque RGB world alignment and boundary contrast feedback were enforced inside the loop.
- **General fix**: Audit the exact output modality consumed downstream; fail or warn whenever transparency/format flags diverge from the real observation space.

## 4. Unmasked Background Shortcut

- **Symptom**: Scenes where reconstructed objects were severely undersized — or partially missing — scored *competitively* or even higher on full-frame pixel PSNR.
- **Root cause**: When a large fraction of the frame is uniform background, predicting blank background maximizes pixel-averaged scores far more cheaply than getting 3D pose and geometry right.
- **Measured trap**: An open-loop baseline with low foreground fidelity posted misleadingly strong unmasked PSNR relative to better-scaled multi-object reconstructions until masked foreground PSNR, area ratio, and multi-view projection were tracked jointly.
- **General fix**: Evaluate foreground alignment inside foreground masks alongside area-scale ratio and centroid shift, and verify 3D consistency from held-out viewpoints.

## 5. Entity-Merging Verifier Escape

- **Symptom**: Once cross-entity collision penalties are enforced, a strong coding agent can trivially reduce inter-entity overlap by merging distinct moving objects into one `Collection` (or omitting secondary objects entirely).
- **Root cause**: A collision checker defined *between* agent-declared entity groups trusts the agent's partitioning unless cardinality and correspondence are anchored externally.
- **Measured trap**: Static verifier audits caught single-group collapses where cross-entity metrics became undefined, plus dropped moving objects during ablations.
- **General fix**: Pair grouping-based verifiers with a source-only one-to-one reprojection lock (`entity_lock.py` using Hungarian matching over tracked moving centroids) before permitting `DONE`.

## 6. Uniform Subsampling Blindness & Patch Accumulation

- **Symptom**: (a) Real improvements to brief contact or release transitions registered `0.000` change in automated scoring; (b) stacking sequential post-hoc patches raised one local metric while quietly degrading another.
- **Root cause**: (a) Sparse uniform frame sampling steps cleanly over brief dynamic events; (b) unconstrained global tweaks couple unrelated visual or geometric degrees of freedom.
- **Measured trap**:
  - In a release-timing check, only 12/128 rendered images changed, falling completely between all 16 uniformly sampled judge frames.
  - A global exposure adjustment lowered foreground color error slightly but blew up unmasked background absolute RGB error from **0.319** to **25.638** until rolled back and decoupled per object (**0.322**).
- **General fix**: Expose parameterized event-window sampling (`base_frames` + `extra_frames` anchored to transitions), run hard non-regression gates on every coupled side channel, and distill durable fixes back into the inner loop instead of stacking post-hoc scripts.
