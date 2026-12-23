# Checking a grasp against a frozen Blender scene

This research branch tests two questions. Does a gripper carry an independently moving load? How far does that motion depart from the original animation? It extends the Python API. The archived paper and its benchmark tables are unchanged.

## Inputs

Keep an untouched baseline, a separate candidate and a small JSON file describing the actors. Use exact Blender mesh names. List every relevant obstacle. Each mesh belongs to one group. The three entries in each grasp are the payload and the two opposing contact meshes, in that order.

```json
{
  "groups": [["payload"], ["mount", "left_pad", "right_pad"], ["obstacle"]],
  "grasps": [["payload", "left_pad", "right_pad"]],
  "floor_z": 0.0
}
```

Declare a horizontal support plane only when its height in scene coordinates is known. If the load and pads share a single mesh, first inspect the internal component report and separate independently moving parts. Shared attachments can produce surface intersections.

## Run

Use a headless Blender executable and the Python environment that launches it. The example uses eight substeps per native frame and a 2 mm displacement budget. The tests on this branch used Blender 5.3.0. Both scenes must share the time base, units, actor identities and observation windows.

```bash
python -m pip install -e "./harness[dev]" ipctk manifold3d
export BLENDER_BIN="$(command -v blender)"
python -m pytest -q harness/tests
```

Save the following as `audit_pair.py`. Run it with `python audit_pair.py original.blend candidate.blend roles.json review`. Choose a new output directory for each comparison.

```python
import json
import sys
from pathlib import Path

from harness4d.check import run_check4d, run_interaction_pass

baseline, candidate, spec, work = map(Path, sys.argv[1:])
work.mkdir(parents=True, exist_ok=False)
contract = json.loads(spec.read_text(encoding="utf-8"))
reference = run_interaction_pass(
    baseline, work / "reference", contract, substeps=8, timeout=1800
)
result = run_check4d(
    candidate,
    work / "candidate",
    interaction_contract=contract,
    interaction_substeps=8,
    rotation_audit=True,
    motion_reference=reference,
    motion_budget_mm=2.0,
    timeout=1800,
)
print(result["status"])
print(json.dumps(result["interaction"]["frozen_motion"], indent=2))
```

For a repair episode, pass the same `motion_reference` and `motion_budget_mm` to `run_episode`. For a separate joint proposal, `propose_articulated_grip` requires a pin or bridge in addition to the two links. Check any proposed scene against the untouched original. A short lift test alone cannot establish transfer over a complete motion.

## Read the evidence

Start with `candidate/report.md` and `candidate/report.json`. All fields below are under `interaction`.

| Field | What to inspect |
| --- | --- |
| `swept` and `rotation` | Flagged intervals, extra crossings between clear samples, unresolved intervals and a second interpolation check for rotation. Surface contact can trigger an alarm. |
| `link_checks` | Native-frame intersection windows for opposing parts in a single mesh. These are modeling warnings, separate from inter-group counts. |
| `pickup` and `mounted` | Free-load tests with prescribed contact surfaces and, when eligible, driven mounts. Check opening, contact before lift, sustained bilateral proximity, support and measured overlap separately. |
| `frozen_motion.tracks` | Changes to the animated payload's absolute position and displacement, measured against the same undeformed vertex sampling. |
| `frozen_motion.unmatched` | Unstable or changed topology. The affected tracks cannot pass. Independent physical observations remain available. |
| `frozen_motion.replays` | Requested, measured and missing free-load segments, with errors at shared times. Keep the original denominator when a segment is missing. |

Check the source camera, side, rear and elevated views at matching times. A contact panel is available when the verifier can localize an event. Additional views inspect the reconstructed scene. They provide no new observations of the real scene.

Keep preclosed transfers, synthetic approaches and witnessed open-to-lift trials separate. Collision margins, friction, mass and support assumptions can change the outcome. A zero count above a volume threshold still permits smaller intersections. The frozen animation is a reference for fidelity and may itself contain physical errors.
