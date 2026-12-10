# Minimal Offline `check4d` Example (No GPU Required)

Requires only `pip install -e ./harness` and Blender 4.2+.

```bash
blender --background -noaudio --factory-startup \
  --python harness/examples/minimal_check/generate_samples.py -- --out /tmp/h4d_demo

harness4d check /tmp/h4d_demo/clean.blend        --out /tmp/h4d_demo/out_clean        --no-render
harness4d check /tmp/h4d_demo/penetrating.blend  --out /tmp/h4d_demo/out_penetrating  --no-render
harness4d check /tmp/h4d_demo/contained.blend    --out /tmp/h4d_demo/out_contained    --no-render
harness4d check /tmp/h4d_demo/hollow_valid.blend --out /tmp/h4d_demo/out_hollow       --no-render
```

Expected statuses:
- `clean.blend` → `clean`
- `penetrating.blend` → `needs_refinement` (`SURFACE_PENETRATION`)
- `contained.blend` → `needs_refinement` (`SOLID_CONTAINMENT`)
- `hollow_valid.blend` → `clean` (open hollow shell with even parity outside walls)
