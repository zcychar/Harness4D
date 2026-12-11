# Quickstart

## Offline `check4d` smoke test (no GPU, Blender 4.2+)

```bash
pip install -e ./harness

blender --background -noaudio --factory-startup \
  --python harness/examples/minimal_check/generate_samples.py -- --out /tmp/h4d_demo

harness4d check /tmp/h4d_demo/penetrating.blend --out /tmp/h4d_demo/out --no-render
harness4d check /tmp/h4d_demo/contained.blend   --out /tmp/h4d_demo/out_solid --no-render
```

## Run on a monocular video

```bash
pip install -e "./harness[openai]"          # add `[vision]` for VGGT-1B / SAM 2.1 / CoTracker3
cp .env.example .env                        # set OPENAI_API_KEY, HARNESS4D_MODEL, BLENDER_BIN

harness4d observe video.mp4 --out ws/ref_4d --base-frames 12 --extra-frames 4 --foreground-mode auto
harness4d run video.mp4 --workspace ws --log-dir logs --ref-dir ws/ref_4d
```

## Static validator & paired gate

```bash
python meta-harness/tools/validate_candidate.py \
  --target harness/src --target harness/prompts \
  --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml \
  --require-symbol loop.py:run_episode --require-symbol check.py:run_check4d

python meta-harness/tools/gate.py \
  --parent parent_metrics.json --candidate candidate_metrics.json \
  --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml
```

For the archived Core-20 cohort, add `--cohort meta-harness/examples/mvoik4d_from_minibvb/evaluation/core20.json` to the gate command. To reproduce the published replay scores, follow the [Core-20 evaluation](./meta-harness/examples/mvoik4d_from_minibvb/evaluation/README.md).

For full reference documentation, see [`harness/README.md`](./harness/README.md) and [`meta-harness/README.md`](./meta-harness/README.md).
