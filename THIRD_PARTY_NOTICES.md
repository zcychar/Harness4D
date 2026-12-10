# Third-Party Notices & Licensing Boundaries

This repository's host package (`harness4d`) and verification scripts (`meta-harness/tools/`) are licensed under the Apache License 2.0 (see [LICENSE](./LICENSE)). This repository does **not** vendor third-party model weights, datasets, or the Blender binary.

## Runtime Process Boundary (Blender)

- **Blender** (<https://www.blender.org/>) is licensed under the **GNU General Public License v3.0 (GPL-3.0-or-later)**.
- `harness4d` invokes the user's installed Blender executable exclusively as an **external headless CLI subprocess** (`blender --background --python ...`) exchanging JSON files and rendered images on disk.
- Users executing `blender_audit.py` inside Blender remain subject to Blender's license terms for Blender itself; verify compliance with your legal requirements if redistributing bundled container images containing Blender.

## Optional External Vision Backends

When running `harness/scripts/download_models.py` or enabling GPU perception backends (`pip install -e "./harness[vision]"`), weights are downloaded directly from upstream repositories under their respective licenses:

| Component | Upstream Source | Notes |
|---|---|---|
| **VGGT-1B** | `facebook/VGGT-1B` | Check upstream model card and license terms before commercial use. |
| **SAM 2.1** | `facebook/sam2.1-hiera-large`, `facebook/sam2.1-hiera-small` | Apache-2.0 (verify on upstream Hugging Face card). |
| **CoTracker3** | `facebook/cotracker3` | Check upstream license terms (non-commercial restrictions may apply to specific checkpoints). |
| **Salient Foreground Backends (Optional)** | User-supplied callback or optional third-party segmentation model | Not bundled; users remain responsible for upstream weight licenses. |

## Core Python Dependencies

- `meta-harness/tools/`: `PyYAML` (MIT).
- `harness4d`: `Jinja2` (BSD-3-Clause), `NumPy` (BSD-3-Clause), `opencv-python-headless` (Apache-2.0), `Pillow` (MIT-CMU), `PyYAML` (MIT), `SciPy` (BSD-3-Clause).
- Optional `openai` client extra: `openai` (Apache-2.0).
