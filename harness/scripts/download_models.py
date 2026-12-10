#!/usr/bin/env python3
"""Download optional open-source 4D vision model snapshots listed in `external_dependencies.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness4d.config import PACKAGE_ROOT, resolve_runtime_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pinned open-source vision backends for Harness4D.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PACKAGE_ROOT / "external_dependencies.json",
        help="Path to external_dependencies.json",
    )
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of model names to download.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved destinations without downloading.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    if args.only:
        wanted = set(args.only)
        models = [m for m in models if m["name"] in wanted]

    paths = resolve_runtime_paths()
    paths.hf_home.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for entry in models:
            print(f"[dry-run] {entry['name']}: {entry['repo_id']}@{entry['revision']} -> {paths.hf_home / entry['local_subdir']}")
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the `vision` extra first: `pip install -e './harness[vision]'`.") from exc

    for entry in models:
        target = paths.hf_home / entry["local_subdir"]
        print(f"Downloading {entry['repo_id']}@{entry['revision']} -> {target}")
        snapshot_download(repo_id=entry["repo_id"], revision=entry["revision"], local_dir=str(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
