#!/usr/bin/env python3
"""Static leakage, anti-overfitting, and syntax validator for candidate harness files.

Inspired by source-level `forbidden_references` validation in `stanford-iris-lab/meta-harness`.
Run before executing any costly benchmark evaluation.

Usage:
    python meta-harness/tools/validate_candidate.py \\
        --target harness/src \\
        --target harness/prompts \\
        --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections.abc import Sequence
from pathlib import Path

import yaml

UNIVERSAL_FORBIDDEN = (
    "with_gt",
    "eval_views",
    "heldout_gt",
    "dual_vqa_shared",
    "mvoik4d_qa.jsonl",
)

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache"}
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".j2", ".txt", ".md", ".json", ".sh"}


def load_forbidden_patterns(path: str | Path | None) -> tuple[list[str], list[str]]:
    literals = list(UNIVERSAL_FORBIDDEN)
    regexes: list[str] = []
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        literals.extend(str(x) for x in (raw.get("literals") or []))
        regexes.extend(str(x) for x in (raw.get("regexes") or []))
    return literals, regexes


def iter_candidate_files(targets: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for path in sorted(p for p in target.rglob("*") if p.is_file()):
                if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
                    continue
                if path.suffix.lower() in TEXT_SUFFIXES:
                    files.append(path)
        else:
            raise FileNotFoundError(f"Target path not found: {target}")
    return files


def validate_targets(
    targets: Sequence[Path],
    *,
    literals: Sequence[str] = UNIVERSAL_FORBIDDEN,
    regexes: Sequence[str] = (),
    forbidden_imports: Sequence[str] = (),
    require_functions: dict[str, Sequence[str]] | None = None,
) -> list[dict[str, str]]:
    """Return a list of violation dicts (empty list means candidate passed static checks)."""
    findings: list[dict[str, str]] = []
    compiled = [re.compile(pat, re.IGNORECASE) for pat in regexes]
    req_map = require_functions or {}
    seen_defs: dict[str, set[str]] = {}

    for path in iter_candidate_files(targets):
        text = path.read_text(encoding="utf-8", errors="replace")
        low = text.lower()
        for lit in literals:
            if lit.lower() in low:
                findings.append({"file": str(path), "kind": "forbidden_literal", "detail": lit})
        for pat in compiled:
            match = pat.search(text)
            if match:
                findings.append({"file": str(path), "kind": "forbidden_regex", "detail": match.group(0)})

        if path.suffix == ".py":
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                findings.append({"file": str(path), "kind": "syntax_error", "detail": f"line {exc.lineno}: {exc.msg}"})
                continue
            defs = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            seen_defs[path.name] = defs
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(alias.name == bad or alias.name.startswith(f"{bad}.") for bad in forbidden_imports):
                            findings.append({"file": str(path), "kind": "forbidden_import", "detail": alias.name})
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and any(node.module == bad or node.module.startswith(f"{bad}.") for bad in forbidden_imports)
                ):
                    findings.append({"file": str(path), "kind": "forbidden_import", "detail": node.module})

    for filename, symbols in req_map.items():
        if filename not in seen_defs:
            findings.append({"file": filename, "kind": "missing_module", "detail": f"expected {filename}"})
            continue
        for sym in symbols:
            if sym not in seen_defs[filename]:
                findings.append({"file": filename, "kind": "missing_symbol", "detail": f"expected def/class {sym}"})
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate candidate harness files against leakage and syntax rules.")
    parser.add_argument("--target", type=Path, action="append", required=True, help="File or directory to scan.")
    parser.add_argument("--forbidden", type=Path, default=None, help="YAML file listing forbidden literals/regexes.")
    parser.add_argument("--forbid-import", action="append", default=[], help="Disallowed Python module prefix.")
    parser.add_argument("--require-symbol", action="append", default=[], metavar="FILE:SYMBOL", help="Required top-level symbol.")
    args = parser.parse_args(argv)

    literals, regexes = load_forbidden_patterns(args.forbidden)
    req_map: dict[str, list[str]] = {}
    for spec in args.require_symbol:
        fname, sym = spec.split(":", 1)
        req_map.setdefault(fname, []).append(sym)

    findings = validate_targets(
        args.target,
        literals=literals,
        regexes=regexes,
        forbidden_imports=args.forbid_import,
        require_functions=req_map,
    )
    print(json.dumps({"passed": len(findings) == 0, "violations": findings}, indent=2))
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
