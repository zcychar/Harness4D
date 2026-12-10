"""Tests for standalone Meta-Harness verification tools and the MVOIK-4D reference example."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MH_ROOT = REPO_ROOT / "meta-harness"
EXAMPLE_DIR = MH_ROOT / "examples" / "mvoik4d_from_minibvb"
FORBIDDEN_IMPORTS = {"harness4d", "bpy", "torch", "cv2", "numpy", "scipy", "PIL", "openai"}


def _load_tool(name: str):
    path = MH_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"mh_tool_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tools_stay_lightweight_without_domain_imports() -> None:
    for py_file in (MH_ROOT / "tools").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def test_gate_promote_and_rollback() -> None:
    gate = _load_tool("gate")
    policy = gate.load_policy(EXAMPLE_DIR / "gate_policy.yaml")
    parent = {
        "cases": {
            "c1": {"violation_frame_rate": 0.4, "solid_containment_rate": 0.2, "background_abs_rgb_err": 0.3, "fg_silhouette_iou": 0.70, "fg_edge_f1": 0.65},
            "c2": {"violation_frame_rate": 0.3, "solid_containment_rate": 0.1, "background_abs_rgb_err": 0.3, "fg_silhouette_iou": 0.75, "fg_edge_f1": 0.70},
        }
    }
    good = {
        "cases": {
            "c1": {"violation_frame_rate": 0.1, "solid_containment_rate": 0.0, "background_abs_rgb_err": 0.35, "fg_silhouette_iou": 0.76, "fg_edge_f1": 0.72},
            "c2": {"violation_frame_rate": 0.1, "solid_containment_rate": 0.0, "background_abs_rgb_err": 0.31, "fg_silhouette_iou": 0.80, "fg_edge_f1": 0.75},
        }
    }
    bad_bg = {
        "cases": {
            "c1": {**good["cases"]["c1"], "background_abs_rgb_err": 25.0},
            "c2": {**good["cases"]["c2"], "background_abs_rgb_err": 26.0},
        }
    }
    res_good = gate.evaluate_gate(parent, good, policy)
    assert res_good["recommendation"] == "promote"
    assert res_good["violations"] == []

    res_bad = gate.evaluate_gate(parent, bad_bg, policy)
    assert res_bad["recommendation"] == "rollback"
    assert [v["metric"] for v in res_bad["violations"]] == ["background_abs_rgb_err"]

    ci1 = gate.paired_bootstrap_ci([0.01, 0.03, 0.05, 0.04], samples=400, seed=7)
    ci2 = gate.paired_bootstrap_ci([0.01, 0.03, 0.05, 0.04], samples=400, seed=7)
    assert ci1 == ci2


def test_validate_candidate_passes_real_harness_and_catches_leaks(tmp_path: Path) -> None:
    validator = _load_tool("validate_candidate")
    literals, regexes = validator.load_forbidden_patterns(EXAMPLE_DIR / "forbidden_references.yaml")
    findings = validator.validate_targets(
        [REPO_ROOT / "harness" / "src", REPO_ROOT / "harness" / "prompts", REPO_ROOT / "harness" / "configs"],
        literals=literals,
        regexes=regexes,
        require_functions={"loop.py": ["run_episode"], "check.py": ["run_check4d"]},
    )
    assert findings == []

    leaky = tmp_path / "bad_candidate.py"
    leaky.write_text("x = '0004_brick_fall_1'\n", encoding="utf-8")
    bad_findings = validator.validate_targets([leaky], literals=literals, regexes=regexes)
    assert any(item["kind"] == "forbidden_regex" for item in bad_findings)


def test_mvoik4d_example_ledger_and_short_reports() -> None:
    lines = [ln for ln in (EXAMPLE_DIR / "evolution_summary.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    assert len(rows) == 10
    seen: set[str] = set()
    for row in rows:
        assert row["id"] not in seen
        seen.add(row["id"])
        assert row["status"] in {"baseline", "promote", "rollback", "distill", "prune"}
        assert row.get("cohort")
        report_path = EXAMPLE_DIR / row["report"]
        assert report_path.is_file(), f"Missing {report_path}"
        assert len(report_path.read_text(encoding="utf-8").splitlines()) <= 30, f"{report_path} exceeds 30 lines"
        if row["trace"] is not None:
            trace_path = EXAMPLE_DIR / row["trace"]
            assert trace_path.is_file(), f"Missing {trace_path}"
            json.loads(trace_path.read_text(encoding="utf-8"))
    for row in rows:
        if row["parent"] is not None:
            assert row["parent"] in seen
    assert {"baseline", "promote", "rollback", "distill", "prune"} <= {r["status"] for r in rows}
