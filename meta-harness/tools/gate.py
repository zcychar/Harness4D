#!/usr/bin/env python3
"""Paired non-regression hard gate with deterministic percentile bootstrap 95% CI.

Pure Python + PyYAML (zero CV, PyTorch, or Blender dependencies).

Usage:
    python meta-harness/tools/gate.py \\
        --parent parent_metrics.json \\
        --candidate candidate_metrics.json \\
        --policy meta-harness/examples/mvoik4d_from_minibvb/gate_policy.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

VALID_DIRECTIONS = ("higher", "lower")


@dataclass(frozen=True)
class HardRule:
    metric: str
    direction: str
    max_regression: float = 0.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {VALID_DIRECTIONS}, got {self.direction!r}")
        if self.max_regression < 0.0:
            raise ValueError("max_regression must be >= 0")


@dataclass(frozen=True)
class PrimaryMetric:
    metric: str
    direction: str
    weight: float = 1.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {VALID_DIRECTIONS}, got {self.direction!r}")
        if self.scale <= 0.0:
            raise ValueError("scale must be > 0")


@dataclass(frozen=True)
class GatePolicy:
    hard_rules: tuple[HardRule, ...] = ()
    primary_metrics: tuple[PrimaryMetric, ...] = ()
    min_gain: float = 0.0
    bootstrap_samples: int = 2000
    seed: int = 42
    min_paired_coverage: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_paired_coverage <= 1.0:
            raise ValueError("min_paired_coverage must be between 0 and 1")


def load_policy(path: str | Path) -> GatePolicy:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return GatePolicy(
        hard_rules=tuple(HardRule(**item) for item in (raw.get("hard_rules") or [])),
        primary_metrics=tuple(PrimaryMetric(**item) for item in (raw.get("primary_metrics") or [])),
        min_gain=float(raw.get("min_gain", 0.0)),
        bootstrap_samples=int(raw.get("bootstrap_samples", 2000)),
        seed=int(raw.get("seed", 42)),
        min_paired_coverage=float(raw.get("min_paired_coverage", 0.0)),
    )


def paired_bootstrap_ci(deltas: list[float], *, samples: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not deltas:
        return 0.0, 0.0
    if len(deltas) == 1:
        return deltas[0], deltas[0]
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]


def _numeric_map(cases: dict[str, dict[str, Any]], metric: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for cid, row in cases.items():
        val = row.get(metric)
        if not isinstance(val, bool) and val is not None:
            number = float(val)
            if math.isfinite(number):
                out[str(cid)] = number
    return out


def evaluate_gate(
    parent_record: dict[str, Any],
    candidate_record: dict[str, Any],
    policy: GatePolicy,
    *,
    expected_cases: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate paired per-case records (`{"cases": {id: {metric: float}}}`) under `policy`."""
    p_cases = parent_record.get("cases", parent_record)
    c_cases = candidate_record.get("cases", candidate_record)

    directions: dict[str, str] = {r.metric: r.direction for r in policy.hard_rules}
    for pm in policy.primary_metrics:
        directions.setdefault(pm.metric, pm.direction)

    metrics: dict[str, dict[str, Any]] = {}
    cohort = set(p_cases) | set(c_cases)
    violations: list[dict[str, Any]] = []
    if expected_cases is not None:
        if (
            not isinstance(expected_cases, list)
            or not expected_cases
            or not all(isinstance(case, str) and case.strip() for case in expected_cases)
            or len(set(expected_cases)) != len(expected_cases)
        ):
            raise ValueError("Expected a non-empty JSON list of unique scene IDs")
        unexpected = sorted(cohort.difference(expected_cases))
        if unexpected:
            violations.append({"reason": "cases outside the frozen cohort", "unexpected_cases": unexpected})
        cohort = set(expected_cases)
    total_cases = len(cohort)
    mean_deltas: dict[str, float] = {}
    for idx, (metric, direction) in enumerate(sorted(directions.items())):
        p_map = _numeric_map(p_cases, metric)
        c_map = _numeric_map(c_cases, metric)
        shared = sorted(cohort.intersection(p_map, c_map))
        if not shared:
            continue
        if len(shared) / total_cases < policy.min_paired_coverage:
            violations.append({
                "metric": metric,
                "reason": "insufficient paired coverage",
                "coverage": f"{len(shared)}/{total_cases}",
                "required_fraction": policy.min_paired_coverage,
                "unpaired_cases": sorted(cohort.difference(shared)),
            })
        p_vals = [p_map[k] for k in shared]
        c_vals = [c_map[k] for k in shared]
        deltas = [c - p for p, c in zip(p_vals, c_vals, strict=True)]
        mean_deltas[metric] = mean(deltas)
        sign = 1.0 if direction == "higher" else -1.0
        lo, hi = paired_bootstrap_ci(deltas, samples=policy.bootstrap_samples, seed=policy.seed + idx)
        metrics[metric] = {
            "paired_n": len(shared),
            "coverage": f"{len(shared)}/{total_cases}",
            "parent_mean": round(mean(p_vals), 6),
            "candidate_mean": round(mean(c_vals), 6),
            "mean_delta": round(mean_deltas[metric], 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "improved": sum(1 for d in deltas if sign * d > 1e-12),
            "regressed": sum(1 for d in deltas if sign * d < -1e-12),
            "tied": sum(1 for d in deltas if abs(d) <= 1e-12),
        }

    for rule in policy.hard_rules:
        comp = metrics.get(rule.metric)
        if comp is None:
            violations.append({"metric": rule.metric, "reason": "missing paired observations"})
            continue
        delta = mean_deltas[rule.metric]
        regression = -delta if rule.direction == "higher" else delta
        if regression > rule.max_regression + 1e-12:
            violations.append(
                {
                    "metric": rule.metric,
                    "reason": rule.description or f"regressed by {regression:.6f} (> {rule.max_regression:.6f})",
                    "mean_delta": comp["mean_delta"],
                    "max_regression": rule.max_regression,
                    "coverage": comp["coverage"],
                }
            )

    scalar_gain = 0.0
    for pm in policy.primary_metrics:
        comp = metrics.get(pm.metric)
        if comp is None:
            violations.append({"metric": pm.metric, "reason": "missing primary metric observations"})
            continue
        delta = mean_deltas[pm.metric]
        signed_delta = delta if pm.direction == "higher" else -delta
        scalar_gain += pm.weight * (signed_delta / pm.scale)

    recommendation = "promote" if (not violations and scalar_gain >= policy.min_gain) else "rollback"
    return {
        "recommendation": recommendation,
        "scalar_gain": round(scalar_gain, 6),
        "min_gain": policy.min_gain,
        "violations": violations,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate candidate vs parent paired metrics against a hard gate.")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, help="Frozen JSON list of expected case IDs")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    result = evaluate_gate(
        json.loads(args.parent.read_text(encoding="utf-8")),
        json.loads(args.candidate.read_text(encoding="utf-8")),
        load_policy(args.policy),
        expected_cases=json.loads(args.cohort.read_text(encoding="utf-8")) if args.cohort else None,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["recommendation"] == "promote" else 1


if __name__ == "__main__":
    raise SystemExit(main())
