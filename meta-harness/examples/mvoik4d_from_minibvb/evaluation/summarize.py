"""Recompute the Core-20 replay table from per-view judge scores (Python standard library)."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read_scores(path):
    scores = defaultdict(dict)
    paired_seeds = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["scene"], int(row["round"]), int(row["view"])
            method = row["method"]
            scene, run, _ = key
            seed = int(row["seed"])
            if paired_seeds.setdefault((scene, run), seed) != seed:
                raise ValueError(f"Unmatched judge seeds for {scene}, round {run}")
            values = int(row["relation"]), int(row["deform"])
            if key in scores[method] or any(value < 0 or value > 10 for value in values):
                raise ValueError(f"Invalid or duplicate score for {method}, {key}")
            scores[method][key] = values

    scenes = set(json.loads(path.with_name("core20.json").read_text(encoding="utf-8")))
    expected = {(scene, run, view) for scene in scenes for run in range(1, 4) for view in range(4)}
    methods = {"mini_bvb", "aha_3d", "frozen_v2", "gated_replay"}
    if set(scores) != methods or len(scenes) != 20 or any(set(scores[m]) != expected for m in methods):
        raise ValueError("Expected four methods on the same 20 scenes, three rounds and four views")
    for scene in scenes:
        if len({paired_seeds[scene, run] for run in range(1, 4)}) != 3:
            raise ValueError(f"Repeated judge seed across rounds for {scene}")
    return scores, sorted(scenes)


def main():
    scores, scenes = read_scores(Path(__file__).with_name("judge_scores.csv"))
    for method, rows in scores.items():
        columns = []
        for metric in range(2):
            rounds = [mean(rows[scene, run, view][metric] for scene in scenes for view in range(4))
                      for run in range(1, 4)]
            columns.append(f"{mean(rounds):.2f} ± {stdev(rounds):.2f}")
        print(f"{method:14}  {columns[0]}  {columns[1]}")

    for metric, label in enumerate(("Relation", "Deform")):
        changes = [
            mean(scores["gated_replay"][scene, run, view][metric] - scores["frozen_v2"][scene, run, view][metric]
                 for run in range(1, 4) for view in range(4))
            for scene in scenes
        ]
        print(f"{label}: {mean(changes):+.4f}, "
              f"{sum(x > 0 for x in changes)} improved / {changes.count(0)} tied / "
              f"{sum(x < 0 for x in changes)} regressed")


if __name__ == "__main__":
    main()
