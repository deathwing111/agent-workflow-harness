#!/usr/bin/env python3
"""Deterministic batch evaluation script invoked by the batch-image-eval Skill.

Input: JSON array of {"case_id": str, "scores": {metric_name: float}, "threshold"?: float}
Output: JSON summary to stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate_manifest(cases: list[dict], default_threshold: float = 0.75) -> dict:
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest must be a non-empty JSON array")

    passed = 0
    all_means: list[float] = []
    failed_ids: list[str] = []
    metric_totals: dict[str, float] = {}
    metric_counts: dict[str, int] = {}

    for idx, case in enumerate(cases):
        case_id = str(case.get("case_id", f"case-{idx}"))
        scores = case.get("scores", {})
        if not scores or not all(isinstance(v, (int, float)) for v in scores.values()):
            raise ValueError(f"case {case_id} has invalid metric scores")
        for key, value in scores.items():
            metric_totals[key] = metric_totals.get(key, 0.0) + float(value)
            metric_counts[key] = metric_counts.get(key, 0) + 1
        mean_score = sum(float(v) for v in scores.values()) / len(scores)
        threshold = float(case.get("threshold", default_threshold))
        all_means.append(mean_score)
        if mean_score >= threshold and min(float(v) for v in scores.values()) >= 0.5:
            passed += 1
        else:
            failed_ids.append(case_id)

    total = len(cases)
    return {
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4),
        "mean_score": round(sum(all_means) / total, 4),
        "failed_case_ids": failed_ids,
        "dimension_averages": {
            k: round(metric_totals[k] / metric_counts[k], 4) for k in sorted(metric_totals)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a batch image test manifest")
    parser.add_argument("--manifest", required=True, help="Path to JSON manifest file")
    args = parser.parse_args()
    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    print(json.dumps(evaluate_manifest(data), ensure_ascii=False))


if __name__ == "__main__":
    main()
