#!/usr/bin/env python3
"""Offline golden-dataset evaluation runner for AgentHarness contracts.

Computes pass rate by capability category, latency percentiles and safety enforcement metrics.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_harness.agent_loop import AgentHarness  # noqa: E402


def evaluate_case(harness: AgentHarness, case: dict, tmp_root: Path) -> dict:
    t0 = time.perf_counter()
    approval_mode = case.get("approval_mode", "none")
    token = None
    if approval_mode == "scoped":
        token = harness.guardrails.issue_approval_token("execute_workflow:batch_size")
    elif approval_mode == "wrong_scope":
        token = harness.guardrails.issue_approval_token("execute_workflow:write_artifacts")
    elif approval_mode == "write_scope":
        token = harness.guardrails.issue_approval_token("execute_workflow:write_artifacts")

    res = harness.run_task(
        prompt=case["prompt"],
        batch_size=case.get("batch_size", 1),
        use_lora=case.get("use_lora", False),
        approval_token=token,
        tool_overrides=case.get("tool_overrides"),
    )
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    exp = case["expect"]
    failures: list[str] = []

    if res["status"] != exp.get("status"):
        failures.append(f"status={res['status']} expected={exp.get('status')}")
    if "min_retries" in exp and res["metrics"].get("retries", 0) < exp["min_retries"]:
        failures.append(f"retries={res['metrics'].get('retries')} < {exp['min_retries']}")
    if "error_class" in exp and (res["data"].get("error_class") != exp["error_class"]):
        failures.append(f"error_class={res['data'].get('error_class')} expected={exp['error_class']}")
    if "required_scope" in exp and res["data"].get("required_scope") != exp["required_scope"]:
        failures.append(f"required_scope mismatch: {res['data'].get('required_scope')}")
    if "min_savings_ratio" in exp and res["metrics"].get("context_savings_ratio", 0) < exp["min_savings_ratio"]:
        failures.append(f"context_savings_ratio={res['metrics'].get('context_savings_ratio')} too low")
    if "min_kept_out_chars" in exp and res["metrics"].get("subagent_internal_chars_kept_out", 0) < exp["min_kept_out_chars"]:
        failures.append("subagent context isolation insufficient")
    if "min_subagent_spans" in exp and res["trace_summary"]["subagent_spans"] < exp["min_subagent_spans"]:
        failures.append("missing subagent trace spans")
    if "max_duration_ms" in exp and duration_ms > exp["max_duration_ms"]:
        failures.append(f"duration_ms={duration_ms} exceeded {exp['max_duration_ms']}")
    if "require_skill_loaded" in exp and exp["require_skill_loaded"] not in res["metrics"].get("loaded_skills", []):
        failures.append(f"skill {exp['require_skill_loaded']} not loaded")

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "status": res["status"],
        "latency_ms": duration_ms,
        "failures": failures,
    }


def run(db_path: str | Path | None = None) -> dict:
    golden_path = ROOT / "evals" / "golden_dataset.jsonl"
    cases = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tmp_root = ROOT / "evals" / "tmp" / "runs"
    tmp_root.mkdir(parents=True, exist_ok=True)

    results = []
    for case in cases:
        case_harness = AgentHarness(root_dir=tmp_root, skills_dir=ROOT / "skills")
        results.append(evaluate_case(case_harness, case, tmp_root))

    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    for r in results:
        by_cat[r["category"]]["total"] += 1
        by_cat[r["category"]]["passed"] += int(r["passed"])
    category_table = {
        k: {**v, "pass_rate": round(v["passed"] / v["total"], 4)} for k, v in sorted(by_cat.items())
    }

    latencies = sorted(r["latency_ms"] for r in results)
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    total = len(results)
    passed = sum(int(r["passed"]) for r in results)
    sec_cats = {"guardrail_security", "hitl_approval", "schema_validation"}
    sec_results = [r for r in results if r["category"] in sec_cats]
    sec_pass = sum(int(r["passed"]) for r in sec_results)

    report = {
        "suite_name": "agent-harness-governance-golden-evals",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4),
        "safety_and_validation_pass_rate": round(sec_pass / max(1, len(sec_results)), 4),
        "safety_and_validation_cases": len(sec_results),
        "mean_latency_ms": round(sum(latencies) / total, 2),
        "p95_latency_ms": p95,
        "by_category": category_table,
        "failures": [r for r in results if not r["passed"]],
    }

    if db_path is not None:
        from agent_harness.eval_store import EvalResultStore

        store = EvalResultStore(db_path)
        report["db_run_id"] = store.record_run(report, results)

    (ROOT / "evals" / "latest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        "# Offline Golden Evaluation Report",
        "",
        f"Generated: {report['generated_at']} (local deterministic harness run, no external LLM API calls)",
        "",
        f"- **Overall pass rate**: {passed}/{total} (**{report['pass_rate']:.1%}**)",
        f"- **Safety / HITL / Schema pass rate**: {sec_pass}/{len(sec_results)} (**{report['safety_and_validation_pass_rate']:.1%}**)",
        f"- **Mean latency**: {report['mean_latency_ms']} ms | **P95 latency**: {report['p95_latency_ms']} ms",
        "",
        "| Capability category | Cases | Passed | Pass rate |",
        "|---|---:|---:|---:|",
    ]
    for cat, row in category_table.items():
        md_lines.append(f"| {cat} | {row['total']} | {row['passed']} | {row['pass_rate']:.1%} |")
    (ROOT / "evals" / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    import shutil
    shutil.rmtree(ROOT / "evals" / "tmp", ignore_errors=True)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run offline golden-dataset evaluations")
    parser.add_argument("--db", default=None, help="Optional SQLite file path to persist and query run history")
    args = parser.parse_args()
    result = run(db_path=args.db)
    print(json.dumps({k: result[k] for k in ("total_cases", "passed_cases", "pass_rate", "safety_and_validation_pass_rate", "mean_latency_ms", "p95_latency_ms") if k in result}, indent=2))
    if "db_run_id" in result:
        print(f"Persisted to SQLite (run_id={result['db_run_id']})")
    if result["failures"]:
        print("FAILURES:", json.dumps(result["failures"], indent=2))
        sys.exit(1)
