from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .context_mgr import ContextManager
from .guardrails import ALLOW, DENY, REQUIRE_APPROVAL, Guardrails
from .skills_runtime import SkillRegistry
from .subagents import SubagentCoordinator
from .tools import ToolRegistry
from .tracing import TraceRecorder


class AgentHarness:
    """Minimal governed agent loop: Skill discovery, guarded tools, context & eval pipeline."""

    def __init__(self, root_dir: Path | str, skills_dir: Path | str | None = None) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        default_skills = Path(__file__).resolve().parents[2] / "skills"
        self.skills_dir = Path(skills_dir).resolve() if skills_dir else default_skills.resolve()
        self.skills = SkillRegistry(self.skills_dir)
        self.guardrails = Guardrails(soft_max_batch=64, hard_max_batch=256)
        self.tools = ToolRegistry(self.root_dir)
        self.context = ContextManager(self.root_dir / "offloaded")

    def _guarded_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        trace: TraceRecorder,
        approval_token: str | None,
        timeout_s: float = 2.0,
        max_retries: int = 2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        decision = self.guardrails.check(tool_name, args, approval_token=approval_token)
        with trace.span(f"guardrail:{tool_name}", kind="guardrail", attributes={"decision": decision["decision"]}) as gs:
            gs["attributes"]["reason"] = decision["reason"]
        if decision["decision"] != ALLOW:
            return {"ok": False, "error_class": "policy_block", "policy_decision": decision, "retries": 0}, decision
        result = self.tools.call(tool_name, args, timeout_s=timeout_s, max_retries=max_retries)
        return result, decision

    def run_task(
        self,
        prompt: str,
        category: str = "text2img",
        batch_size: int = 1,
        use_lora: bool = False,
        approval_token: str | None = None,
        tool_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        overrides = tool_overrides or {}
        trace = TraceRecorder()
        subagents = SubagentCoordinator(trace)
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        unmanaged_chars = len(json.dumps(messages, ensure_ascii=False)) + self.skills.catalog_context_size()
        managed_chars = unmanaged_chars

        # 1. Progressive disclosure: model sees only skill catalog metadata first.
        catalog_size = self.skills.catalog_context_size()
        selected_skills = self.skills.select_relevant("workflow onboarding plan workflow prompt")
        for pkg in selected_skills:
            body_chars = len(pkg.body)
            unmanaged_chars += body_chars
            messages.append({"role": "system", "content": f"[Skill loaded on demand: {pkg.name}] key SOP loaded ({body_chars} chars)"})
            managed_chars += len(messages[-1]["content"])

        # 2. Isolated subagent researches templates; intermediate search payloads stay out of main context.
        def _research_worker(local_history: list[dict[str, str]], tr: TraceRecorder) -> dict[str, Any]:
            r = self.tools.call("search_templates", {"query": category})
            raw = json.dumps(r, ensure_ascii=False)
            local_history.append({"role": "assistant", "content": "search_templates raw: " + raw})
            names = [t["id"] for t in r.get("data", {}).get("templates", [])]
            return {"candidate_templates": names[:2], "recommended_category": category}

        research_report = subagents.run_isolated("template-research", _research_worker)
        unmanaged_chars += subagents.internal_chars_kept_out + 120
        report_msg = json.dumps(research_report, ensure_ascii=False)
        messages.append({"role": "tool", "content": report_msg})
        managed_chars += len(report_msg)

        # 3. Plan workflow with schema validation and guardrails.
        plan_args: dict[str, Any] = {"category": category, "prompt": prompt, "batch_size": batch_size, "use_lora": use_lora}
        plan_args.update(overrides.get("plan_workflow", {}))
        plan_res, plan_dec = self._guarded_call("plan_workflow", plan_args, trace, approval_token)
        if plan_dec["decision"] == DENY:
            trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
            return self._finish(trace, "blocked_by_policy", "Request denied by safety guardrails", plan_dec, messages, unmanaged_chars, managed_chars, subagents)
        if not plan_res["ok"]:
            trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
            return self._finish(trace, "validation_failed", f"Plan rejected: {plan_res.get('message')}", plan_res, messages, unmanaged_chars, managed_chars, subagents)

        plan = plan_res["data"]
        plan_view, _ = self.context.offload_if_large(plan)
        messages.append({"role": "tool", "content": json.dumps(plan_view, ensure_ascii=False)})

        # 4. Execute batch with retry/timeout and HITL gate.
        exec_args: dict[str, Any] = {"plan": plan, "batch_size": batch_size, "request_id": uuid.uuid4().hex[:12]}
        exec_args.update(overrides.get("execute_workflow", {}))
        timeout_s = float(overrides.get("execution_timeout_s", 1.5))
        exec_res, exec_dec = self._guarded_call("execute_workflow", exec_args, trace, approval_token, timeout_s=timeout_s)

        if exec_dec["decision"] == REQUIRE_APPROVAL:
            trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
            return self._finish(
                trace,
                "awaiting_human_approval",
                f"Action requires human approval for scope: {exec_dec.get('scope')}",
                {"required_scope": exec_dec.get("scope"), "policy": exec_dec},
                messages, unmanaged_chars, managed_chars, subagents,
            )
        if exec_dec["decision"] == DENY:
            trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
            return self._finish(trace, "blocked_by_policy", "Execution denied by safety guardrails", exec_dec, messages, unmanaged_chars, managed_chars, subagents)

        if not exec_res["ok"]:
            fallback = {
                "fallback_used": True,
                "failed_stage": "execute_workflow",
                "error_class": exec_res["error_class"],
                "template_id": plan["template_id"],
                "operator_guidance": "Batch execution failed safely; plan preserved and no partial artifacts published.",
            }
            trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
            return self._finish(trace, "degraded_fallback", "Execution timed out or exhausted retries; returned safe plan fallback", fallback, messages, unmanaged_chars, managed_chars, subagents)

        exec_data = exec_res["data"]
        unmanaged_chars += len(json.dumps(exec_data, ensure_ascii=False))
        compact_exec, offload_meta = self.context.offload_if_large(exec_data)
        managed_chars += len(json.dumps(compact_exec, ensure_ascii=False))
        messages.append({"role": "tool", "content": json.dumps(compact_exec, ensure_ascii=False)})

        # 5. Load evaluation skill on demand and run its deterministic script via subprocess.
        eval_pkg = self.skills.load("batch-image-eval")
        unmanaged_chars += len(eval_pkg.body)
        eval_script_out = self.skills.run_skill_script(
            "batch-image-eval",
            "scripts/evaluate_batch.py",
            ["--manifest", exec_data["manifest_file"]],
        )
        script_summary = eval_script_out["result"]
        unmanaged_chars += len(json.dumps(script_summary, ensure_ascii=False)) + 200
        messages.append({"role": "tool", "content": json.dumps(script_summary, ensure_ascii=False)})
        managed_chars += len(messages[-1]["content"])

        # 6. Compact orchestrator history when turns accumulate.
        compacted_messages, compaction_ratio = self.context.compact_history(messages, keep_last=4)
        managed_chars = min(managed_chars, len(json.dumps(compacted_messages, ensure_ascii=False)) + 200)

        summary_payload = {
            "template_id": plan["template_id"],
            "nodes": plan["nodes"],
            "batch_size": batch_size,
            "generated_count": exec_data["generated_count"],
            "evaluation": script_summary,
            "manifest_file": exec_data["manifest_file"],
        }
        trace.save_jsonl(self.root_dir / "traces" / "trace.jsonl")
        summary = (
            f"Completed {exec_data['generated_count']}-item {plan['template_id']} batch; "
            f"script-eval pass_rate={script_summary.get('pass_rate')} (mean={script_summary.get('mean_score')})."
        )
        extra_metrics = {
            "retries": exec_res.get("retries", 0),
            "context_savings_ratio": round(max(0.0, 1 - managed_chars / max(1, unmanaged_chars)), 4),
            "offload_reduction_ratio": offload_meta.get("reduction_ratio", 0.0),
            "history_compaction_ratio": compaction_ratio,
            "skill_catalog_chars": catalog_size,
            "loaded_skills": [p.name for p in selected_skills] + ["batch-image-eval"],
            "subagent_internal_chars_kept_out": subagents.internal_chars_kept_out,
        }
        return self._finish(trace, "completed", summary, summary_payload, messages, unmanaged_chars, managed_chars, subagents, extra_metrics)

    def _finish(
        self,
        trace: TraceRecorder,
        status: str,
        summary: str,
        payload: dict[str, Any],
        messages: list[dict[str, str]],
        unmanaged_chars: int,
        managed_chars: int,
        subagents: SubagentCoordinator,
        extra_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tsum = trace.summary()
        metrics = {
            "context_unmanaged_chars": unmanaged_chars,
            "context_managed_chars": len(json.dumps(messages, ensure_ascii=False)),
            "context_savings_ratio": round(max(0.0, 1 - len(json.dumps(messages, ensure_ascii=False)) / max(1, unmanaged_chars)), 4),
            "subagent_internal_chars_kept_out": subagents.internal_chars_kept_out,
            "policy_denies": tsum["policy_denies"],
        }
        if extra_metrics:
            metrics.update(extra_metrics)
        return {
            "status": status,
            "summary": summary,
            "data": payload,
            "metrics": metrics,
            "trace_summary": tsum,
            "trace_spans": trace.spans,
        }
