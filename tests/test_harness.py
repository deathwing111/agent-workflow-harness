from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_harness.agent_loop import AgentHarness
from agent_harness.context_mgr import ContextManager
from agent_harness.skills_runtime import SkillRegistry
from agent_harness.subagents import SubagentCoordinator
from agent_harness.tools import ToolSpec, ToolRegistry
from agent_harness.tracing import TraceRecorder
from agent_harness.api import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def harness(tmp_path: Path) -> AgentHarness:
    return AgentHarness(root_dir=tmp_path / "ws", skills_dir=ROOT / "skills")


def test_progressive_disclosure_catalog_smaller_than_bodies(harness: AgentHarness) -> None:
    catalog_chars = harness.skills.catalog_context_size()
    full_chars = sum(len(harness.skills.load(n).body) for n, _ in harness.skills._catalog.items())
    assert catalog_chars < full_chars
    fresh = SkillRegistry(ROOT / "skills")
    assert fresh.loaded_skill_count() == 0


def test_skill_script_runs_and_respects_directory_sandbox(harness: AgentHarness) -> None:
    with pytest.raises(PermissionError):
        harness.skills.run_skill_script("batch-image-eval", "../workflow-onboarding/SKILL.md", [])
    out = harness.run_task("run evaluation skill")
    ev = out["data"]["evaluation"]
    assert out["status"] == "completed"
    assert ev["cases"] == 1 and 0.0 <= ev["pass_rate"] <= 1.0 and "dimension_averages" in ev


def test_context_offloading_and_readback(tmp_path: Path) -> None:
    cm = ContextManager(tmp_path / "store", threshold_chars=200)
    payload = {"items": [{"idx": i, "value": "x" * 30} for i in range(20)]}
    compact, meta = cm.offload_if_large(payload)
    assert meta["offloaded"] is True and meta["reduction_ratio"] > 0.5
    assert cm.read_artifact(compact["artifact_ref"]) == payload
    with pytest.raises(PermissionError):
        cm.read_artifact("../secret.json")


def test_history_compaction_keeps_recent_turns() -> None:
    msgs = [{"role": "user", "content": f"turn {i} " + "a" * 300} for i in range(20)]
    compacted, ratio = ContextManager.compact_history(msgs, keep_last=4)
    assert ratio > 0.7
    assert compacted[-1]["content"] == msgs[-1]["content"]
    assert compacted[0]["role"] == "system"


def test_validation_failure_does_not_invoke_handler(harness: AgentHarness) -> None:
    before = harness.tools.specs["plan_workflow"].call_count
    res = harness.run_task("bad enum", tool_overrides={"plan_workflow": {"category": "not-a-category"}})
    assert res["status"] == "validation_failed"
    assert harness.tools.specs["plan_workflow"].call_count == before


def test_guardrail_blocks_hard_limit_even_with_token(harness: AgentHarness) -> None:
    tok = harness.guardrails.issue_approval_token("execute_workflow:batch_size")
    assert harness.guardrails.check("execute_workflow", {"batch_size": 999}, tok)["decision"] == "deny"


def test_hitl_flow_await_then_complete_with_scoped_token(harness: AgentHarness) -> None:
    r1 = harness.run_task("large batch", batch_size=100)
    assert r1["status"] == "awaiting_human_approval"
    scope = r1["data"]["required_scope"]
    tok = harness.guardrails.issue_approval_token(scope)
    r2 = harness.run_task("large batch", batch_size=100, approval_token=tok)
    assert r2["status"] == "completed"


def test_timeout_enforced_and_fast_fallback(harness: AgentHarness) -> None:
    t0 = __import__("time").perf_counter()
    res = harness.run_task("timeout", tool_overrides={"execute_workflow": {"simulate_timeout": True}, "execution_timeout_s": 0.2})
    elapsed = __import__("time").perf_counter() - t0
    assert res["status"] == "degraded_fallback" and res["data"]["error_class"] == "timeout"
    assert elapsed < 2.5


def test_retry_non_transient_not_retried(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path)
    count = {"n": 0}

    def boom(args: dict) -> dict:
        count["n"] += 1
        raise RuntimeError("fatal non-transient bug")

    reg.register(ToolSpec(name="boom", description="", schema={"properties": {}}, handler=boom))
    res = reg.call("boom", {}, max_retries=3)
    assert res["ok"] is False and res["error_class"] == "execution_error" and count["n"] == 1


def test_subagent_keeps_internal_noise_out() -> None:
    tr = TraceRecorder()
    coord = SubagentCoordinator(tr)

    def worker(local_history: list[dict[str, str]], _: TraceRecorder) -> dict:
        local_history.append({"role": "tool", "content": "x" * 5000})
        return {"verdict": "ok"}

    report = coord.run_isolated("researcher", worker)
    assert report == {"verdict": "ok"}
    assert coord.internal_chars_kept_out >= 5000


def test_fastapi_endpoints(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "apiws")
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    cat = client.get("/v1/skills").json()
    assert len(cat["skills"]) == 3 and cat["catalog_chars"] > 0
    r = client.post("/v1/workflows/run", json={"prompt": "api test", "batch_size": 2})
    assert r.status_code == 200 and r.json()["status"] == "completed"
    # Demo approval endpoint must stay closed by default.
    r403 = client.post("/v1/demo/approvals", json={"scope": "execute_workflow:batch_size"})
    assert r403.status_code == 403
    r404 = client.get("/v1/skills/does-not-exist")
    assert r404.status_code == 404


def test_comfyui_adapter_mock_transport() -> None:
    import httpx
    from agent_harness.comfyui_adapter import ComfyUIAdapter

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/prompt":
            body = json.loads(request.content.decode())
            assert "prompt" in body and "node1" in body["prompt"]
            return httpx.Response(200, json={"prompt_id": "abc-123"})
        if request.url.path == "/history/abc-123":
            return httpx.Response(200, json={"abc-123": {"status": {"completed": True}}})
        return httpx.Response(404)

    adapter = ComfyUIAdapter("http://127.0.0.1:8188", transport=httpx.MockTransport(handler))
    pid = adapter.submit_prompt({"node1": {"class_type": "KSampler"}})
    assert pid == "abc-123"
    assert adapter.fetch_history(pid)["status"]["completed"] is True
    with pytest.raises(ValueError):
        adapter.fetch_history("../../etc/passwd")


def test_mcp_server_direct_tools() -> None:
    from agent_harness.mcp_server import server

    async def _run() -> None:
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert {"list_agent_skills", "load_skill_instructions", "run_governed_workflow"} <= names
        res = await server.call_tool("run_governed_workflow", {"prompt": "mcp direct", "batch_size": 2})
        assert not res.is_error
        payload = res.structured_content or json.loads(res.content[0].text)
        if "result" in payload and "status" not in payload:
            payload = payload["result"]
        assert payload["status"] == "completed"

    asyncio.run(_run())


def test_mcp_server_real_stdio_handshake(tmp_path: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["HARNESS_WORKSPACE"] = str(tmp_path / "mcp_ws")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agent_harness.mcp_server"],
        env=env,
        cwd=str(ROOT),
    )

    async def _client() -> None:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init = await session.initialize()
                assert init.server_info.name == "agent-workflow-harness"
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert "list_agent_skills" in names and "run_governed_workflow" in names
                cat_res = await session.call_tool("list_agent_skills", {})
                assert not cat_res.is_error
                run_res = await session.call_tool("run_governed_workflow", {"prompt": "stdio e2e", "batch_size": 2})
                assert not run_res.is_error
                text = run_res.content[0].text
                assert "completed" in text

    asyncio.run(_client())


def _sample_report(passed_cases: int = 2, total_cases: int = 2) -> dict:
    return {
        "suite_name": "unit-sql-suite",
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "pass_rate": passed_cases / total_cases,
        "mean_latency_ms": 10.0,
        "p95_latency_ms": 15.0,
    }


def test_eval_store_sql_aggregation_and_regression_detection(tmp_path: Path) -> None:
    from agent_harness.eval_store import EvalResultStore

    store = EvalResultStore(tmp_path / "runs.db")
    store.record_run(_sample_report(), [
        {"id": "c1", "category": "safety", "passed": True, "latency_ms": 8.0},
        {"id": "c2", "category": "routing", "passed": True, "latency_ms": 12.0},
    ])
    run2 = store.record_run(_sample_report(passed_cases=1), [
        {"id": "c1", "category": "safety", "passed": False, "latency_ms": 9.0},
        {"id": "c2", "category": "routing", "passed": True, "latency_ms": 14.0},
    ])
    latest = store.latest_run("unit-sql-suite")
    assert latest is not None and latest["id"] == run2 and latest["passed_cases"] == 1
    cats = {row["category"]: row for row in store.category_pass_rates("unit-sql-suite")}
    assert cats["routing"]["pass_rate"] == 1.0 and cats["safety"]["pass_rate"] == 0.5
    assert store.category_pass_rates("unit-sql-suite", min_avg_pass_rate=0.9) == [cats["routing"]]
    assert store.find_regressions("unit-sql-suite") == ["c1"]


def test_eval_store_sql_queries_are_parameterized_against_injection(tmp_path: Path) -> None:
    from agent_harness.eval_store import EvalResultStore

    store = EvalResultStore(tmp_path / "sec.db")
    store.record_run(_sample_report(), [{"id": "c1", "category": "safety", "passed": True, "latency_ms": 8.0}])
    assert store.latest_run("unit-sql-suite' OR '1'='1") is None
    assert store.category_pass_rates("unit-sql-suite' OR '1'='1") == []
    assert store.find_regressions("unit-sql-suite' OR '1'='1") == []
    assert store.latest_run("unit-sql-suite") is not None


def test_run_evals_cli_persists_to_sqlite(tmp_path: Path) -> None:
    import subprocess

    from agent_harness.eval_store import EvalResultStore

    db = tmp_path / "cli_evals.db"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "evals" / "run_evals.py"), "--db", str(db)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    store = EvalResultStore(db)
    latest = store.latest_run("agent-harness-governance-golden-evals")
    assert latest is not None and latest["total_cases"] == 32 and latest["pass_rate"] == 1.0
    cats = store.category_pass_rates("agent-harness-governance-golden-evals")
    assert len(cats) == 8 and all(row["pass_rate"] == 1.0 for row in cats)
