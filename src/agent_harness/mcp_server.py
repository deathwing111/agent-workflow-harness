"""MCP 2.x server exposing governed workflow tools and progressive-disclosure Skills."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .agent_loop import AgentHarness

PROJECT_ROOT = Path(__file__).resolve().parents[2]

server = MCPServer(
    name="agent-workflow-harness",
    version="0.1.0",
    instructions="Governed Agent Skills and multimodal workflow execution tools with HITL guardrails.",
)

_harness: AgentHarness | None = None


def get_harness() -> AgentHarness:
    global _harness
    if _harness is None:
        ws = Path(os.environ.get("HARNESS_WORKSPACE", str(PROJECT_ROOT / "artifacts")))
        _harness = AgentHarness(root_dir=ws, skills_dir=PROJECT_ROOT / "skills")
    return _harness


@server.tool(structured_output=True)
def list_agent_skills() -> dict[str, Any]:
    """Return lightweight Skill catalog metadata (progressive disclosure: bodies not loaded)."""
    h = get_harness()
    return {"skills": h.skills.catalog(), "catalog_chars": h.skills.catalog_context_size()}


@server.tool(structured_output=True)
def load_skill_instructions(skill_name: str) -> dict[str, Any]:
    """Load full SKILL.md instructions and script list on demand for a specific skill."""
    h = get_harness()
    pkg = h.skills.load(skill_name)
    return {"name": pkg.name, "instructions": pkg.body, "scripts": pkg.scripts}


@server.tool(structured_output=True)
def run_governed_workflow(
    prompt: str,
    category: str = "text2img",
    batch_size: int = 1,
    use_lora: bool = False,
    approval_token: str = "",
) -> dict[str, Any]:
    """Run a multimodal workflow through the governed harness (guardrails, evals and tracing)."""
    h = get_harness()
    return h.run_task(
        prompt=prompt,
        category=category,
        batch_size=batch_size,
        use_lora=use_lora,
        approval_token=approval_token or None,
    )


@server.tool(structured_output=True)
def get_latest_eval_report() -> dict[str, Any]:
    """Read the latest offline evaluation report produced by run_evals.py."""
    report_path = PROJECT_ROOT / "evals" / "latest_report.json"
    if not report_path.exists():
        return {"available": False, "message": "Run python evals/run_evals.py first"}
    return {"available": True, "report": json.loads(report_path.read_text(encoding="utf-8"))}


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
