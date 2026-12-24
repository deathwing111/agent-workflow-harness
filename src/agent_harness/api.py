from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent_loop import AgentHarness

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class WorkflowRunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    category: str = Field(default="text2img", pattern="^(text2img|img2img|upscale|background|lora-style|batch)$")
    batch_size: int = Field(default=1, ge=1, le=256)
    use_lora: bool = False
    approval_token: str | None = None


class ApprovalRequest(BaseModel):
    scope: str = Field(min_length=1, max_length=200)


def create_app(workspace_dir: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="Agent Workflow Harness API", version="0.1.0")
    ws = Path(workspace_dir) if workspace_dir else Path(os.environ.get("HARNESS_WORKSPACE", str(PROJECT_ROOT / "artifacts")))
    app.state.harness = AgentHarness(root_dir=ws, skills_dir=PROJECT_ROOT / "skills")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "agent-workflow-harness", "version": "0.1.0"}

    @app.get("/v1/skills")
    def skills_catalog() -> dict[str, Any]:
        h: AgentHarness = app.state.harness
        return {"skills": h.skills.catalog(), "catalog_chars": h.skills.catalog_context_size()}

    @app.get("/v1/skills/{skill_name}")
    def load_skill(skill_name: str) -> dict[str, Any]:
        h: AgentHarness = app.state.harness
        try:
            pkg = h.skills.load(skill_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"name": pkg.name, "instructions": pkg.body, "scripts": pkg.scripts}

    @app.post("/v1/workflows/run")
    def run_workflow(req: WorkflowRunRequest) -> dict[str, Any]:
        h: AgentHarness = app.state.harness
        return h.run_task(
            prompt=req.prompt,
            category=req.category,
            batch_size=req.batch_size,
            use_lora=req.use_lora,
            approval_token=req.approval_token,
        )

    @app.get("/v1/evals/latest")
    def latest_evals() -> dict[str, Any]:
        path = PROJECT_ROOT / "evals" / "latest_report.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Evaluation report not generated yet")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/v1/demo/approvals")
    def issue_demo_approval(req: ApprovalRequest) -> dict[str, Any]:
        if os.environ.get("ALLOW_DEMO_APPROVAL_ENDPOINT", "0") != "1":
            raise HTTPException(status_code=403, detail="Demo approval endpoint is disabled (HITL approvals must be issued out-of-band)")
        h: AgentHarness = app.state.harness
        return {"approval_token": h.guardrails.issue_approval_token(req.scope), "scope": req.scope}

    return app


app = create_app()
