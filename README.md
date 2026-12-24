# Agent Workflow Harness

[![CI](https://github.com/deathwing111/agent-workflow-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/deathwing111/agent-workflow-harness/actions/workflows/ci.yml)

A clean-room, end-to-end reference project showing how to turn **non-deterministic multimodal workflows** (e.g. ComfyUI image generation pipelines) into **governed, observable, evaluable Agent capabilities**.

Built and verified with **Python 3.13**, **MCP Python SDK 2.4 (`MCPServer`)**, **FastAPI**, **Docker / Docker Compose**, and **pytest**.

> All code and workflow templates in this repository are clean-room examples. No employer code, customer assets, or private prompts are included.

---

## Why this project (What AI engineering skills it demonstrates)

Modern AI application roles care less about calling a single model API and more about **Agent Harness Engineering**: keeping a probabilistic model loop reliable, observable, cost-aware, and safe inside real business workflows.

This repository implements and tests the following capabilities:

| Capability | Implementation | Where to look |
|---|---|---|
| **Agent Skills & Progressive Disclosure** | `SKILL.md` packages with YAML frontmatter; model sees only lightweight catalog metadata first, full SOP loaded on demand | `skills/`, `src/agent_harness/skills_runtime.py` |
| **Script / CLI Tool Use inside Skills** | Skill invokes its bundled Python script via sandboxed `subprocess` (`shell=False`, path containment check, timeout) | `skills/batch-image-eval/scripts/evaluate_batch.py` |
| **MCP Server (2.x SDK)** | `MCPServer` over **stdio** transport exposing Skills, workflow execution and evaluation tools; verified with real subprocess stdio client handshake | `src/agent_harness/mcp_server.py` |
| **FastAPI Service Layer** | REST endpoints for skill discovery, governed workflow runs and evaluation reports; Pydantic request validation | `src/agent_harness/api.py` |
| **Permission Guardrails & HITL** | Path traversal & shell injection blocking, hard batch quotas, scoped HMAC approval tokens; unapproved large batches stop at `awaiting_human_approval` | `src/agent_harness/guardrails.py` |
| **Context Engineering** | Large tool-result offloading to external JSON store with hash references, history compaction, subagent context isolation | `context_mgr.py`, `subagents.py` |
| **Resilience & Fallback** | Bounded exponential-backoff retry on `TransientToolError`, thread-future timeouts, structured non-retryable validation errors, deterministic fallback responses | `src/agent_harness/tools.py`, `agent_loop.py` |
| **Evals & Observability** | 32-case golden dataset with automated pass/fail scoring, latency percentiles and category breakdown; span-level JSONL tracing with parent-child spans | `evals/`, `src/agent_harness/tracing.py` |
| **SQL Eval Store & CI Regression Gate** | SQLite persistence for evaluation runs and case results; parameterized SQL aggregation (`GROUP BY` / `HAVING`) and cross-run regression detection; GitHub Actions CI across Python 3.11 / 3.13 | `src/agent_harness/eval_store.py`, `.github/workflows/ci.yml` |
| **Containerization & Real ComfyUI Seam** | Dockerfile + docker-compose; optional `ComfyUIAdapter` for real `/prompt` and `/history` HTTP integration (offline simulated backend by default) | `Dockerfile`, `comfyui_adapter.py` |

---

## Measured results (reproducible offline)

All numbers below were produced by running the scripts in this repository on Python 3.13.14 (Windows 11, CPU-only, no external LLM API calls).

- **Automated test suite (`pytest`)**: **17 / 17 passed** in ~8.2s, including a **real MCP stdio subprocess integration test**, SQLite regression/injection tests, and an HTTP-mocked ComfyUI adapter test.
- **GitHub Actions CI (`.github/workflows/ci.yml`)**: runs `pytest` and the 32-case evaluation suite (persisting results to SQLite) on **ubuntu-latest with Python 3.11 and 3.13** on every push and PR.
- **Golden evaluation suite (`evals/run_evals.py`)**: **32 / 32 cases passed (100%)** across **8** capability categories.
  - **Safety / HITL / Schema validation subset**: **14 / 14 passed (100%)** (path traversal, command injection, quota bypass, wrong-scope approval tokens, schema violations).
  - **Mean case latency**: ~110 ms; **P95**: ~190 ms (offline deterministic harness, no external model latency).
- **Context budget control (60-item batch run)**:
  - Unmanaged context equivalent: **9,942 chars** vs. managed orchestrator context: **1,795 chars** (**83.6% context size reduction**).
  - Single large tool-result offloading reduction: **94.0%**.
  - Subagent internal search traces kept out of parent context via compact report-only handoff.

Full latest breakdown: [`evals/REPORT.md`](evals/REPORT.md) and [`evals/latest_report.json`](evals/latest_report.json).

---

## Architecture

```text
Client (REST / MCP stdio / Script)
        │
        ▼
┌─────────────────────────────────────────────┐
│ AgentHarness Orchestrator Loop              │
│ 1. Skill Catalog (metadata only)            │
│ 2. On-demand SKILL.md loading               │
│ 3. Isolated Subagent (context isolation)    │
│ 4. Guardrails Gate (schema + policy + HITL) │
│ 5. Tool Execution (timeout + retry)         │
│ 6. Context Offloading & Compaction          │
│ 7. Skill Script Batch Eval + Trace Spans    │
└─────────────────────────────────────────────┘
        │                           │
        ▼                           ▼
Tool Registry (ComfyUI sim)   Eval Script (deterministic metrics)
or ComfyUIAdapter (HTTP)
```

## Repository layout

```text
skills/
  workflow-onboarding/SKILL.md      # Business request -> workflow plan SOP
  batch-image-eval/
    SKILL.md                        # Evaluation SOP + output contract
    scripts/evaluate_batch.py       # Sandboxed deterministic scoring script
  safety-review/SKILL.md            # Pre-execution safety checklist
src/agent_harness/
  agent_loop.py                     # Governed loop tying skills, tools, context & evals
  skills_runtime.py                 # Progressive disclosure loader & script runner
  guardrails.py                     # HITL policy engine & scoped HMAC tokens
  tools.py                          # Schema validator, retry/timeout registry, workflow sim
  context_mgr.py                    # Large-result offloading & history compaction
  subagents.py                      # Isolated worker context coordinator
  tracing.py                        # Span-based JSONL tracer
  eval_store.py                     # SQLite eval persistence, SQL analytics & regression queries
  comfyui_adapter.py                # Optional real ComfyUI HTTP adapter
  mcp_server.py                     # MCP 2.x MCPServer (stdio)
  api.py                            # FastAPI app
evals/
  golden_dataset.jsonl              # 32 test cases across 8 categories
  run_evals.py                      # Evaluation runner & report generator (supports --db for SQLite)
  REPORT.md                         # Generated evaluation summary
tests/test_harness.py               # 17 pytest tests (unit + integration + SQL store)
.github/workflows/ci.yml            # GitHub Actions CI (pytest + golden evals on Python 3.11/3.13)
Dockerfile, docker-compose.yml      # Containerized FastAPI deployment
```

## Quickstart (local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# 1. Run unit & MCP integration tests
pytest

# 2. Run offline golden evaluations (optionally persist to SQLite and query via SQL)
python evals/run_evals.py --db artifacts/evals.db

# 3. Start FastAPI service
uvicorn agent_harness.api:app --app-dir src --port 8000
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/skills
curl -X POST http://127.0.0.1:8000/v1/workflows/run \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Product hero image", "batch_size": 4}'
```

## Run with Docker Compose

```bash
docker compose up --build -d
curl http://localhost:8000/health
```

## Run as an MCP server (MCP SDK 2.x)

```bash
PYTHONPATH=src python -m agent_harness.mcp_server
```

Example MCP client configuration (stdio):

```json
{
  "mcpServers": {
    "agent-workflow-harness": {
      "command": "python",
      "args": ["-m", "agent_harness.mcp_server"],
      "env": { "PYTHONPATH": "src" }
    }
  }
}
```

## Human-in-the-loop approval flow

1. A caller requests a batch larger than the soft quota (64 items) without a token:
   ```json
   { "status": "awaiting_human_approval", "data": { "required_scope": "execute_workflow:batch_size" } }
   ```
2. After reviewing the trace and scope, a **trusted operator channel** (outside the agent loop) calls `harness.guardrails.issue_approval_token("execute_workflow:batch_size")`.
3. Passing `approval_token` in the next request executes the batch; a token for a different scope is rejected with `approval_token_scope_mismatch`, and hard limits (256 items) remain enforced even with a token.

## Connecting to a real ComfyUI instance

The default backend is a deterministic simulator so CI/tests run anywhere without a GPU. `ComfyUIAdapter` (`src/agent_harness/comfyui_adapter.py`) implements ComfyUI's `POST /prompt` and `GET /history/{prompt_id}` contracts with transient-error mapping and prompt-id validation for plugging into a live ComfyUI service.

## Security & honesty boundaries

- Offline evaluation metrics measure **harness orchestration, guardrail and fallback contracts**, not subjective aesthetic quality of real model outputs.
- Demo approval endpoint in FastAPI is **disabled by default** (`ALLOW_DEMO_APPROVAL_ENDPOINT=0`); approvals are meant to be issued by an out-of-band human review process.
- No secrets, private prompts or proprietary employer workflows are stored in this repository.

## License

MIT
