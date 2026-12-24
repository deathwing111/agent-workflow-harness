from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class TraceRecorder:
    """Lightweight span-based tracer recording latency, outcomes and token estimates."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.spans: list[dict[str, Any]] = []
        self._depth_stack: list[str] = []

    @contextmanager
    def span(self, name: str, kind: str = "tool", attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        parent_id = self._depth_stack[-1] if self._depth_stack else None
        span_id = uuid.uuid4().hex[:8]
        self._depth_stack.append(span_id)
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "span_id": span_id,
            "parent_id": parent_id,
            "trace_id": self.trace_id,
            "name": name,
            "kind": kind,
            "attributes": dict(attributes or {}),
        }
        try:
            yield record
            record["status"] = record.get("status", "ok")
        except Exception as exc:
            record["status"] = "error"
            record["error_class"] = type(exc).__name__
            raise
        finally:
            self._depth_stack.pop()
            record["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            self.spans.append(record)

    def summary(self) -> dict[str, Any]:
        latencies = [s["latency_ms"] for s in self.spans]
        retries = sum(int(s["attributes"].get("retries", 0)) for s in self.spans)
        policy_denies = sum(1 for s in self.spans if s["attributes"].get("decision") == "deny")
        return {
            "trace_id": self.trace_id,
            "span_count": len(self.spans),
            "tool_calls": sum(1 for s in self.spans if s["kind"] == "tool"),
            "subagent_spans": sum(1 for s in self.spans if s["kind"] == "subagent"),
            "errors": sum(1 for s in self.spans if s["status"] == "error"),
            "retries": retries,
            "policy_denies": policy_denies,
            "total_span_latency_ms": round(sum(latencies), 2),
        }

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for span in self.spans:
                f.write(json.dumps(span, ensure_ascii=False) + "\n")
