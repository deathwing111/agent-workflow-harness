from __future__ import annotations

from typing import Any, Callable

from .tracing import TraceRecorder


class SubagentCoordinator:
    """Runs workers in isolated message histories and returns only compact reports."""

    def __init__(self, trace: TraceRecorder) -> None:
        self.trace = trace
        self.internal_chars_kept_out = 0
        self.subagent_runs = 0

    def run_isolated(
        self,
        role: str,
        worker: Callable[[list[dict[str, str]], TraceRecorder], dict[str, Any]],
    ) -> dict[str, Any]:
        local_history: list[dict[str, str]] = [{"role": "system", "content": f"You are the {role} subagent."}]
        with self.trace.span(f"subagent:{role}", kind="subagent", attributes={"role": role}) as span:
            report = worker(local_history, self.trace)
            internal_chars = sum(len(m.get("content", "")) for m in local_history)
            self.internal_chars_kept_out += internal_chars
            self.subagent_runs += 1
            span["attributes"]["internal_chars_isolated"] = internal_chars
            span["attributes"]["report_chars"] = len(str(report))
            return report
