"""Optional HTTP adapter for connecting the harness to a real ComfyUI server."""
from __future__ import annotations

import re
from typing import Any

import httpx

from .tools import TransientToolError

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class ComfyUIAdapter:
    """Minimal, schema-safe client for ComfyUI /prompt and /history endpoints."""

    def __init__(self, base_url: str, timeout_s: float = 10.0, transport: httpx.BaseTransport | None = None) -> None:
        if not base_url.startswith(("http://", "https://")) or "@" in base_url:
            raise ValueError("base_url must be a plain http(s) URL without embedded credentials")
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout_s, transport=transport)

    def submit_prompt(self, workflow_graph: dict[str, Any]) -> str:
        if not isinstance(workflow_graph, dict) or not workflow_graph:
            raise ValueError("workflow_graph must be a non-empty node graph dict")
        try:
            resp = self.client.post(f"{self.base_url}/prompt", json={"prompt": workflow_graph})
        except httpx.TimeoutException as exc:
            raise TransientToolError("ComfyUI /prompt request timed out") from exc
        if resp.status_code in (429, 502, 503, 504):
            raise TransientToolError(f"ComfyUI transient status {resp.status_code}")
        resp.raise_for_status()
        prompt_id = str(resp.json().get("prompt_id", ""))
        if not _ID_RE.match(prompt_id):
            raise ValueError("ComfyUI returned an invalid prompt_id")
        return prompt_id

    def fetch_history(self, prompt_id: str) -> dict[str, Any]:
        if not _ID_RE.match(prompt_id):
            raise ValueError("invalid prompt_id format")
        resp = self.client.get(f"{self.base_url}/history/{prompt_id}")
        resp.raise_for_status()
        data = resp.json()
        return data.get(prompt_id, {})
