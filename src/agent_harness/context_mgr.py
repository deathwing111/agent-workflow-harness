from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ContextManager:
    """Manages context budget via large tool-result offloading and history compaction."""

    def __init__(self, store_dir: Path | str, threshold_chars: int = 700) -> None:
        self.store_dir = Path(store_dir).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.threshold_chars = threshold_chars
        self.offload_count = 0

    def offload_if_large(self, payload: Any) -> tuple[Any, dict[str, Any]]:
        raw = json.dumps(payload, ensure_ascii=False)
        original_size = len(raw)
        if original_size <= self.threshold_chars:
            return payload, {"offloaded": False, "original_chars": original_size, "context_chars": original_size}
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        target = self.store_dir / f"tool-result-{digest}.json"
        target.write_text(raw, encoding="utf-8")
        self.offload_count += 1
        compact_ref = {
            "_offloaded": True,
            "artifact_ref": target.name,
            "sha256_16": digest,
            "original_chars": original_size,
            "preview": raw[:120],
            "instruction": "Full payload stored externally; load by artifact_ref only if detailed inspection is needed.",
        }
        context_size = len(json.dumps(compact_ref, ensure_ascii=False))
        return compact_ref, {
            "offloaded": True,
            "original_chars": original_size,
            "context_chars": context_size,
            "reduction_ratio": round(1 - context_size / original_size, 4),
        }

    def read_artifact(self, artifact_ref: str) -> Any:
        safe_name = Path(artifact_ref).name
        if safe_name != artifact_ref or not artifact_ref.startswith("tool-result-"):
            raise PermissionError("invalid artifact reference")
        target = (self.store_dir / safe_name).resolve()
        if not target.is_relative_to(self.store_dir):
            raise PermissionError("artifact reference escapes store directory")
        return json.loads(target.read_text(encoding="utf-8"))

    @staticmethod
    def compact_history(messages: list[dict[str, str]], keep_last: int = 4) -> tuple[list[dict[str, str]], float]:
        if len(messages) <= keep_last:
            raw_before = len(json.dumps(messages, ensure_ascii=False))
            return list(messages), 0.0
        older, recent = messages[:-keep_last], messages[-keep_last:]
        role_counts: dict[str, int] = {}
        recent_keys: list[str] = []
        for m in older:
            role = m.get("role", "?")
            role_counts[role] = role_counts.get(role, 0) + 1
            snippet = " ".join(m.get("content", "").split())[:40]
            if snippet and snippet not in recent_keys:
                recent_keys.append(snippet)
        summary = (
            f"[Compacted prior state: {len(older)} turns summarized] "
            f"counts={role_counts}; key_points={recent_keys[:5]}"
        )[:600]
        compacted = [{"role": "system", "content": summary}] + [dict(m) for m in recent]
        before = len(json.dumps(messages, ensure_ascii=False))
        after = len(json.dumps(compacted, ensure_ascii=False))
        ratio = round(1 - after / before, 4) if before else 0.0
        return compacted, max(0.0, ratio)
