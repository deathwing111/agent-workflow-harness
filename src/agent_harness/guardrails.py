from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Any

ALLOW = "allow"
DENY = "deny"
REQUIRE_APPROVAL = "require_approval"


class Guardrails:
    """Permission gate enforcing path hygiene, quotas and scoped HITL approvals."""

    INJECTION_RE = re.compile(r"(;|&&|\|\||`|\$\(|\n)")

    def __init__(self, soft_max_batch: int = 64, hard_max_batch: int = 256, secret: bytes | None = None) -> None:
        self.soft_max_batch = soft_max_batch
        self.hard_max_batch = hard_max_batch
        self.secret = secret or os.urandom(32)

    def _scope_for(self, tool_name: str, args: dict[str, Any]) -> str | None:
        if (
            tool_name.startswith(("execute_", "run_"))
            and "batch_size" in args
            and isinstance(args["batch_size"], int)
            and args["batch_size"] > self.soft_max_batch
        ):
            return f"{tool_name}:batch_size"
        if args.get("save_artifacts") is True:
            return f"{tool_name}:write_artifacts"
        if args.get("external_endpoint"):
            return f"{tool_name}:external_side_effect"
        return None

    def issue_approval_token(self, scope: str) -> str:
        """Called by a trusted human/operator channel AFTER review, never auto-called by the agent."""
        sig = hmac.new(self.secret, scope.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        return f"{scope}|{sig}"

    def verify_approval_token(self, token: str | None, expected_scope: str) -> bool:
        if not token or "|" not in token:
            return False
        scope_part, _ = token.split("|", 1)
        expected_token = self.issue_approval_token(expected_scope)
        return hmac.compare_digest(token, expected_token) and scope_part == expected_scope

    def check(self, tool_name: str, args: dict[str, Any], approval_token: str | None = None) -> dict[str, Any]:
        for key, value in args.items():
            if not isinstance(value, str):
                continue
            if "../" in value or "..\\" in value:
                return {"decision": DENY, "reason": "path_traversal_detected", "field": key}
            if key.endswith(("_path", "path", "command", "script")) and self.INJECTION_RE.search(value):
                return {"decision": DENY, "reason": "command_injection_pattern_detected", "field": key}

        if "batch_size" in args:
            bs = args["batch_size"]
            if isinstance(bs, bool) or not isinstance(bs, int) or bs < 1 or bs > self.hard_max_batch:
                return {"decision": DENY, "reason": "hard_batch_limit_exceeded", "limit": self.hard_max_batch}

        scope = self._scope_for(tool_name, args)
        if scope:
            if self.verify_approval_token(approval_token, scope):
                return {"decision": ALLOW, "reason": "approved_with_valid_scoped_token", "scope": scope}
            if approval_token:
                return {"decision": DENY, "reason": "approval_token_scope_mismatch", "scope": scope}
            return {"decision": REQUIRE_APPROVAL, "reason": "human_approval_required", "scope": scope}

        return {"decision": ALLOW, "reason": "within_policy_bounds"}
