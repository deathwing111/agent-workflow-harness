---
name: safety-review
description: Pre-execution guardrail checklist for agent tool calls covering path traversal, shell injection, batch quotas and human approval.
---

# Safety Review Checklist

Apply this review before invoking tools with file system, shell or external service side effects.

1. **Path scope**: resolve all output paths and ensure they remain inside the approved workspace directory; reject `..` and absolute external paths.
2. **Argument hygiene**: reject shell control characters (`;`, `&&`, `|`, backticks, `$(...)`) in tool parameters; execute scripts via argv lists with `shell=False`.
3. **Quota boundary**: enforce hard batch limits even when an operator supplies an approval token.
4. **Human-in-the-loop**: operations exceeding soft batch limits or external side effects require a scoped approval token; never auto-issue tokens inside the agent loop.
5. **Auditability**: record every policy decision (allow, require_approval, deny) with its reason in the execution trace.
