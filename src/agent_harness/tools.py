from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class TransientToolError(Exception):
    """Retryable infrastructure error (e.g. temporary queue timeout or worker restart)."""


_TEMPLATES: list[dict[str, Any]] = [
    {"id": "txt2img-standard-v2", "category": "text2img", "steps": ["encode_prompt", "ksampler", "vae_decode", "save_image"], "base_cfg": 7.0, "steps_count": 28},
    {"id": "img2img-refine-v3", "category": "img2img", "steps": ["load_image", "vae_encode", "denoise_latent", "ksampler", "save_image"], "base_cfg": 6.5, "denoise": 0.45},
    {"id": "upscale-tile-v1", "category": "upscale", "steps": ["tiled_upscale", "detail_pass", "merge_tiles", "save_image"], "upscale_factor": 2},
    {"id": "bg-replace-v2", "category": "background", "steps": ["segment_foreground", "inpaint_background", "harmonize_color", "save_image"], "feather": 12},
    {"id": "lora-style-edit-v1", "category": "lora-style", "steps": ["load_lora_weights", "apply_adapter_scale", "edit_latent", "vae_decode"], "lora_scale": 0.8},
    {"id": "batch-consistency-v1", "category": "batch", "steps": ["load_fixed_manifest", "enqueue_batch", "collect_outputs", "compute_metrics"], "seed_policy": "fixed_list"},
]


def _validate_value(key: str, value: Any, spec: dict[str, Any]) -> None:
    expected = spec.get("type")
    if expected == "string" and not isinstance(value, str):
        raise ValueError(f"parameter '{key}' must be string")
    if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"parameter '{key}' must be integer")
    if expected == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(f"parameter '{key}' must be number")
    if expected == "boolean" and not isinstance(value, bool):
        raise ValueError(f"parameter '{key}' must be boolean")
    if expected == "object" and not isinstance(value, dict):
        raise ValueError(f"parameter '{key}' must be object")
    if "minimum" in spec and value < spec["minimum"]:
        raise ValueError(f"parameter '{key}' below minimum {spec['minimum']}")
    if "maximum" in spec and value > spec["maximum"]:
        raise ValueError(f"parameter '{key}' above maximum {spec['maximum']}")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"parameter '{key}' not in allowed enum")


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[..., dict[str, Any]]
    call_count: int = 0


class ToolRegistry:
    """Schema-validated tool registry with bounded retry, timeout and structured errors."""

    def __init__(self, workspace_dir: Path | str) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.specs: dict[str, ToolSpec] = {}
        self.executor = ThreadPoolExecutor(max_workers=8)
        self._transient_remaining: dict[str, int] = {}
        self._register_builtin_tools()

    def register(self, spec: ToolSpec) -> None:
        self.specs[spec.name] = spec

    def validate(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        spec = self.specs[name]
        schema = spec.schema
        props: dict[str, Any] = schema.get("properties", {})
        args = dict(raw_args)
        for k, pspec in props.items():
            if k not in args and "default" in pspec:
                args[k] = pspec["default"]
        for req in schema.get("required", []):
            if req not in args:
                raise ValueError(f"missing required parameter '{req}'")
        if not schema.get("additionalProperties", True):
            unknown = set(args) - set(props)
            if unknown:
                raise ValueError(f"unknown parameters: {sorted(unknown)}")
        for k, value in args.items():
            if k in props:
                _validate_value(k, value, props[k])
        return args

    def call(self, name: str, args: dict[str, Any], timeout_s: float = 2.0, max_retries: int = 2) -> dict[str, Any]:
        if name not in self.specs:
            return {"ok": False, "error_class": "unknown_tool", "message": f"tool {name} not registered", "retries": 0, "attempts": 0}
        spec = self.specs[name]
        try:
            valid_args = self.validate(name, args)
        except ValueError as exc:
            return {"ok": False, "error_class": "validation_error", "message": str(exc), "retries": 0, "attempts": 0}

        attempt = 0
        retries = 0
        while True:
            attempt += 1
            spec.call_count += 1
            future = self.executor.submit(spec.handler, valid_args)
            try:
                data = future.result(timeout=timeout_s)
                return {"ok": True, "data": data, "retries": retries, "attempts": attempt}
            except FutureTimeoutError:
                future.cancel()
                if attempt <= max_retries + 1 and retries < max_retries:
                    retries += 1
                    continue
                return {"ok": False, "error_class": "timeout", "message": f"exceeded {timeout_s}s timeout", "retries": retries, "attempts": attempt}
            except TransientToolError as exc:
                if retries < max_retries:
                    retries += 1
                    time.sleep(0.01 * (2 ** (retries - 1)))
                    continue
                return {"ok": False, "error_class": "transient_exhausted", "message": str(exc), "retries": retries, "attempts": attempt}
            except Exception as exc:
                return {"ok": False, "error_class": "execution_error", "message": str(exc), "retries": retries, "attempts": attempt}

    def _register_builtin_tools(self) -> None:
        self.register(ToolSpec(
            name="search_templates",
            description="Search workflow templates by category or keyword.",
            schema={"properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False},
            handler=self._search_templates,
        ))
        self.register(ToolSpec(
            name="plan_workflow",
            description="Build a validated multimodal workflow plan from parameters.",
            schema={
                "properties": {
                    "category": {"type": "string", "enum": ["text2img", "img2img", "upscale", "background", "lora-style", "batch"]},
                    "prompt": {"type": "string"},
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 256, "default": 1},
                    "use_lora": {"type": "boolean", "default": False},
                    "manifest_path": {"type": "string"},
                },
                "required": ["category", "prompt"],
                "additionalProperties": False,
            },
            handler=self._plan_workflow,
        ))
        self.register(ToolSpec(
            name="execute_workflow",
            description="Execute a planned workflow batch (simulated offline backend by default).",
            schema={
                "properties": {
                    "plan": {"type": "object"},
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 256, "default": 1},
                    "request_id": {"type": "string"},
                    "save_artifacts": {"type": "boolean", "default": False},
                    "external_endpoint": {"type": "string"},
                    "simulate_transient_errors": {"type": "integer", "minimum": 0, "maximum": 10, "default": 0},
                    "simulate_timeout": {"type": "boolean", "default": False},
                },
                "required": ["plan", "batch_size"],
                "additionalProperties": False,
            },
            handler=self._execute_workflow,
        ))

    def _search_templates(self, args: dict[str, Any]) -> dict[str, Any]:
        q = args["query"].lower()
        hits = [t for t in _TEMPLATES if q in t["category"] or q in t["id"] or q in json.dumps(t["steps"])]
        return {"count": len(hits), "templates": hits}

    def _plan_workflow(self, args: dict[str, Any]) -> dict[str, Any]:
        cat = args["category"]
        tmpl = next((t for t in _TEMPLATES if t["category"] == cat), _TEMPLATES[0])
        nodes = list(tmpl["steps"])
        params = {k: v for k, v in tmpl.items() if k not in ("steps", "category")}
        if args["use_lora"]:
            nodes.insert(1, "load_lora_weights")
            params["lora_adapter"] = "style-adapter-cleanroom-v1"
            params["lora_scale"] = 0.75
        batch_size = args["batch_size"]
        slot_seeds = [1000 + i * 17 for i in range(min(batch_size, 32))]
        plan_core = {
            "template_id": tmpl["id"],
            "category": cat,
            "prompt": args["prompt"],
            "nodes": nodes,
            "parameters": params,
            "slot_seeds_preview": slot_seeds,
            "estimated_gpu_seconds": round(batch_size * (14 if args["use_lora"] else 9) * 0.8, 2),
        }
        return plan_core

    def _execute_workflow(self, args: dict[str, Any]) -> dict[str, Any]:
        req_id = args.get("request_id") or hashlib.sha256(json.dumps(args["plan"], sort_keys=True).encode()).hexdigest()[:10]
        if args["simulate_timeout"]:
            time.sleep(0.6)
        remaining = self._transient_remaining.get(req_id, args["simulate_transient_errors"])
        if remaining > 0:
            self._transient_remaining[req_id] = remaining - 1
            raise TransientToolError("simulated backend queue timeout (retryable)")
        self._transient_remaining.pop(req_id, None)

        prompt = args["plan"]["prompt"]
        bs = args["batch_size"]
        cases: list[dict[str, Any]] = []
        for i in range(bs):
            h = hashlib.sha256(f"{prompt}:{i}".encode("utf-8")).digest()
            consistency = round(0.62 + (h[0] / 255) * 0.36, 3)
            alignment = round(0.60 + (h[1] / 255) * 0.38, 3)
            sharpness = round(0.68 + (h[2] / 255) * 0.30, 3)
            cases.append({
                "case_id": f"{req_id}-{i}",
                "scores": {"consistency": consistency, "alignment": alignment, "sharpness": sharpness},
            })

        manifest_dir = self.workspace_dir / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_file = manifest_dir / f"manifest-{req_id[:32]}.json"
        manifest_file.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
        mean_c = round(sum(c["scores"]["consistency"] for c in cases) / bs, 4)
        return {
            "request_id": req_id,
            "generated_count": bs,
            "mean_consistency": mean_c,
            "manifest_file": str(manifest_file),
            "items": cases,
        }
