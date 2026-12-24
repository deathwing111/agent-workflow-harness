from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SkillPackage:
    name: str
    description: str
    root: Path
    body: str
    scripts: list[str] = field(default_factory=list)


class SkillRegistry:
    """Progressive-disclosure Skill loader: catalog metadata first, full body on demand."""

    FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)

    def __init__(self, skills_dir: Path | str) -> None:
        self.skills_dir = Path(skills_dir).resolve()
        self._catalog: dict[str, dict[str, str]] = {}
        self._loaded: dict[str, SkillPackage] = {}
        self._load_count = 0
        self._discover_metadata()

    def _discover_metadata(self) -> None:
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            text = skill_md.read_text(encoding="utf-8")
            m = self.FRONTMATTER_RE.match(text)
            if not m:
                continue
            meta: dict[str, str] = {}
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            name = meta.get("name", skill_md.parent.name)
            self._catalog[name] = {
                "name": name,
                "description": meta.get("description", ""),
                "location": str(skill_md.parent.relative_to(self.skills_dir)),
            }

    def catalog(self) -> list[dict[str, str]]:
        return list(self._catalog.values())

    def catalog_context_size(self) -> int:
        return len(json.dumps(self.catalog(), ensure_ascii=False))

    def loaded_skill_count(self) -> int:
        return len(self._loaded)

    def load(self, name: str) -> SkillPackage:
        if name not in self._catalog:
            raise KeyError(f"unknown skill: {name}")
        if name not in self._loaded:
            skill_dir = self.skills_dir / self._catalog[name]["location"]
            text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
            m = self.FRONTMATTER_RE.match(text)
            body = m.group(2).strip() if m else text
            scripts = sorted(
                str(p.relative_to(skill_dir)).replace("\\", "/")
                for p in skill_dir.rglob("*")
                if p.is_file() and p.name != "SKILL.md"
            )
            self._loaded[name] = SkillPackage(
                name=name,
                description=self._catalog[name]["description"],
                root=skill_dir,
                body=body,
                scripts=scripts,
            )
            self._load_count += 1
        return self._loaded[name]

    def select_relevant(self, query: str, limit: int = 2) -> list[SkillPackage]:
        """Select candidate skills by catalog description match, then load full bodies on demand."""
        q_tokens = {t.lower() for t in re.findall(r"[a-zA-Z]{3,}|[\u4e00-\u9fff]{2,}", query)}
        scored: list[tuple[int, str]] = []
        for name, meta in self._catalog.items():
            hay = (meta["name"] + " " + meta["description"]).lower()
            score = sum(1 for t in q_tokens if t in hay)
            scored.append((score, name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        selected: list[SkillPackage] = []
        for score, name in scored[:limit]:
            if score > 0 or not selected:
                selected.append(self.load(name))
        return selected

    def run_skill_script(self, skill_name: str, script_rel: str, args: list[str], timeout_s: float = 5.0) -> dict[str, Any]:
        pkg = self.load(skill_name)
        norm_rel = script_rel.replace("\\", "/")
        if norm_rel not in pkg.scripts:
            raise PermissionError(f"script '{script_rel}' is not declared inside skill '{skill_name}'")
        script_path = (pkg.root / norm_rel).resolve()
        if not script_path.is_relative_to(pkg.root.resolve()):
            raise PermissionError("script path escapes skill directory")
        proc = subprocess.run(
            [sys.executable, str(script_path), *[str(a) for a in args]],
            cwd=str(pkg.root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )
        parsed: Any = proc.stdout.strip()
        try:
            parsed = json.loads(proc.stdout)
        except (ValueError, TypeError):
            pass
        return {
            "returncode": proc.returncode,
            "result": parsed,
            "stderr_tail": proc.stderr.strip()[-300:],
        }
