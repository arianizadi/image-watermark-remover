from __future__ import annotations

from pathlib import Path

from core.types import PromptTemplate


TEMPLATE_ROOT = Path(__file__).resolve().parent.parent / "templates"


def load_template(task: str, key: str) -> PromptTemplate:
    path = TEMPLATE_ROOT / task / f"{key}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return PromptTemplate(task=task, key=key, path=path, contents=path.read_text(encoding="utf-8").strip())


def list_templates(task: str) -> list[PromptTemplate]:
    task_dir = TEMPLATE_ROOT / task
    if not task_dir.exists():
        return []
    templates: list[PromptTemplate] = []
    for path in sorted(task_dir.glob("*.txt")):
        templates.append(
            PromptTemplate(
                task=task,
                key=path.stem,
                path=path,
                contents=path.read_text(encoding="utf-8").strip(),
            )
        )
    return templates

