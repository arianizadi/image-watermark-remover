from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from core.types import RunRequest, RunResult


def ensure_output_dir(base_output_dir: Path, task: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_dir = base_output_dir / f"{task}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_manifest(request: RunRequest, result: RunResult) -> Path:
    manifest_path = request.output_dir / "run_manifest.json"
    payload = {
        "task": request.task,
        "inputs": [str(path) for path in request.inputs],
        "prompt": request.prompt,
        "template_key": request.template_key,
        "model_key": request.model_key,
        "variant_key": request.variant.key,
        "selected_gpus": list(request.selected_gpus),
        "output_paths": [str(path) for path in result.output_paths],
        "notes": result.notes,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result.manifest_path = manifest_path
    return manifest_path
