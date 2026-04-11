from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from huggingface_hub import hf_hub_download


def ensure_snapshot(repo_id: str, filenames: list[str], repo_type: str = "model") -> Path:
    snapshot_root: Path | None = None
    for filename in filenames:
        local_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type))
        current_root = _snapshot_root(local_path, filename)
        if snapshot_root is None:
            snapshot_root = current_root
        elif snapshot_root != current_root:
            raise RuntimeError(f"Expected one snapshot root for {repo_id}, got {snapshot_root} and {current_root}")
    if snapshot_root is None:
        raise RuntimeError(f"No files downloaded for {repo_id}")
    return snapshot_root


def ensure_file(repo_id: str, filename: str, repo_type: str = "model") -> Path:
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type))


@contextmanager
def push_sys_path(path: Path) -> Iterator[None]:
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        if path_str in sys.path:
            sys.path.remove(path_str)


def load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _snapshot_root(local_path: Path, filename: str) -> Path:
    depth = len(Path(filename).parts) - 1
    return local_path.parents[depth]
