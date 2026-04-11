from __future__ import annotations

import json
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from core.settings import GPU_LOCK_DIR


@dataclass(frozen=True)
class GPULockRecord:
    path: Path
    pid: int
    hostname: str
    username: str
    created_at: float
    model_key: str
    gpu_ids: tuple[int, ...]

    @property
    def owner_label(self) -> str:
        joined = ",".join(str(gpu_id) for gpu_id in self.gpu_ids)
        return f"{self.username}@{self.hostname} pid={self.pid} gpus={joined}"


def ensure_lock_dir() -> Path:
    GPU_LOCK_DIR.mkdir(parents=True, exist_ok=True)
    return GPU_LOCK_DIR


def cleanup_stale_locks() -> list[Path]:
    removed: list[Path] = []
    for record in load_locks():
        if not _pid_exists(record.pid):
            record.path.unlink(missing_ok=True)
            removed.append(record.path)
    return removed


def load_locks() -> list[GPULockRecord]:
    ensure_lock_dir()
    records: list[GPULockRecord] = []
    for path in sorted(GPU_LOCK_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records.append(
                GPULockRecord(
                    path=path,
                    pid=int(data["pid"]),
                    hostname=str(data["hostname"]),
                    username=str(data["username"]),
                    created_at=float(data["created_at"]),
                    model_key=str(data["model_key"]),
                    gpu_ids=tuple(int(item) for item in data["gpu_ids"]),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            path.unlink(missing_ok=True)
    return records


def locks_by_gpu() -> dict[int, GPULockRecord]:
    mapping: dict[int, GPULockRecord] = {}
    for record in load_locks():
        for gpu_id in record.gpu_ids:
            mapping[gpu_id] = record
    return mapping


@contextmanager
def reserve_gpus(gpu_ids: tuple[int, ...], model_key: str, force: bool = False) -> Iterator[Path | None]:
    if not gpu_ids:
        yield None
        return

    ensure_lock_dir()
    existing = locks_by_gpu()
    conflicts = [gpu_id for gpu_id in gpu_ids if gpu_id in existing]
    if conflicts and not force:
        owners = ", ".join(existing[gpu_id].owner_label for gpu_id in conflicts)
        raise RuntimeError(f"GPU lock conflict on {conflicts}: {owners}")

    lock_path = GPU_LOCK_DIR / (
        f"{int(time.time())}_{os.getpid()}_{'_'.join(str(gpu_id) for gpu_id in gpu_ids)}.json"
    )
    payload = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "username": os.environ.get("USER") or os.environ.get("USERNAME") or "unknown",
        "created_at": time.time(),
        "model_key": model_key,
        "gpu_ids": list(gpu_ids),
    }
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        yield lock_path
    finally:
        lock_path.unlink(missing_ok=True)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

