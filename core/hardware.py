from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from core.locks import cleanup_stale_locks, locks_by_gpu
from core.types import AppConfig, GPUInfo, GPUProcessInfo, HardwareProfile


def inspect_hardware(config: AppConfig) -> HardwareProfile:
    cleanup_stale_locks()
    lock_map = locks_by_gpu()

    gpus: list[GPUInfo] = []
    has_nvidia_smi = shutil.which("nvidia-smi") is not None
    if has_nvidia_smi:
        gpus = _query_nvidia_smi(lock_map)

    cpu_cores = os.cpu_count() or 1
    ram_gb = _detect_system_ram_gb()
    return HardwareProfile(
        has_nvidia_smi=has_nvidia_smi,
        gpus=tuple(_sort_gpus(gpus, config)),
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
    )


def gpu_is_busy(gpu: GPUInfo, config: AppConfig) -> tuple[bool, str | None]:
    if gpu.suite_lock_owner:
        return True, f"locked by {gpu.suite_lock_owner}"

    memory_fraction = gpu.used_memory_mb / gpu.total_memory_mb if gpu.total_memory_mb else 1.0
    if memory_fraction > config.gpu_busy_memory_fraction:
        return True, f"memory usage {memory_fraction:.0%}"

    if gpu.utilization_gpu > config.gpu_busy_utilization_percent:
        return True, f"utilization {gpu.utilization_gpu}%"

    return False, None


def describe_gpu(gpu: GPUInfo, config: AppConfig) -> str:
    busy, reason = gpu_is_busy(gpu, config)
    status = "busy" if busy else "free"
    process_suffix = ""
    if gpu.processes:
        first = gpu.processes[0]
        process_suffix = f", proc={first.user}:{first.command} pid={first.pid}"
    detail = reason or "under thresholds"
    return (
        f"GPU {gpu.index}: {gpu.name}, free {gpu.free_memory_gb:.1f}/{gpu.total_memory_gb:.1f} GiB, "
        f"util {gpu.utilization_gpu}% -> {status} ({detail}){process_suffix}"
    )


def recommend_gpu_ids(
    hardware: HardwareProfile,
    config: AppConfig,
    min_free_vram_gb: float,
    count: int = 1,
) -> tuple[list[int], list[str]]:
    candidates: list[tuple[float, GPUInfo]] = []
    reasons: list[str] = []

    for gpu in hardware.gpus:
        busy, reason = gpu_is_busy(gpu, config)
        if gpu.free_memory_gb < min_free_vram_gb:
            reasons.append(
                f"GPU {gpu.index} skipped: free VRAM {gpu.free_memory_gb:.1f} GiB < required {min_free_vram_gb:.1f} GiB"
            )
            continue
        if busy:
            reasons.append(f"GPU {gpu.index} skipped: {reason}")
            continue
        score = gpu.free_memory_gb - (gpu.utilization_gpu / 100.0)
        candidates.append((score, gpu))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [gpu.index for _, gpu in candidates[:count]], reasons


def _query_nvidia_smi(lock_map: dict[int, object]) -> list[GPUInfo]:
    gpu_cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc_cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    ]

    gpu_output = _run_command(gpu_cmd)
    proc_output = _run_command(proc_cmd, allow_failure=True)
    process_map = _parse_compute_processes(proc_output or "")

    gpus: list[GPUInfo] = []
    for raw_line in gpu_output.splitlines():
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 6:
            continue
        index = int(parts[0])
        uuid = parts[1]
        gpu = GPUInfo(
            index=index,
            uuid=uuid,
            name=parts[2],
            total_memory_mb=int(parts[3]),
            used_memory_mb=int(parts[4]),
            utilization_gpu=int(parts[5] or 0),
            processes=process_map.get(uuid, []),
        )
        lock_record = lock_map.get(index)
        if lock_record:
            gpu.suite_lock_owner = lock_record.owner_label
            gpu.suite_lock_path = lock_record.path
        gpus.append(gpu)

    return gpus


def _parse_compute_processes(raw_output: str) -> dict[str, list[GPUProcessInfo]]:
    mapping: dict[str, list[GPUProcessInfo]] = {}
    for raw_line in raw_output.splitlines():
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 3:
            continue
        uuid = parts[0]
        pid = int(parts[1])
        used_memory_mb = int(parts[2] or 0)
        user, command = _lookup_process(pid)
        mapping.setdefault(uuid, []).append(
            GPUProcessInfo(pid=pid, user=user, command=command, used_memory_mb=used_memory_mb)
        )
    return mapping


def _lookup_process(pid: int) -> tuple[str, str]:
    try:
        result = subprocess.run(
            ["ps", "-o", "user=", "-o", "comm=", "-p", str(pid)],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", "unknown"

    line = result.stdout.strip()
    if not line:
        return "unknown", "unknown"
    parts = line.split(None, 1)
    if len(parts) == 1:
        return parts[0], "unknown"
    return parts[0], parts[1]


def _sort_gpus(gpus: list[GPUInfo], config: AppConfig) -> list[GPUInfo]:
    return sorted(
        gpus,
        key=lambda gpu: (
            gpu_is_busy(gpu, config)[0],
            -gpu.free_memory_mb,
            gpu.utilization_gpu,
            gpu.index,
        ),
    )


def _detect_system_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024 ** 2)
    return 0.0


def _run_command(command: list[str], allow_failure: bool = False) -> str:
    try:
        completed = subprocess.run(command, check=not allow_failure, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    except subprocess.CalledProcessError as exc:
        if allow_failure:
            return exc.stdout
        raise RuntimeError(exc.stderr.strip() or exc.stdout.strip() or str(exc)) from exc
    return completed.stdout

