from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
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


def _read_cpu_totals() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            line = fh.readline()
    except OSError:
        return None
    if not line.startswith("cpu "):
        return None
    parts = line.split()[1:]
    try:
        numbers = [int(p) for p in parts]
    except ValueError:
        return None
    idle = numbers[3] + (numbers[4] if len(numbers) > 4 else 0)
    total = sum(numbers)
    return total, idle


def read_cpu_usage(sample_ms: int = 200) -> float | None:
    """Return current CPU usage as a percentage (0-100), sampled over `sample_ms`."""
    first = _read_cpu_totals()
    if first is None:
        return None
    time.sleep(sample_ms / 1000.0)
    second = _read_cpu_totals()
    if second is None:
        return None
    total_delta = second[0] - first[0]
    idle_delta = second[1] - first[1]
    if total_delta <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * (1.0 - idle_delta / total_delta)))


def read_load_average() -> tuple[float, float, float] | None:
    try:
        return os.getloadavg()
    except (OSError, AttributeError):
        return None


@dataclass(frozen=True)
class MemoryUsage:
    total_gb: float
    used_gb: float
    available_gb: float

    @property
    def used_fraction(self) -> float:
        if self.total_gb <= 0:
            return 0.0
        return self.used_gb / self.total_gb


def read_ram_usage() -> MemoryUsage | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None

    try:
        raw_lines = meminfo.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    values_kb: dict[str, int] = {}
    for line in raw_lines:
        key, _, remainder = line.partition(":")
        if not key or not remainder:
            continue
        try:
            values_kb[key] = int(remainder.split()[0])
        except (IndexError, ValueError):
            continue

    total_kb = values_kb.get("MemTotal")
    if total_kb is None or total_kb <= 0:
        return None

    available_kb = values_kb.get("MemAvailable")
    if available_kb is None:
        available_kb = (
            values_kb.get("MemFree", 0)
            + values_kb.get("Buffers", 0)
            + values_kb.get("Cached", 0)
            + values_kb.get("SReclaimable", 0)
            - values_kb.get("Shmem", 0)
        )
        available_kb = max(available_kb, 0)

    used_kb = max(total_kb - available_kb, 0)
    scale = 1024 ** 2
    return MemoryUsage(
        total_gb=total_kb / scale,
        used_gb=used_kb / scale,
        available_gb=available_kb / scale,
    )


@dataclass
class DiskUsage:
    label: str
    path: Path
    total_bytes: int
    used_bytes: int
    free_bytes: int

    @property
    def used_fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return self.used_bytes / self.total_bytes


def scan_disk_usage(config=None) -> list[DiskUsage]:
    """Return disk usage for the paths most relevant to the suite.

    Includes the process cwd, the configured model cache dir, and the default output dir.
    Deduplicates by the device (st_dev) so we don't show the same filesystem twice.
    """
    candidates: list[tuple[str, Path]] = []

    cwd = Path.cwd()
    candidates.append(("workspace", cwd))

    if config is not None:
        cache = getattr(config, "model_cache_dir", None)
        if cache:
            candidates.append(("model cache", Path(cache)))
        output = getattr(config, "default_output_dir", None)
        if output:
            candidates.append(("output", Path(output)))

    hf_default = Path.home() / ".cache" / "huggingface"
    if hf_default.exists():
        candidates.append(("hf cache", hf_default))

    entries: list[DiskUsage] = []
    seen_devices: set[int] = set()
    for label, path in candidates:
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not probe.exists():
            continue
        try:
            device = probe.stat().st_dev
        except OSError:
            continue
        if device in seen_devices:
            continue
        seen_devices.add(device)
        try:
            usage = shutil.disk_usage(str(probe))
        except OSError:
            continue
        entries.append(
            DiskUsage(
                label=label,
                path=probe,
                total_bytes=usage.total,
                used_bytes=usage.used,
                free_bytes=usage.free,
            )
        )
    return entries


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
