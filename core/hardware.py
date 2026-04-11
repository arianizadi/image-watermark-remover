from __future__ import annotations

from collections import deque
import os
import shutil
import subprocess
import threading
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


@dataclass(frozen=True)
class PlacementComponent:
    label: str
    total_bytes: int
    device_bytes: tuple[tuple[str, int], ...]


def summarize_model_placement(model, offload_mode: str | None = None, max_components: int = 4) -> list[str]:
    components = _collect_placement_components(model)
    if not components:
        lines = ["no module placement data"]
    else:
        lines = [_format_placement_component(component) for component in components[:max_components]]
        if len(components) > max_components:
            lines.append(f"+{len(components) - max_components} more component(s)")

    if offload_mode and offload_mode != "none":
        lines.insert(0, f"mode: {offload_mode}")
    return lines


@dataclass
class LiveTraceTarget:
    label: str
    module: object
    total_bytes: int
    last_device_signature: tuple[str, ...] = ()


class LiveLayerMotionTracer:
    def __init__(self, model, offload_mode: str | None = None, max_recent_events: int = 4) -> None:
        self._offload_mode = offload_mode
        self._static_lines = summarize_model_placement(model, offload_mode=None, max_components=2)
        self._targets = _collect_trace_targets(model)
        self._lock = threading.Lock()
        self._recent_events: deque[str] = deque(maxlen=max_recent_events)
        self._handles: list[object] = []
        self._call_count = 0
        self._move_count = 0
        self._active_label = ""
        self._active_devices = ""
        self._closed = False

        for target in self._targets:
            register_pre = getattr(target.module, "register_forward_pre_hook", None)
            register_post = getattr(target.module, "register_forward_hook", None)
            if callable(register_pre):
                self._handles.append(register_pre(self._build_pre_hook(target)))
            if callable(register_post):
                self._handles.append(register_post(self._build_post_hook(target)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handles = list(self._handles)
            self._handles.clear()
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                continue

    def snapshot_lines(self) -> list[str]:
        with self._lock:
            if not self._targets:
                lines = list(self._static_lines) or ["no module placement data"]
            else:
                lines = []
                if self._offload_mode and self._offload_mode != "none":
                    lines.append(f"mode: {self._offload_mode}")
                lines.append(f"live tracing: {len(self._targets)} layers armed")
                if self._call_count:
                    lines.append(f"calls {self._call_count}  moves {self._move_count}")
                    if self._active_label:
                        lines.append(f"active: {self._active_label} ({self._active_devices})")
                else:
                    lines.append("live tracing: waiting for first layer call")
                    lines.extend(self._static_lines[:2])
                for event in list(self._recent_events):
                    lines.append(f"recent: {event}")
            return lines[:8]

    def _build_pre_hook(self, target: LiveTraceTarget):
        def _hook(module, _inputs):
            self._record_event(target, module, prefix="enter")

        return _hook

    def _build_post_hook(self, target: LiveTraceTarget):
        def _hook(module, _inputs, _output):
            self._record_event(target, module, prefix="exit")

        return _hook

    def _record_event(self, target: LiveTraceTarget, module, prefix: str) -> None:
        device_bytes = _module_device_bytes(module, recurse=False)
        if not device_bytes:
            return
        device_signature = tuple(device_name for device_name, _ in device_bytes)
        device_summary = _format_device_bytes(device_bytes)
        with self._lock:
            if self._closed:
                return
            if prefix == "enter":
                self._call_count += 1
                self._active_label = target.label
                self._active_devices = device_summary

            if target.last_device_signature and target.last_device_signature != device_signature:
                self._move_count += 1
                self._recent_events.appendleft(f"{target.label} {prefix} {device_summary}")
            elif prefix == "enter" and not self._recent_events:
                self._recent_events.appendleft(f"{target.label} {prefix} {device_summary}")

            target.last_device_signature = device_signature


def configure_model_placement_reporting(model, config: AppConfig, progress, offload_mode: str | None = None):
    if progress is None:
        return None

    progress.set_placement_provider(None)
    if config.enable_live_layer_tracing and _supports_live_placement_surface(progress):
        tracer = LiveLayerMotionTracer(model, offload_mode=offload_mode)
        progress.set_placement_provider(tracer.snapshot_lines)
        progress.set_placement_summary(tracer.snapshot_lines())
        return tracer

    progress.set_placement_summary(summarize_model_placement(model, offload_mode=offload_mode))
    return None


def _collect_placement_components(model) -> list[PlacementComponent]:
    seen_modules: set[int] = set()
    collected: list[PlacementComponent] = []
    for label, component in _iter_model_components(model):
        if id(component) in seen_modules:
            continue
        seen_modules.add(id(component))
        device_bytes: dict[str, int] = {}
        total_bytes = 0
        for tensor in _iter_module_tensors(component):
            numel = getattr(tensor, "numel", None)
            element_size = getattr(tensor, "element_size", None)
            device = getattr(tensor, "device", None)
            if not callable(numel) or not callable(element_size) or device is None:
                continue
            try:
                size_bytes = int(numel() * element_size())
            except (TypeError, ValueError):
                continue
            device_name = str(device)
            total_bytes += size_bytes
            device_bytes[device_name] = device_bytes.get(device_name, 0) + size_bytes
        if total_bytes <= 0:
            continue
        collected.append(
            PlacementComponent(
                label=label,
                total_bytes=total_bytes,
                device_bytes=tuple(sorted(device_bytes.items(), key=lambda item: item[1], reverse=True)),
            )
        )
    collected.sort(key=lambda item: item.total_bytes, reverse=True)
    return collected


def _collect_trace_targets(model) -> list[LiveTraceTarget]:
    seen_modules: set[int] = set()
    targets: list[LiveTraceTarget] = []
    for component_label, component in _iter_model_components(model):
        for label, module, total_bytes in _iter_trace_modules(component_label, component):
            if id(module) in seen_modules:
                continue
            seen_modules.add(id(module))
            targets.append(LiveTraceTarget(label=label, module=module, total_bytes=total_bytes))
    targets.sort(key=lambda item: item.total_bytes, reverse=True)
    return targets


def _supports_live_placement_surface(progress) -> bool:
    return progress.__class__.__name__ != "NullProgress"


def _iter_trace_modules(component_label: str, component):
    for child_name, module in component.named_modules():
        total_bytes = _module_tensor_bytes(module, recurse=False)
        if total_bytes <= 0:
            continue
        if any(_module_tensor_bytes(child, recurse=False) > 0 for child in module.children()):
            continue
        label = component_label if not child_name else f"{component_label}.{child_name}"
        yield label, module, total_bytes


def _iter_model_components(model):
    seen_labels: set[str] = set()

    def emit(label: str, value):
        if value is None:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                emit(f"{label}.{key}", item)
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                emit(f"{label}[{index}]", item)
            return
        if not _is_module_like(value):
            return
        if label in seen_labels:
            return
        seen_labels.add(label)
        yield_items.append((label, value))

    yield_items: list[tuple[str, object]] = []
    try:
        components = getattr(model, "components", None)
    except Exception:
        components = None

    if isinstance(components, dict):
        for label, value in components.items():
            emit(label, value)

    for label in (
        "transformer",
        "unet",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "controlnet",
        "controlnets",
        "adapter",
        "image_encoder",
        "id_encoder",
        "prior",
        "decoder",
    ):
        try:
            value = getattr(model, label, None)
        except Exception:
            value = None
        emit(label, value)

    return yield_items


def _is_module_like(value) -> bool:
    return hasattr(value, "named_parameters") and hasattr(value, "named_buffers")


def _iter_module_tensors(module, recurse: bool = True):
    for attr in ("named_parameters", "named_buffers"):
        method = getattr(module, attr, None)
        if method is None:
            continue
        try:
            named_items = method(recurse=recurse)
        except TypeError:
            named_items = method()
        for _, tensor in named_items:
            yield tensor


def _module_tensor_bytes(module, recurse: bool = True) -> int:
    total_bytes = 0
    for tensor in _iter_module_tensors(module, recurse=recurse):
        numel = getattr(tensor, "numel", None)
        element_size = getattr(tensor, "element_size", None)
        if not callable(numel) or not callable(element_size):
            continue
        try:
            total_bytes += int(numel() * element_size())
        except (TypeError, ValueError):
            continue
    return total_bytes


def _module_device_bytes(module, recurse: bool = True) -> tuple[tuple[str, int], ...]:
    device_bytes: dict[str, int] = {}
    for tensor in _iter_module_tensors(module, recurse=recurse):
        numel = getattr(tensor, "numel", None)
        element_size = getattr(tensor, "element_size", None)
        device = getattr(tensor, "device", None)
        if not callable(numel) or not callable(element_size) or device is None:
            continue
        try:
            size_bytes = int(numel() * element_size())
        except (TypeError, ValueError):
            continue
        device_name = str(device)
        device_bytes[device_name] = device_bytes.get(device_name, 0) + size_bytes
    return tuple(sorted(device_bytes.items(), key=lambda item: item[1], reverse=True))


def _format_placement_component(component: PlacementComponent) -> str:
    top_devices = list(component.device_bytes[:2])
    device_text = " + ".join(
        f"{_format_bytes_compact(size_bytes)} {_format_device_name(device_name)}"
        for device_name, size_bytes in top_devices
    )
    if len(component.device_bytes) > 2:
        device_text += f" +{len(component.device_bytes) - 2}"
    return f"{component.label}: {_format_bytes_compact(component.total_bytes)} total ({device_text})"


def _format_device_name(device_name: str) -> str:
    if device_name == "meta":
        return "meta/offloaded"
    return device_name


def _format_bytes_compact(size_bytes: int) -> str:
    gib = size_bytes / (1024 ** 3)
    if gib >= 1:
        return f"{gib:.1f} GiB"
    mib = size_bytes / (1024 ** 2)
    return f"{mib:.0f} MiB"


def _format_device_bytes(device_bytes: tuple[tuple[str, int], ...]) -> str:
    if not device_bytes:
        return "no tensors"
    top_devices = list(device_bytes[:2])
    formatted = ", ".join(
        f"{_format_bytes_compact(size_bytes)} {_format_device_name(device_name)}"
        for device_name, size_bytes in top_devices
    )
    if len(device_bytes) > 2:
        formatted += f", +{len(device_bytes) - 2}"
    return formatted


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
