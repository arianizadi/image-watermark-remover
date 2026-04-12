from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Protocol


MediaKind = Literal["image", "video"]
PlacementProvider = Callable[[], list[str]]


class ProgressReporter(Protocol):
    def stage(self, message: str, detail: str = "") -> None: ...
    def set_items(self, total: int, label: str = "Items") -> None: ...
    def item_advance(self, advance: int = 1, detail: str = "") -> None: ...
    def set_steps(self, total: int, label: str = "Steps") -> None: ...
    def step_update(self, completed: int, detail: str = "") -> None: ...
    def set_placement_summary(self, lines: list[str]) -> None: ...
    def set_placement_provider(self, provider: PlacementProvider | None) -> None: ...
    def note(self, message: str) -> None: ...


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    estimated_vram_gb: float
    estimated_ram_gb: float
    recommended_resolution: int
    precision_or_quant: str = "bf16"
    offload_mode: str = "none"
    recommended_gpu_count: int = 1


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str
    description: str
    tasks: tuple[str, ...]
    media_types: tuple[MediaKind, ...]
    min_inputs: int
    max_inputs: int | None
    license_kind: str
    variants: tuple[VariantSpec, ...]
    default_templates: dict[str, str]
    requires_gpu: bool = True
    supports_mask: bool = False
    supports_video: bool = False
    experimental: bool = False
    visibility_note: str | None = None
    hf_repos: tuple[str, ...] = ()
    estimated_download_gb: float = 0.0


@dataclass(frozen=True)
class HFDownloadSpec:
    repo_id: str
    repo_type: str = "model"
    filenames: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    key: str
    label: str
    description: str
    media_types: tuple[MediaKind, ...]
    min_inputs: int
    max_inputs: int | None


@dataclass(frozen=True)
class PromptTemplate:
    task: str
    key: str
    path: Path
    contents: str


@dataclass(frozen=True)
class GPUProcessInfo:
    pid: int
    user: str
    command: str
    used_memory_mb: int


@dataclass
class GPUInfo:
    index: int
    uuid: str
    name: str
    total_memory_mb: int
    used_memory_mb: int
    utilization_gpu: int
    processes: list[GPUProcessInfo] = field(default_factory=list)
    suite_lock_owner: str | None = None
    suite_lock_path: Path | None = None

    @property
    def free_memory_mb(self) -> int:
        return max(self.total_memory_mb - self.used_memory_mb, 0)

    @property
    def total_memory_gb(self) -> float:
        return self.total_memory_mb / 1024.0

    @property
    def free_memory_gb(self) -> float:
        return self.free_memory_mb / 1024.0


@dataclass(frozen=True)
class HardwareProfile:
    has_nvidia_smi: bool
    gpus: tuple[GPUInfo, ...]
    cpu_cores: int
    ram_gb: float

    @property
    def cpu_only_mode(self) -> bool:
        return not self.gpus

    @property
    def is_multi_gpu(self) -> bool:
        return len(self.gpus) > 1


@dataclass(frozen=True)
class AppConfig:
    config_path: Path
    model_cache_dir: Path | None
    default_output_dir: Path
    allow_experimental_models: bool
    gpu_busy_memory_fraction: float
    gpu_busy_utilization_percent: int
    enable_live_layer_tracing: bool = False


@dataclass(frozen=True)
class Availability:
    runnable: bool
    visible: bool
    reason: str | None = None


@dataclass(frozen=True)
class CandidateModel:
    model_key: str
    label: str
    adapter_family: str
    variant: VariantSpec
    reason: str | None
    adapter_index: int


@dataclass(frozen=True)
class RunRequest:
    task: str
    inputs: tuple[Path, ...]
    prompt: str
    template_key: str
    model_key: str
    variant: VariantSpec
    selected_gpus: tuple[int, ...]
    output_dir: Path
    config: AppConfig
    hardware: HardwareProfile
    progress: ProgressReporter | None = None


@dataclass
class RunResult:
    output_paths: list[Path]
    manifest_path: Path | None = None
    notes: list[str] = field(default_factory=list)
