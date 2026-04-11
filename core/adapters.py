from __future__ import annotations

from abc import ABC, abstractmethod

from core.types import Availability, HardwareProfile, ModelSpec, RunRequest, RunResult, VariantSpec


class BaseAdapter(ABC):
    spec: ModelSpec

    def get_default_template_key(self, task: str) -> str:
        return self.spec.default_templates.get(task, "default")

    def availability(self, variant: VariantSpec, hardware: HardwareProfile, allow_experimental: bool) -> Availability:
        if self.spec.experimental and not allow_experimental:
            return Availability(
                runnable=False,
                visible=False,
                reason="hidden because experimental/restricted models are disabled in config",
            )
        if self.spec.requires_gpu and not hardware.gpus:
            return Availability(runnable=False, visible=False, reason="requires a CUDA GPU")
        if variant.estimated_ram_gb > hardware.ram_gb:
            return Availability(
                runnable=False,
                visible=False,
                reason=f"needs ~{variant.estimated_ram_gb:.0f} GiB RAM, only {hardware.ram_gb:.0f} GiB detected",
            )
        if self.spec.visibility_note:
            return Availability(runnable=False, visible=False, reason=self.spec.visibility_note)
        return Availability(runnable=True, visible=True, reason=None)

    @abstractmethod
    def run(self, request: RunRequest) -> RunResult:
        raise NotImplementedError

