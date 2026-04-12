from __future__ import annotations

from core.adapters import BaseAdapter
from core.hardware import recommend_gpu_ids
from core.types import AppConfig, CandidateModel, HardwareProfile
from models.instantid_identity.spec import InstantIDIdentityAdapter
from models.ltx23_video.spec import LTX23VideoAdapter
from models.omnigen_composite.spec import OmniGenCompositeAdapter
from models.photomaker_v2.spec import PhotoMakerV2Adapter
from models.qwen_image_edit.spec import QwenImageEditAdapter


def build_registry() -> list[BaseAdapter]:
    return [
        QwenImageEditAdapter(),
        OmniGenCompositeAdapter(),
        InstantIDIdentityAdapter(),
        PhotoMakerV2Adapter(),
        LTX23VideoAdapter(),
    ]


def list_candidates(
    task: str,
    hardware: HardwareProfile,
    config: AppConfig,
    adapters: list[BaseAdapter],
) -> tuple[list[CandidateModel], list[str]]:
    candidates: list[CandidateModel] = []
    hidden: list[str] = []

    for index, adapter in enumerate(adapters):
        if task not in adapter.spec.tasks:
            continue
        for variant in adapter.spec.variants:
            if not adapter.supports_variant_for_task(task, variant):
                continue
            availability = adapter.availability(variant, hardware, config.allow_experimental_models)
            if not availability.visible or not availability.runnable:
                hidden.append(f"{adapter.spec.label}/{variant.label}: {availability.reason}")
                continue
            recommended_gpus, reasons = recommend_gpu_ids(
                hardware,
                config,
                min_free_vram_gb=variant.estimated_vram_gb,
                count=variant.recommended_gpu_count,
            )
            if not recommended_gpus and adapter.spec.requires_gpu:
                hidden.append(
                    f"{adapter.spec.label}/{variant.label}: no free GPU meets ~{variant.estimated_vram_gb:.0f} GiB VRAM requirement"
                )
                hidden.extend(reasons)
                continue
            candidates.append(
                CandidateModel(
                    model_key=adapter.spec.key,
                    label=adapter.spec.label,
                    adapter_family=adapter.spec.family,
                    variant=variant,
                    reason=availability.reason,
                    adapter_index=index,
                )
            )

    candidates.sort(key=lambda item: (item.variant.estimated_vram_gb, item.label))
    return candidates, hidden


def get_adapter_by_key(adapters: list[BaseAdapter], key: str) -> BaseAdapter:
    for adapter in adapters:
        if adapter.spec.key == key:
            return adapter
    raise KeyError(f"Unknown model key: {key}")
