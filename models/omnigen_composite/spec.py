from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import ModelSpec, RunRequest, RunResult, VariantSpec
from models.omnigen_composite.prompts import DEFAULT_TEMPLATE_BY_TASK
from models.omnigen_composite.runner import run_omnigen_composite


class OmniGenCompositeAdapter(BaseAdapter):
    spec = ModelSpec(
        key="omnigen_composite",
        label="OmniGen",
        family="multi-image",
        description="Multi-image composition and instruction following for two reference images.",
        tasks=("image_composite_two_refs",),
        media_types=("image",),
        min_inputs=2,
        max_inputs=2,
        license_kind="apache-2.0",
        variants=(
            VariantSpec(
                key="balanced-512",
                label="balanced 512",
                estimated_vram_gb=14,
                estimated_ram_gb=24,
                recommended_resolution=512,
                precision_or_quant="bf16",
                offload_mode="none",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="quality-1024",
                label="quality 1024",
                estimated_vram_gb=17,
                estimated_ram_gb=32,
                recommended_resolution=1024,
                precision_or_quant="bf16",
                offload_mode="none",
                recommended_gpu_count=1,
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        hf_repos=("Shitao/OmniGen-v1-diffusers",),
        estimated_download_gb=15.0,
    )

    def run(self, request: RunRequest) -> RunResult:
        return run_omnigen_composite(request)

