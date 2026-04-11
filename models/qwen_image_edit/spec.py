from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import ModelSpec, RunRequest, RunResult, VariantSpec
from models.qwen_image_edit.prompts import DEFAULT_TEMPLATE_BY_TASK
from models.qwen_image_edit.runner import run_qwen_image_edit


class QwenImageEditAdapter(BaseAdapter):
    spec = ModelSpec(
        key="qwen_image_edit",
        label="Qwen Image Edit",
        family="image-edit",
        description="Prompt-driven image editing with an optional watermark-removal LoRA.",
        tasks=("watermark_remove", "image_edit"),
        media_types=("image",),
        min_inputs=1,
        max_inputs=None,
        license_kind="apache-2.0",
        variants=(
            VariantSpec(
                key="bf16-sequential-offload",
                label="bf16 sequential offload",
                estimated_vram_gb=16,
                estimated_ram_gb=48,
                recommended_resolution=768,
                precision_or_quant="bf16",
                offload_mode="sequential_cpu_offload",
                recommended_gpu_count=1,
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        hf_repos=(
            "Qwen/Qwen-Image-Edit-2511",
            "prithivMLmods/Qwen-Image-Edit-2511-Object-Remover",
        ),
        estimated_download_gb=40.0,
    )

    def run(self, request: RunRequest) -> RunResult:
        return run_qwen_image_edit(request)

