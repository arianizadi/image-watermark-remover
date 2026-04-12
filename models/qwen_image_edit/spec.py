from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import Availability, HFDownloadSpec, ModelSpec, RunRequest, RunResult, VariantSpec
from models.qwen_image_edit.backends import qwen_backend_install_hint, qwen_backend_ready
from models.qwen_image_edit.catalog import (
    FULL_2509_MODEL_ID,
    FULL_MODEL_ID,
    GGUF_Q3_K_S_FILENAME,
    GGUF_Q5_K_S_FILENAME,
    GGUF_REPO_ID,
    LIGHTNING_REPO_ID,
    NUNCHAKU_INT4_R128_FILENAME,
    NUNCHAKU_INT4_R32_FILENAME,
    NUNCHAKU_REPO_ID,
    WATERMARK_LORA_ID,
)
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
                label="full 2511 offload",
                estimated_vram_gb=16,
                estimated_ram_gb=48,
                recommended_resolution=768,
                precision_or_quant="bf16",
                offload_mode="sequential_cpu_offload",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="lightning-4step-lora",
                label="lightning 4-step",
                estimated_vram_gb=16,
                estimated_ram_gb=48,
                recommended_resolution=768,
                precision_or_quant="bf16 lora",
                offload_mode="sequential_cpu_offload",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="nunchaku-int4-r32",
                label="nunchaku int4 r32",
                estimated_vram_gb=6,
                estimated_ram_gb=32,
                recommended_resolution=768,
                precision_or_quant="int4 r32",
                offload_mode="nunchaku_transformer_offload",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="nunchaku-int4-r128",
                label="nunchaku int4 r128",
                estimated_vram_gb=7,
                estimated_ram_gb=36,
                recommended_resolution=768,
                precision_or_quant="int4 r128",
                offload_mode="nunchaku_transformer_offload",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="gguf-q3-k-s",
                label="gguf q3_k_s",
                estimated_vram_gb=8,
                estimated_ram_gb=24,
                recommended_resolution=768,
                precision_or_quant="gguf q3_k_s",
                offload_mode="sequential_cpu_offload",
                recommended_gpu_count=1,
            ),
            VariantSpec(
                key="gguf-q5-k-s",
                label="gguf q5_k_s",
                estimated_vram_gb=10,
                estimated_ram_gb=28,
                recommended_resolution=768,
                precision_or_quant="gguf q5_k_s",
                offload_mode="sequential_cpu_offload",
                recommended_gpu_count=1,
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        hf_repos=(
            FULL_MODEL_ID,
            FULL_2509_MODEL_ID,
            WATERMARK_LORA_ID,
            LIGHTNING_REPO_ID,
            NUNCHAKU_REPO_ID,
            GGUF_REPO_ID,
        ),
        estimated_download_gb=40.0,
    )

    def run(self, request: RunRequest) -> RunResult:
        return run_qwen_image_edit(request)

    def supports_variant_for_task(self, task: str, variant: VariantSpec) -> bool:
        if task == "watermark_remove" and variant.key != "bf16-sequential-offload":
            return False
        return True

    def availability(self, variant: VariantSpec, hardware, allow_experimental: bool) -> Availability:
        base = super().availability(variant, hardware, allow_experimental)
        if not base.runnable or not base.visible:
            return base
        if not qwen_backend_ready(variant.key):
            return Availability(
                runnable=False,
                visible=False,
                reason=qwen_backend_install_hint(variant.key) or "optional backend not installed",
            )
        return base

    def get_hf_repos(self, variant: VariantSpec | None = None, task: str | None = None) -> tuple[str, ...]:
        if task == "watermark_remove":
            return (FULL_MODEL_ID, WATERMARK_LORA_ID)
        if variant and variant.key == "lightning-4step-lora":
            return (FULL_MODEL_ID, LIGHTNING_REPO_ID)
        if variant and variant.key.startswith("nunchaku-"):
            return (FULL_2509_MODEL_ID, NUNCHAKU_REPO_ID)
        if variant and variant.key.startswith("gguf-"):
            return (FULL_MODEL_ID, GGUF_REPO_ID)
        return (FULL_MODEL_ID,)

    def get_hf_downloads(self, variant: VariantSpec | None = None, task: str | None = None) -> tuple[HFDownloadSpec, ...]:
        if task == "watermark_remove":
            return (
                HFDownloadSpec(repo_id=FULL_MODEL_ID),
                HFDownloadSpec(repo_id=WATERMARK_LORA_ID),
            )
        if variant and variant.key == "lightning-4step-lora":
            return (
                HFDownloadSpec(repo_id=FULL_MODEL_ID),
                HFDownloadSpec(repo_id=LIGHTNING_REPO_ID),
            )
        if variant and variant.key == "nunchaku-int4-r32":
            return (
                HFDownloadSpec(repo_id=FULL_2509_MODEL_ID),
                HFDownloadSpec(repo_id=NUNCHAKU_REPO_ID, filenames=(NUNCHAKU_INT4_R32_FILENAME,)),
            )
        if variant and variant.key == "nunchaku-int4-r128":
            return (
                HFDownloadSpec(repo_id=FULL_2509_MODEL_ID),
                HFDownloadSpec(repo_id=NUNCHAKU_REPO_ID, filenames=(NUNCHAKU_INT4_R128_FILENAME,)),
            )
        if variant and variant.key == "gguf-q3-k-s":
            return (
                HFDownloadSpec(repo_id=FULL_MODEL_ID),
                HFDownloadSpec(repo_id=GGUF_REPO_ID, filenames=(GGUF_Q3_K_S_FILENAME,)),
            )
        if variant and variant.key == "gguf-q5-k-s":
            return (
                HFDownloadSpec(repo_id=FULL_MODEL_ID),
                HFDownloadSpec(repo_id=GGUF_REPO_ID, filenames=(GGUF_Q5_K_S_FILENAME,)),
            )
        return (HFDownloadSpec(repo_id=FULL_MODEL_ID),)

    def get_estimated_download_gb(self, variant: VariantSpec | None = None, task: str | None = None) -> float:
        if task != "watermark_remove" and variant and variant.key == "lightning-4step-lora":
            return 41.0
        if variant and variant.key == "nunchaku-int4-r32":
            return 34.0
        if variant and variant.key == "nunchaku-int4-r128":
            return 35.5
        if variant and variant.key == "gguf-q3-k-s":
            return 31.0
        if variant and variant.key == "gguf-q5-k-s":
            return 36.0
        return self.spec.estimated_download_gb
