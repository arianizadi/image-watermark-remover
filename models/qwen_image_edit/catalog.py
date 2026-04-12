from __future__ import annotations

from dataclasses import dataclass


FULL_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
FULL_2509_MODEL_ID = "Qwen/Qwen-Image-Edit-2509"
WATERMARK_LORA_ID = "prithivMLmods/Qwen-Image-Edit-2511-Object-Remover"
LIGHTNING_REPO_ID = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LIGHTNING_WEIGHT_NAME = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
NUNCHAKU_REPO_ID = "nunchaku-ai/nunchaku-qwen-image-edit-2509"
NUNCHAKU_INT4_R32_FILENAME = "svdq-int4_r32-qwen-image-edit-2509.safetensors"
NUNCHAKU_INT4_R128_FILENAME = "svdq-int4_r128-qwen-image-edit-2509.safetensors"
GGUF_REPO_ID = "unsloth/Qwen-Image-Edit-2511-GGUF"
GGUF_Q3_K_S_FILENAME = "qwen-image-edit-2511-Q3_K_S.gguf"
GGUF_Q5_K_S_FILENAME = "qwen-image-edit-2511-Q5_K_S.gguf"


@dataclass(frozen=True)
class QwenBuildGuideEntry:
    label: str
    approx_size: str
    status: str
    repo_id: str
    summary: str
    variant_key: str


QWEN_BUILD_GUIDE: tuple[QwenBuildGuideEntry, ...] = (
    QwenBuildGuideEntry(
        label="Built-in full 2511",
        approx_size="~40-58 GiB repo",
        status="works in app now",
        repo_id=FULL_MODEL_ID,
        summary="Current Diffusers path with sequential CPU offload. Best compatibility, not a full-VRAM fit.",
        variant_key="bf16-sequential-offload",
    ),
    QwenBuildGuideEntry(
        label="Lightning 4-step LoRA",
        approx_size="base model + LoRA",
        status="works in app now",
        repo_id=LIGHTNING_REPO_ID,
        summary="Much faster for image_edit, but not materially smaller in VRAM because it still uses the full base model.",
        variant_key="lightning-4step-lora",
    ),
    QwenBuildGuideEntry(
        label="Nunchaku INT4 r32",
        approx_size="11.5 GiB file",
        status="install nunchaku backend",
        repo_id=NUNCHAKU_REPO_ID,
        summary="Low-VRAM quantized transformer build for image_edit. Uses the Qwen 2509 base pipeline plus the r32 INT4 file.",
        variant_key="nunchaku-int4-r32",
    ),
    QwenBuildGuideEntry(
        label="Nunchaku INT4 r128",
        approx_size="12.7 GiB file",
        status="install nunchaku backend",
        repo_id=NUNCHAKU_REPO_ID,
        summary="Higher-rank Nunchaku build for image_edit with better quality retention than r32 at a modest size increase.",
        variant_key="nunchaku-int4-r128",
    ),
    QwenBuildGuideEntry(
        label="GGUF Q3_K_S",
        approx_size="9.22 GiB file",
        status="install gguf backend",
        repo_id=GGUF_REPO_ID,
        summary="Smallest GGUF transformer option for image_edit. The app injects it into the full 2511 Diffusers pipeline at runtime.",
        variant_key="gguf-q3-k-s",
    ),
    QwenBuildGuideEntry(
        label="GGUF Q5_K_S",
        approx_size="14.3 GiB file",
        status="install gguf backend",
        repo_id=GGUF_REPO_ID,
        summary="Higher-quality GGUF transformer option for image_edit, still much smaller than the full BF16 transformer weights.",
        variant_key="gguf-q5-k-s",
    ),
)
