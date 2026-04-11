from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import ModelSpec, RunRequest, RunResult, VariantSpec
from models.ltx23_video.prompts import DEFAULT_TEMPLATE_BY_TASK
from models.ltx23_video.runner import run_ltx23_video


class LTX23VideoAdapter(BaseAdapter):
    spec = ModelSpec(
        key="ltx23_video",
        label="LTX-2.3",
        family="image-to-video",
        description="Image-to-video generation with the LTX-2.3 family through a Diffusers-format checkpoint.",
        tasks=("image_to_video",),
        media_types=("image",),
        min_inputs=1,
        max_inputs=1,
        license_kind="ltx-2-community-license-agreement",
        variants=(
            VariantSpec(
                key="i2v-512x768",
                label="i2v 512x768",
                estimated_vram_gb=24,
                estimated_ram_gb=32,
                recommended_resolution=768,
                precision_or_quant="bf16",
                offload_mode="vae_tiling",
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        supports_video=True,
        experimental=True,
        hf_repos=("Lightricks/LTX-2.3", "Lightricks/LTX-Video"),
        estimated_download_gb=24.0,
    )

    def run(self, request: RunRequest) -> RunResult:
        return run_ltx23_video(request)

