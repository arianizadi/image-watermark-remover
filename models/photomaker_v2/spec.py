from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import Availability, HardwareProfile, ModelSpec, RunRequest, RunResult, VariantSpec
from models.photomaker_v2.prompts import DEFAULT_TEMPLATE_BY_TASK
from models.photomaker_v2.runner import run_photomaker_v2


class PhotoMakerV2Adapter(BaseAdapter):
    spec = ModelSpec(
        key="photomaker_v2",
        label="PhotoMaker V2",
        family="identity",
        description="Multi-reference identity stylization scaffold for one or a few portrait images.",
        tasks=("identity_stylize",),
        media_types=("image",),
        min_inputs=1,
        max_inputs=4,
        license_kind="apache-2.0",
        variants=(
            VariantSpec(
                key="portrait-xl",
                label="portrait xl",
                estimated_vram_gb=20,
                estimated_ram_gb=24,
                recommended_resolution=1024,
                precision_or_quant="fp16",
                offload_mode="adapter",
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        hf_repos=(
            "TencentARC/PhotoMaker-V2",
            "TencentARC/t2i-adapter-sketch-sdxl-1.0",
            "SG161222/RealVisXL_V4.0",
        ),
        estimated_download_gb=18.0,
    )

    def availability(self, variant: VariantSpec, hardware: HardwareProfile, allow_experimental: bool) -> Availability:
        availability = super().availability(variant, hardware, allow_experimental)
        if not availability.visible:
            return availability

        missing: list[str] = []
        for module_name in ("cv2", "insightface", "onnxruntime", "einops"):
            try:
                __import__(module_name)
            except Exception:
                missing.append(module_name)
        if missing:
            joined = ", ".join(missing)
            return Availability(
                runnable=False,
                visible=False,
                reason=f"missing optional dependencies: {joined}. Install requirements.txt first.",
            )
        return availability

    def run(self, request: RunRequest) -> RunResult:
        return run_photomaker_v2(request)
