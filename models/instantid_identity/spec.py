from __future__ import annotations

from core.adapters import BaseAdapter
from core.types import Availability, HardwareProfile, ModelSpec, RunRequest, RunResult, VariantSpec
from models.instantid_identity.prompts import DEFAULT_TEMPLATE_BY_TASK
from models.instantid_identity.runner import run_instantid_identity


class InstantIDIdentityAdapter(BaseAdapter):
    spec = ModelSpec(
        key="instantid_identity",
        label="InstantID",
        family="identity",
        description="Single-image identity preservation scaffold for likeness-driven generation.",
        tasks=("identity_stylize",),
        media_types=("image",),
        min_inputs=1,
        max_inputs=2,
        license_kind="apache-2.0",
        variants=(
            VariantSpec(
                key="sdxl-faceid",
                label="SDXL FaceID",
                estimated_vram_gb=18,
                estimated_ram_gb=24,
                recommended_resolution=1024,
                precision_or_quant="fp16",
                offload_mode="controlnet",
            ),
        ),
        default_templates=DEFAULT_TEMPLATE_BY_TASK,
        hf_repos=(
            "InstantX/InstantID",
            "diffusers/controlnet-canny-sdxl-1.0",
            "stabilityai/stable-diffusion-xl-base-1.0",
        ),
        estimated_download_gb=16.0,
    )

    def availability(self, variant: VariantSpec, hardware: HardwareProfile, allow_experimental: bool) -> Availability:
        availability = super().availability(variant, hardware, allow_experimental)
        if not availability.visible:
            return availability

        missing: list[str] = []
        for module_name in ("cv2", "insightface", "onnxruntime"):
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
        return run_instantid_identity(request)
