from __future__ import annotations

import os
from pathlib import Path

from core.hardware import configure_model_placement_reporting
from core.types import RunRequest, RunResult
from core.hf_assets import ensure_file, ensure_snapshot, load_module_from_path, push_sys_path
from core.progress import build_diffusers_callback


NEGATIVE_PROMPT = (
    "(lowres, low quality, worst quality:1.2), text, watermark, frame, deformed, ugly, "
    "blurry, out of focus, duplicate face, distorted anatomy"
)


def run_instantid_identity(request: RunRequest) -> RunResult:
    progress = request.progress
    if not request.selected_gpus:
        raise RuntimeError("InstantID requires at least one selected CUDA GPU.")

    import cv2
    import numpy as np
    import torch
    from diffusers import EulerDiscreteScheduler
    from diffusers.models import ControlNetModel
    from diffusers.utils import load_image
    from insightface.app import FaceAnalysis

    progress.stage("Downloading InstantID assets")
    helper_root = ensure_snapshot(
        "InstantX/InstantID",
        [
            "pipeline_stable_diffusion_xl_instantid_full.py",
            "ip_adapter/attention_processor.py",
            "ip_adapter/resampler.py",
            "ip_adapter/utils.py",
        ],
        repo_type="space",
    )
    face_adapter_path = ensure_file("InstantX/InstantID", "ip-adapter.bin")

    with push_sys_path(helper_root):
        pipeline_module = load_module_from_path(
            "image_suite_instantid_pipeline",
            helper_root / "pipeline_stable_diffusion_xl_instantid_full.py",
        )

    StableDiffusionXLInstantIDPipeline = pipeline_module.StableDiffusionXLInstantIDPipeline
    draw_kps = pipeline_module.draw_kps

    progress.stage("Preparing face analysis")
    face_app = FaceAnalysis(
        name=os.environ.get("IMAGE_SUITE_FACE_ANALYSIS_MODEL", "buffalo_l"),
        root=str(_insightface_root(request.config.model_cache_dir)),
        providers=["CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    source_image = load_image(str(request.inputs[0])).convert("RGB")
    source_faces = face_app.get(cv2.cvtColor(np.array(source_image), cv2.COLOR_RGB2BGR))
    if not source_faces:
        raise RuntimeError("InstantID could not find a face in the first input image.")
    face_info = max(source_faces, key=lambda item: (item["bbox"][2] - item["bbox"][0]) * (item["bbox"][3] - item["bbox"][1]))
    face_emb = face_info["embedding"]
    face_kps = draw_kps(source_image, face_info["kps"])

    progress.stage("Loading InstantID pipeline")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    identity_controlnet = ControlNetModel.from_pretrained(
        "InstantX/InstantID",
        subfolder="ControlNetModel",
        torch_dtype=dtype,
        cache_dir=str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
    )

    controlnets = [identity_controlnet]
    control_images = [face_kps]
    control_scales: list[float] = [0.8]

    if len(request.inputs) > 1:
        canny_controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=dtype,
            cache_dir=str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
        )
        controlnets.append(canny_controlnet)
        control_images.append(_get_canny_image(load_image(str(request.inputs[1])).convert("RGB"), cv2))
        control_scales.append(0.35)

    base_model = os.environ.get("IMAGE_SUITE_INSTANTID_BASE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
    pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
        base_model,
        controlnet=controlnets if len(controlnets) > 1 else controlnets[0],
        torch_dtype=dtype,
        cache_dir=str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
        safety_checker=None,
        feature_extractor=None,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    device = f"cuda:{request.selected_gpus[0]}"
    pipe.to(device)
    pipe.load_ip_adapter_instantid(str(face_adapter_path))
    pipe.set_ip_adapter_scale(0.8)
    tracer = configure_model_placement_reporting(
        pipe,
        request.config,
        progress,
        offload_mode=request.variant.offload_mode,
    )
    try:
        progress.stage("Running InstantID denoising")
        callback = build_diffusers_callback(progress, total_steps=30, label="InstantID steps")
        image = pipe(
            prompt=request.prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image_embeds=face_emb,
            image=control_images if len(control_images) > 1 else control_images[0],
            controlnet_conditioning_scale=control_scales if len(control_scales) > 1 else control_scales[0],
            num_inference_steps=30,
            guidance_scale=5.0,
            callback_on_step_end=callback,
        ).images[0]

        progress.stage("Saving output")
        output_path = request.output_dir / "instantid_identity.png"
        image.save(output_path)
    finally:
        if tracer is not None:
            tracer.close()
    notes = [
        f"Base model: {base_model}",
        "If likeness is weak, try a tighter face crop or a cleaner portrait as the first input.",
    ]
    return RunResult(output_paths=[output_path], notes=notes)


def _get_canny_image(image, cv2_module):
    import numpy as np
    edges = cv2_module.Canny(cv2_module.cvtColor(np.array(image), cv2_module.COLOR_RGB2BGR), 100, 200)
    from PIL import Image

    return Image.fromarray(edges, "L")


def _insightface_root(model_cache_dir: Path | None) -> Path:
    if model_cache_dir:
        return model_cache_dir / "insightface"
    return Path.home() / ".cache" / "insightface"
