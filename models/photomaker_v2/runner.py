from __future__ import annotations

import os
from pathlib import Path

from core.hardware import configure_model_placement_reporting
from core.types import RunRequest, RunResult
from core.hf_assets import ensure_file, ensure_snapshot, load_module_from_path, push_sys_path


NEGATIVE_PROMPT = (
    "(asymmetry, worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), "
    "open mouth, text, watermark, duplicate face"
)


def run_photomaker_v2(request: RunRequest) -> RunResult:
    progress = request.progress
    if not request.selected_gpus:
        raise RuntimeError("PhotoMaker V2 requires at least one selected CUDA GPU.")

    import cv2
    import numpy as np
    import torch
    from diffusers import EulerDiscreteScheduler, T2IAdapter
    from diffusers.utils import load_image

    progress.stage("Downloading PhotoMaker assets")
    helper_root = ensure_snapshot(
        "TencentARC/PhotoMaker-V2",
        [
            "pipeline_t2i_adapter.py",
            "face_utils.py",
            "module/__init__.py",
            "module/model_v2.py",
            "module/resampler.py",
        ],
        repo_type="space",
    )
    photomaker_ckpt = ensure_file("TencentARC/PhotoMaker-V2", "photomaker-v2.bin")

    with push_sys_path(helper_root):
        pipeline_module = load_module_from_path(
            "image_suite_photomaker_pipeline",
            helper_root / "pipeline_t2i_adapter.py",
        )
        face_utils_module = load_module_from_path(
            "image_suite_photomaker_face_utils",
            helper_root / "face_utils.py",
        )

    PhotoMakerStableDiffusionXLAdapterPipeline = pipeline_module.PhotoMakerStableDiffusionXLAdapterPipeline
    FaceAnalysis2 = face_utils_module.FaceAnalysis2
    analyze_faces = face_utils_module.analyze_faces

    progress.stage("Preparing face analysis")
    detector = FaceAnalysis2(
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection", "recognition"],
        name=os.environ.get("IMAGE_SUITE_FACE_ANALYSIS_MODEL", "buffalo_l"),
        root=str(_insightface_root(request.config.model_cache_dir)),
    )
    detector.prepare(ctx_id=0, det_size=(640, 640))

    input_id_images = [load_image(str(path)).convert("RGB") for path in request.inputs]
    id_embed_list = []
    for image in input_id_images:
        array = np.array(image)[:, :, ::-1]
        faces = analyze_faces(detector, array)
        if faces:
            id_embed_list.append(torch.from_numpy(faces[0]["embedding"]).float())
    if not id_embed_list:
        raise RuntimeError("PhotoMaker V2 could not detect any faces in the supplied identity images.")

    prompt = _ensure_trigger_word(request.prompt)
    progress.stage("Loading PhotoMaker V2 pipeline")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    device = f"cuda:{request.selected_gpus[0]}"

    adapter_kwargs = {
        "torch_dtype": dtype,
        "cache_dir": str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
    }
    if dtype == torch.float16:
        adapter_kwargs["variant"] = "fp16"
    adapter = T2IAdapter.from_pretrained(
        "TencentARC/t2i-adapter-sketch-sdxl-1.0",
        **adapter_kwargs,
    ).to(device)

    base_model = os.environ.get("IMAGE_SUITE_PHOTOMAKER_BASE_MODEL", "SG161222/RealVisXL_V4.0")
    pipe_kwargs = {
        "adapter": adapter,
        "torch_dtype": dtype,
        "use_safetensors": True,
        "cache_dir": str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
    }
    if dtype == torch.float16:
        pipe_kwargs["variant"] = "fp16"
    pipe = PhotoMakerStableDiffusionXLAdapterPipeline.from_pretrained(
        base_model,
        **pipe_kwargs,
    ).to(device)

    pipe.load_photomaker_adapter(
        str(photomaker_ckpt.parent),
        subfolder="",
        weight_name=photomaker_ckpt.name,
        trigger_word="img",
        pm_version="v2",
    )
    pipe.id_encoder.to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.fuse_lora()
    pipe.to(device)
    tracer = configure_model_placement_reporting(
        pipe,
        request.config,
        progress,
        offload_mode=request.variant.offload_mode,
    )
    try:
        num_steps = 30
        progress.set_steps(num_steps, label="PhotoMaker steps")

        def legacy_callback(step_index, _timestep, _latents):
            progress.step_update(step_index + 1)

        progress.stage("Running PhotoMaker V2")
        id_embeds = torch.stack(id_embed_list)
        generator = torch.Generator(device=device).manual_seed(42)
        start_merge_step = min(max(int(num_steps * 0.3), 1), 30)
        result = pipe(
            prompt=prompt,
            width=1024,
            height=1024,
            input_id_images=input_id_images,
            negative_prompt=NEGATIVE_PROMPT,
            num_images_per_prompt=1,
            num_inference_steps=num_steps,
            start_merge_step=start_merge_step,
            generator=generator,
            guidance_scale=5.0,
            id_embeds=id_embeds,
            callback=legacy_callback,
            callback_steps=1,
        ).images[0]

        progress.stage("Saving output")
        output_path = request.output_dir / "photomaker_v2.png"
        result.save(output_path)
    finally:
        if tracer is not None:
            tracer.close()
    notes = [
        f"Base model: {base_model}",
        "Prompts work best when the class word is followed by the PhotoMaker trigger token 'img'.",
    ]
    return RunResult(output_paths=[output_path], notes=notes)


def _ensure_trigger_word(prompt: str) -> str:
    if " img" in prompt or prompt.endswith("img"):
        return prompt
    return f"{prompt.rstrip()}, person img"


def _insightface_root(model_cache_dir: Path | None) -> Path:
    if model_cache_dir:
        return model_cache_dir / "insightface"
    return Path.home() / ".cache" / "insightface"
