from __future__ import annotations

from core.hardware import configure_model_placement_reporting
from core.progress import build_diffusers_callback
from core.types import RunRequest, RunResult


MODEL_ID = "Shitao/OmniGen-v1-diffusers"


def run_omnigen_composite(request: RunRequest) -> RunResult:
    if len(request.inputs) < 2:
        raise RuntimeError("OmniGen composite needs exactly two image inputs.")
    if not request.selected_gpus:
        raise RuntimeError("OmniGen requires a CUDA GPU.")

    import torch
    from diffusers import OmniGenPipeline
    from diffusers.utils import load_image

    progress = request.progress
    device = f"cuda:{request.selected_gpus[0]}"
    progress.stage("Loading OmniGen pipeline")
    pipe = OmniGenPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
    )
    pipe.to(device)
    tracer = configure_model_placement_reporting(
        pipe,
        request.config,
        progress,
        offload_mode=request.variant.offload_mode,
    )
    try:
        progress.stage("Preparing reference images")
        images = [load_image(str(path)) for path in request.inputs[:2]]
        callback = build_diffusers_callback(progress, total_steps=50, label="OmniGen steps")
        progress.stage("Running OmniGen composite")
        result = pipe(
            prompt=request.prompt,
            input_images=images,
            num_inference_steps=50,
            guidance_scale=2.5,
            img_guidance_scale=1.6,
            max_input_image_size=request.variant.recommended_resolution,
            use_input_image_size_as_output=True,
            callback_on_step_end=callback,
        ).images[0]

        progress.stage("Saving output")
        output_path = request.output_dir / "omnigen_composite.png"
        result.save(output_path)
    finally:
        if tracer is not None:
            tracer.close()

    notes: list[str] = []
    if len(request.selected_gpus) > 1:
        notes.append("OmniGen currently uses only the first selected GPU.")
    return RunResult(output_paths=[output_path], notes=notes)
