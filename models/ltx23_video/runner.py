from __future__ import annotations

import os

from core.hf_assets import ensure_file
from core.hardware import configure_model_placement_reporting
from core.progress import build_diffusers_callback
from core.types import RunRequest, RunResult


MODEL_ID = os.environ.get("IMAGE_SUITE_LTX23_MODEL_ID", "Lightricks/LTX-2.3")
FALLBACK_MODEL_ID = os.environ.get("IMAGE_SUITE_LTX_FALLBACK_MODEL_ID", "Lightricks/LTX-Video")
WEIGHT_NAME = os.environ.get("IMAGE_SUITE_LTX23_WEIGHT_NAME", "ltx-2.3-22b-distilled.safetensors")
NEGATIVE_PROMPT = "worst quality, blurry, jittery, distorted, warped motion"


def run_ltx23_video(request: RunRequest) -> RunResult:
    if not request.selected_gpus:
        raise RuntimeError("LTX-2.3 requires at least one selected CUDA GPU.")

    import torch
    from diffusers import LTXImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    device = f"cuda:{request.selected_gpus[0]}"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    progress = request.progress
    progress.stage("Loading LTX video pipeline")
    notes: list[str] = []

    try:
        checkpoint_path = ensure_file(MODEL_ID, WEIGHT_NAME)
        pipe = LTXImageToVideoPipeline.from_single_file(
            str(checkpoint_path),
            torch_dtype=dtype,
        )
        notes.append(f"Loaded single-file checkpoint {MODEL_ID}:{WEIGHT_NAME}")
    except Exception as exc:
        pipe = LTXImageToVideoPipeline.from_pretrained(
            FALLBACK_MODEL_ID,
            torch_dtype=dtype,
            cache_dir=str(request.config.model_cache_dir) if request.config.model_cache_dir else None,
        )
        notes.append(
            f"Fell back to {FALLBACK_MODEL_ID} because this Diffusers build could not load {MODEL_ID} directly ({exc})."
        )

    pipe.to(device)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    tracer = configure_model_placement_reporting(
        pipe,
        request.config,
        progress,
        offload_mode=request.variant.offload_mode,
    )
    try:
        image = load_image(str(request.inputs[0]))
        progress.stage("Running video generation")
        callback = build_diffusers_callback(progress, total_steps=8, label="LTX steps")
        result = pipe(
            image=image,
            prompt=request.prompt,
            negative_prompt=NEGATIVE_PROMPT,
            height=512,
            width=request.variant.recommended_resolution,
            num_frames=121,
            frame_rate=24.0,
            num_inference_steps=8,
            guidance_scale=1.0,
            callback_on_step_end=callback,
        )

        frames = result.frames[0]
        progress.stage("Encoding mp4")
        output_path = request.output_dir / "ltx23_video.mp4"
        export_to_video(frames, str(output_path), fps=24)
    finally:
        if tracer is not None:
            tracer.close()

    if len(request.selected_gpus) > 1:
        notes.append("LTX-2.3 currently uses only the first selected GPU.")
    return RunResult(output_paths=[output_path], notes=notes)
