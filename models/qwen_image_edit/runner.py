from __future__ import annotations

import multiprocessing as mp
import inspect
import threading
import traceback
from pathlib import Path

from core.hf_assets import ensure_file
from core.hardware import LiveLayerMotionTracer, summarize_model_placement
from core.types import RunRequest, RunResult
from models.qwen_image_edit.catalog import (
    FULL_2509_MODEL_ID,
    FULL_MODEL_ID,
    GGUF_Q3_K_S_FILENAME,
    GGUF_Q5_K_S_FILENAME,
    GGUF_REPO_ID,
    LIGHTNING_REPO_ID,
    LIGHTNING_WEIGHT_NAME,
    NUNCHAKU_INT4_R128_FILENAME,
    NUNCHAKU_INT4_R32_FILENAME,
    NUNCHAKU_REPO_ID,
    WATERMARK_LORA_ID,
)


def run_qwen_image_edit(request: RunRequest) -> RunResult:
    if not request.selected_gpus:
        raise RuntimeError("Qwen Image Edit requires at least one selected CUDA GPU.")

    progress = request.progress
    inputs = [str(path) for path in request.inputs]
    gpu_ids = list(request.selected_gpus)
    chunks = _split_round_robin(inputs, gpu_ids)
    notes: list[str] = []
    progress.set_items(len(inputs), label="Images")
    if request.variant.key == "lightning-4step-lora":
        notes.append("Lightning uses a 4-step distilled LoRA on top of the full Qwen 2511 base model.")
        notes.append("It is faster for image_edit, but it is not a true low-VRAM replacement for GGUF or Nunchaku builds.")
        if request.task == "watermark_remove":
            notes.append("Watermark remove still uses the standard remover LoRA path; Lightning is ignored for that task.")

    if len(gpu_ids) == 1 or len(inputs) == 1:
        progress.stage("Loading Qwen image-edit pipeline")
        outputs = _process_chunk(
            variant_key=request.variant.key,
            gpu_id=gpu_ids[0],
            image_paths=chunks[gpu_ids[0]],
            output_dir=request.output_dir,
            task=request.task,
            prompt=request.prompt,
            max_side=request.variant.recommended_resolution,
            cache_dir=request.config.model_cache_dir,
            progress=request.progress,
            live_layer_tracing=request.config.enable_live_layer_tracing,
        )
    else:
        progress.stage("Launching multi-GPU workers")
        outputs = _process_multi_gpu(
            variant_key=request.variant.key,
            chunks=chunks,
            output_dir=request.output_dir,
            task=request.task,
            prompt=request.prompt,
            max_side=request.variant.recommended_resolution,
            cache_dir=request.config.model_cache_dir,
            progress=request.progress,
            live_layer_tracing=request.config.enable_live_layer_tracing,
        )
        notes.append(f"Distributed {len(inputs)} image(s) across GPUs {gpu_ids}.")

    return RunResult(output_paths=outputs, notes=notes)


def _process_multi_gpu(
    variant_key: str,
    chunks: dict[int, list[str]],
    output_dir: Path,
    task: str,
    prompt: str,
    max_side: int,
    cache_dir: Path | None,
    progress,
    live_layer_tracing: bool,
) -> list[Path]:
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes: list[mp.Process] = []

    for gpu_id, image_paths in chunks.items():
        if not image_paths:
            continue
        process = context.Process(
            target=_worker_entry,
            args=(
                gpu_id,
                image_paths,
                variant_key,
                str(output_dir),
                task,
                prompt,
                max_side,
                str(cache_dir) if cache_dir else None,
                live_layer_tracing,
                queue,
            ),
        )
        process.start()
        processes.append(process)

    outputs: list[Path] = []
    errors: list[str] = []
    active_workers = len(processes)
    while active_workers:
        payload = queue.get()
        event_type = payload["type"]
        if event_type == "item_done":
            outputs.append(Path(payload["path"]))
            progress.item_advance(detail=f"GPU {payload['gpu_id']} finished {payload['name']}")
        elif event_type == "stage":
            progress.stage(payload["message"], detail=f"GPU {payload['gpu_id']}")
        elif event_type == "placement":
            progress.set_placement_summary(payload["lines"])
        elif event_type == "worker_done":
            active_workers -= 1
        elif event_type == "error":
            errors.append(payload["error"])
            active_workers -= 1

    for process in processes:
        process.join()

    if errors:
        raise RuntimeError("\n\n".join(errors))
    return sorted(outputs)


def _worker_entry(
    gpu_id: int,
    image_paths: list[str],
    variant_key: str,
    output_dir: str,
    task: str,
    prompt: str,
    max_side: int,
    cache_dir: str | None,
    live_layer_tracing: bool,
    queue: mp.Queue,
) -> None:
    try:
        _process_chunk(
            variant_key=variant_key,
            gpu_id=gpu_id,
            image_paths=image_paths,
            output_dir=Path(output_dir),
            task=task,
            prompt=prompt,
            max_side=max_side,
            cache_dir=Path(cache_dir) if cache_dir else None,
            progress=None,
            live_layer_tracing=live_layer_tracing,
            queue=queue,
        )
        queue.put({"type": "worker_done", "gpu_id": gpu_id})
    except Exception:
        queue.put({"type": "error", "gpu_id": gpu_id, "error": traceback.format_exc()})


def _process_chunk(
    variant_key: str,
    gpu_id: int,
    image_paths: list[str],
    output_dir: Path,
    task: str,
    prompt: str,
    max_side: int,
    cache_dir: Path | None,
    progress,
    live_layer_tracing: bool = False,
    queue: mp.Queue | None = None,
) -> list[Path]:
    import torch
    from diffusers.utils import load_image

    variant_config = _resolve_qwen_variant(variant_key=variant_key, task=task)
    device = f"cuda:{gpu_id}"
    if queue is not None:
        queue.put({"type": "stage", "gpu_id": gpu_id, "message": "Loading pipeline"})
    pipe = _load_qwen_pipeline(variant_config=variant_config, task=task, device=device, cache_dir=cache_dir, torch_module=torch)
    placement_mode = str(variant_config["placement_mode"])
    tracer = None
    placement_stop_event = None
    placement_thread = None
    live_progress_surface = progress is not None and progress.__class__.__name__ != "NullProgress"
    if live_layer_tracing and (live_progress_surface or queue is not None):
        tracer = LiveLayerMotionTracer(pipe, offload_mode=placement_mode)
        placement_lines = tracer.snapshot_lines()
        if live_progress_surface:
            progress.set_placement_provider(tracer.snapshot_lines)
            progress.set_placement_summary(placement_lines)
        if queue is not None:
            queue.put({"type": "placement", "gpu_id": gpu_id, "lines": [f"worker gpu {gpu_id}"] + placement_lines})
            placement_stop_event = threading.Event()
            placement_thread = threading.Thread(
                target=_emit_live_placement_updates,
                args=(queue, gpu_id, tracer, placement_stop_event),
                daemon=True,
            )
            placement_thread.start()
    else:
        placement_lines = summarize_model_placement(pipe, offload_mode=placement_mode)
        if progress is not None:
            progress.set_placement_provider(None)
            progress.set_placement_summary(placement_lines)
        if queue is not None:
            queue.put({"type": "placement", "gpu_id": gpu_id, "lines": [f"worker gpu {gpu_id}"] + placement_lines})

    output_paths: list[Path] = []
    try:
        for raw_path in image_paths:
            input_path = Path(raw_path)
            if progress is not None:
                progress.stage("Editing image", detail=input_path.name)
            image = load_image(str(input_path))
            width, height = image.size
            if max(width, height) > max_side:
                scale = max_side / max(width, height)
                image = image.resize((int(width * scale), int(height * scale)))

            result = pipe(**_build_qwen_call_kwargs(pipe, variant_config, image=image, prompt=prompt)).images[0]
            suffix = "clean" if task == "watermark_remove" else "edit"
            output_path = output_dir / f"{input_path.stem}_{suffix}.png"
            result.save(output_path)
            output_paths.append(output_path)
            if progress is not None:
                progress.item_advance(detail=f"Saved {output_path.name}")
            if queue is not None:
                queue.put(
                    {
                        "type": "item_done",
                        "gpu_id": gpu_id,
                        "name": input_path.name,
                        "path": str(output_path),
                    }
                )
    finally:
        if placement_stop_event is not None:
            placement_stop_event.set()
        if placement_thread is not None:
            placement_thread.join(timeout=0.5)
        if tracer is not None:
            tracer.close()

    return output_paths


def _emit_live_placement_updates(queue: mp.Queue, gpu_id: int, tracer: LiveLayerMotionTracer, stop_event: threading.Event) -> None:
    while not stop_event.wait(0.5):
        queue.put(
            {
                "type": "placement",
                "gpu_id": gpu_id,
                "lines": [f"worker gpu {gpu_id}"] + tracer.snapshot_lines(),
            }
        )


def _split_round_robin(inputs: list[str], gpu_ids: list[int]) -> dict[int, list[str]]:
    chunks = {gpu_id: [] for gpu_id in gpu_ids}
    for index, input_path in enumerate(inputs):
        gpu_id = gpu_ids[index % len(gpu_ids)]
        chunks[gpu_id].append(input_path)
    return chunks


def _resolve_qwen_variant(variant_key: str | None, task: str) -> dict[str, object]:
    if variant_key == "lightning-4step-lora" and task != "watermark_remove":
        return {
            "backend": "diffusers",
            "model_id": FULL_MODEL_ID,
            "lightning": True,
            "steps": 4,
            "true_cfg_scale": 1.0,
            "placement_mode": "sequential_cpu_offload",
        }
    if variant_key == "nunchaku-int4-r32":
        return {
            "backend": "nunchaku",
            "model_id": FULL_2509_MODEL_ID,
            "quant_filename": NUNCHAKU_INT4_R32_FILENAME,
            "steps": 40,
            "true_cfg_scale": 4.0,
            "placement_mode": "nunchaku_transformer_offload",
        }
    if variant_key == "nunchaku-int4-r128":
        return {
            "backend": "nunchaku",
            "model_id": FULL_2509_MODEL_ID,
            "quant_filename": NUNCHAKU_INT4_R128_FILENAME,
            "steps": 40,
            "true_cfg_scale": 4.0,
            "placement_mode": "nunchaku_transformer_offload",
        }
    if variant_key == "gguf-q3-k-s":
        return {
            "backend": "gguf",
            "model_id": FULL_MODEL_ID,
            "quant_filename": GGUF_Q3_K_S_FILENAME,
            "steps": 28,
            "true_cfg_scale": 4.0,
            "placement_mode": "sequential_cpu_offload",
        }
    if variant_key == "gguf-q5-k-s":
        return {
            "backend": "gguf",
            "model_id": FULL_MODEL_ID,
            "quant_filename": GGUF_Q5_K_S_FILENAME,
            "steps": 28,
            "true_cfg_scale": 4.0,
            "placement_mode": "sequential_cpu_offload",
        }
    return {
        "backend": "diffusers",
        "model_id": FULL_MODEL_ID,
        "lightning": False,
        "steps": 28,
        "true_cfg_scale": 4.0,
        "placement_mode": "sequential_cpu_offload",
    }


def _load_qwen_pipeline(variant_config: dict[str, object], task: str, device: str, cache_dir: Path | None, torch_module):
    backend = str(variant_config["backend"])
    if backend == "nunchaku":
        pipe = _load_nunchaku_pipeline(variant_config, device=device, cache_dir=cache_dir, torch_module=torch_module)
    elif backend == "gguf":
        pipe = _load_gguf_pipeline(variant_config, device=device, cache_dir=cache_dir, torch_module=torch_module)
    else:
        pipe = _load_diffusers_pipeline(variant_config, device=device, cache_dir=cache_dir, torch_module=torch_module)

    if task == "watermark_remove":
        pipe.load_lora_weights(WATERMARK_LORA_ID)
    if variant_config.get("lightning"):
        load_kwargs = {"weight_name": LIGHTNING_WEIGHT_NAME}
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(cache_dir)
        pipe.load_lora_weights(LIGHTNING_REPO_ID, **load_kwargs)
        if hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora()
    return pipe


def _load_diffusers_pipeline(variant_config: dict[str, object], device: str, cache_dir: Path | None, torch_module):
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        str(variant_config["model_id"]),
        torch_dtype=torch_module.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


def _load_nunchaku_pipeline(variant_config: dict[str, object], device: str, cache_dir: Path | None, torch_module):
    from diffusers import DiffusionPipeline

    try:
        from nunchaku import NunchakuQwenImageTransformer2DModel
    except ImportError as exc:
        try:
            from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel
        except ImportError:
            raise RuntimeError(
                "Nunchaku backend is not installed. Install the official wheel from nunchaku.tech, not the unrelated PyPI package."
            ) from exc

    quant_path = ensure_file(NUNCHAKU_REPO_ID, str(variant_config["quant_filename"]))
    transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(str(quant_path))
    pipe = DiffusionPipeline.from_pretrained(
        str(variant_config["model_id"]),
        transformer=transformer,
        torch_dtype=torch_module.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    if hasattr(transformer, "set_offload"):
        transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
    if hasattr(pipe, "_exclude_from_cpu_offload") and "transformer" not in pipe._exclude_from_cpu_offload:
        pipe._exclude_from_cpu_offload.append("transformer")
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


def _load_gguf_pipeline(variant_config: dict[str, object], device: str, cache_dir: Path | None, torch_module):
    from diffusers import DiffusionPipeline, GGUFQuantizationConfig, QwenImageTransformer2DModel

    quant_path = ensure_file(GGUF_REPO_ID, str(variant_config["quant_filename"]))
    transformer = QwenImageTransformer2DModel.from_single_file(
        str(quant_path),
        config=FULL_MODEL_ID,
        subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch_module.bfloat16),
        torch_dtype=torch_module.bfloat16,
    )
    pipe = DiffusionPipeline.from_pretrained(
        str(variant_config["model_id"]),
        transformer=transformer,
        torch_dtype=torch_module.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


def _build_qwen_call_kwargs(pipe, variant_config: dict[str, object], image, prompt: str) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "image": image,
        "prompt": prompt,
        "num_inference_steps": variant_config["steps"],
    }
    try:
        params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        params = {}
    if "negative_prompt" in params:
        kwargs["negative_prompt"] = " "
    if "guidance_scale" in params:
        kwargs["guidance_scale"] = 1.0
    if "true_cfg_scale" in params:
        kwargs["true_cfg_scale"] = variant_config["true_cfg_scale"]
    return kwargs
