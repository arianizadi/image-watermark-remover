from __future__ import annotations

import multiprocessing as mp
import threading
import traceback
from pathlib import Path

from core.hardware import LiveLayerMotionTracer, summarize_model_placement
from core.types import RunRequest, RunResult


MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
WATERMARK_LORA_ID = "prithivMLmods/Qwen-Image-Edit-2511-Object-Remover"


def run_qwen_image_edit(request: RunRequest) -> RunResult:
    if not request.selected_gpus:
        raise RuntimeError("Qwen Image Edit requires at least one selected CUDA GPU.")

    progress = request.progress
    inputs = [str(path) for path in request.inputs]
    gpu_ids = list(request.selected_gpus)
    chunks = _split_round_robin(inputs, gpu_ids)
    notes: list[str] = []
    progress.set_items(len(inputs), label="Images")

    if len(gpu_ids) == 1 or len(inputs) == 1:
        progress.stage("Loading Qwen image-edit pipeline")
        outputs = _process_chunk(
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
    from diffusers import DiffusionPipeline
    from diffusers.utils import load_image

    device = f"cuda:{gpu_id}"
    if queue is not None:
        queue.put({"type": "stage", "gpu_id": gpu_id, "message": "Loading pipeline"})
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    pipe.enable_sequential_cpu_offload(device=device)
    if task == "watermark_remove":
        pipe.load_lora_weights(WATERMARK_LORA_ID)
    tracer = None
    placement_stop_event = None
    placement_thread = None
    live_progress_surface = progress is not None and progress.__class__.__name__ != "NullProgress"
    if live_layer_tracing and (live_progress_surface or queue is not None):
        tracer = LiveLayerMotionTracer(pipe, offload_mode="sequential_cpu_offload")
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
        placement_lines = summarize_model_placement(pipe, offload_mode="sequential_cpu_offload")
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

            result = pipe(
                image=image,
                prompt=prompt,
                num_inference_steps=28,
            ).images[0]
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
