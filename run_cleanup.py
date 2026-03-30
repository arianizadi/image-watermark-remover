import sys
import os
import glob
import torch
import torch.multiprocessing as mp
from diffusers import DiffusionPipeline
from diffusers.utils import load_image


PROMPT = (
    "Remove all watermarks, text overlays, diagonal white lines, and logos "
    "from the image while preserving the background and remaining elements "
    "maintaining realism and original details."
)

MIN_FREE_VRAM_GIB = 16  # Minimum free VRAM (GiB) required per GPU


def get_available_gpus(min_free_gib=MIN_FREE_VRAM_GIB):
    """Return list of GPU IDs that have at least `min_free_gib` GiB free VRAM."""
    min_free_bytes = min_free_gib * (1024 ** 3)
    total_gpus = torch.cuda.device_count()
    if total_gpus == 0:
        return []

    available = []
    for device_id in range(total_gpus):
        free, total = torch.cuda.mem_get_info(device_id)
        free_gib = free / (1024 ** 3)
        total_gib = total / (1024 ** 3)
        if free >= min_free_bytes:
            print(f"  GPU {device_id}: {free_gib:.1f}/{total_gib:.1f} GiB free -- SELECTED")
            available.append(device_id)
        else:
            print(f"  GPU {device_id}: {free_gib:.1f}/{total_gib:.1f} GiB free -- SKIPPED (need {min_free_gib} GiB)")
    return available


def worker(gpu_id, image_paths, output_dir):
    """Process a subset of images on a single GPU."""
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Loading pipeline...")

    pipe = DiffusionPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_sequential_cpu_offload(device=device)
    pipe.load_lora_weights("prithivMLmods/Qwen-Image-Edit-2511-Object-Remover")

    print(f"[GPU {gpu_id}] Processing {len(image_paths)} image(s)")

    for i, input_path in enumerate(image_paths, 1):
        basename = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{basename}.png")

        print(f"[GPU {gpu_id}] [{i}/{len(image_paths)}] {os.path.basename(input_path)}")

        image = load_image(input_path)

        max_side = 768
        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)))
            print(f"[GPU {gpu_id}]   Resized to {image.size}")

        result = pipe(image=image, prompt=PROMPT, num_inference_steps=28).images[0]
        result.save(output_path)
        print(f"[GPU {gpu_id}]   Saved to {output_path}")


def main():
    image_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "output"

    if os.path.isfile(image_dir):
        image_dir = os.path.dirname(image_dir) or "."

    os.makedirs(output_dir, exist_ok=True)

    extensions = (
        "*.png",
        "*.PNG",
        "*.jpg",
        "*.jpeg",
        "*.JPG",
        "*.JPEG",
    )
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
    image_files = sorted(set(image_files))

    if not image_files:
        print(f"No PNG or JPEG images found in {image_dir}")
        sys.exit(1)

    print(f"Checking GPU availability (minimum {MIN_FREE_VRAM_GIB} GiB free VRAM):")
    available_gpus = get_available_gpus()
    if not available_gpus:
        print("No GPUs with sufficient free VRAM available.")
        sys.exit(1)
    num_gpus = len(available_gpus)

    print(
        f"Found {len(image_files)} image(s), output -> {output_dir}, "
        f"distributing across {num_gpus} GPU(s)"
    )

    # Split images round-robin across GPUs
    chunks = [[] for _ in range(num_gpus)]
    for i, path in enumerate(image_files):
        chunks[i % num_gpus].append(path)

    # Filter out empty chunks if more GPUs than images
    work = [(available_gpus[idx], chunk) for idx, chunk in enumerate(chunks) if chunk]

    if len(work) == 1:
        worker(work[0][0], work[0][1], output_dir)
    else:
        mp.set_start_method("spawn", force=True)
        processes = []
        for gpu_id, chunk in work:
            p = mp.Process(target=worker, args=(gpu_id, chunk, output_dir))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

    print(f"\nDone! Processed {len(image_files)} image(s).")


if __name__ == "__main__":
    main()
