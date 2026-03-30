# Image Text Remover

Batch removal of watermarks, text overlays, diagonal lines, and logos from images using [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with an [Object Remover LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Remover).

The script automatically detects GPUs with enough free VRAM and distributes work across them, making it safe to use on shared servers where other users may be occupying some GPUs.

## Requirements

- Python 3.10+
- CUDA GPU(s) with at least 16 GiB free VRAM each
- ~60 GB system RAM per GPU worker (model is offloaded to CPU)
- Dependencies:
  ```
  pip install torch diffusers transformers accelerate
  ```

## Usage

```bash
# Process all images in current directory, save to ./output
python run_cleanup.py

# Specify input and output directories
python run_cleanup.py /path/to/images /path/to/output
```

Supported formats: PNG, JPG, JPEG.

Images larger than 768px on their longest side are automatically resized before processing.

## How it works

1. Scans for available GPUs and checks free VRAM on each (minimum 16 GiB)
2. Distributes images round-robin across qualifying GPUs
3. Each GPU worker loads the model with sequential CPU offload (low VRAM, high RAM usage)
4. Processes images with 28 inference steps and saves results as PNG

## Configuration

Edit constants at the top of `run_cleanup.py`:

| Constant | Default | Description |
|---|---|---|
| `MIN_FREE_VRAM_GIB` | `16` | Minimum free GPU memory (GiB) to use a GPU |
| `PROMPT` | (removal prompt) | The editing instruction sent to the model |

## Example output

```
Checking GPU availability (minimum 16 GiB free VRAM):
  GPU 0: 13.1/23.5 GiB free -- SKIPPED (need 16 GiB)
  GPU 1: 5.7/23.5 GiB free -- SKIPPED (need 16 GiB)
  GPU 5: 22.0/23.5 GiB free -- SELECTED
  GPU 6: 20.7/23.5 GiB free -- SELECTED
Found 7 image(s), output -> output, distributing across 2 GPU(s)
[GPU 5] Loading pipeline...
[GPU 6] Loading pipeline...
...
Done! Processed 7 image(s).
```
