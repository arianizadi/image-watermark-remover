# Image / Video Suite

Local modular media suite for image editing, watermark removal, identity-preserving generation, multi-image compositing, and image-to-video generation with hardware-aware model selection.

The suite is built around one entrypoint, `main.py`, and a registry of model adapters under `models/`. It detects NVIDIA GPUs, CPU cores, RAM, active GPU processes, and existing suite locks so it can recommend free devices on shared servers without stepping on other jobs. The interactive flow starts on a home screen, auto-creates `./input` and `./output` when needed, and uses a live Rich progress UI instead of raw stack traces and ad-hoc prints.

## Current adapters

- `qwen_image_edit`
  - Tasks: `watermark_remove`, `image_edit`
  - Model: [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- `omnigen_composite`
  - Tasks: `image_composite_two_refs`
  - Model: [Shitao/OmniGen-v1-diffusers](https://huggingface.co/Shitao/OmniGen-v1-diffusers)
- `ltx23_video`
  - Task: `image_to_video`
  - Default checkpoint: `Lightricks/LTX-2.3` via `IMAGE_SUITE_LTX23_MODEL_ID`
  - Hidden by default unless experimental or restricted-license models are enabled
- `instantid_identity`
  - InstantID adapter using the upstream custom SDXL pipeline plus InsightFace
- `photomaker_v2`
  - PhotoMaker V2 adapter using the upstream custom pipeline and trigger-word flow

## Install

```bash
pip install -r requirements.txt
```

InstantID and PhotoMaker V2 now have real runners, but they still rely on the optional computer-vision dependencies in `requirements.txt` and the first-time model downloads from Hugging Face.

## First run

On first interactive launch the suite asks for the important defaults:

- model storage location
  - keep the default Hugging Face cache or choose a custom directory
- default output directory
- whether experimental or restricted-license models should be shown
- optional GPU busy thresholds

That configuration is stored in `~/.image_video_suite/config.json`.

By default the wizard looks in `./input` and writes run folders under `./output`. If `./input` does not exist yet, the suite creates it automatically so you can drop files in and hit reload.

## Usage

Interactive wizard:

```bash
python main.py
```

The wizard supports:

- selecting or reloading the input folder later in the flow
- reviewing hardware and registered models before running anything
- friendly error panels instead of Python tracebacks
- live progress bars for stages, item counts, and denoising steps when the model pipeline exposes callbacks

Non-interactive examples:

```bash
python main.py ./images --task watermark_remove
python main.py friend.jpg bee_scene.jpg --task image_composite_two_refs
python main.py portrait.png --task image_to_video --model ltx23_video
python main.py --doctor
python main.py --list-models
```

## How selection works

The suite:

1. Detects `nvidia-smi`, CPU cores, and system RAM.
2. Reads GPU total VRAM, used VRAM, utilization, and active processes.
3. Cleans stale suite GPU locks and checks for current locks.
4. Filters out models that do not fit the detected hardware.
5. Recommends one or more free GPUs for the selected model.
6. Creates a soft lock for the chosen GPUs while the run is active.

## Layout

```text
main.py
core/
models/
templates/
tests/
```

Add a new model by creating a folder under `models/` with:

- `spec.py`
- `runner.py`
- `prompts.py`

Then register it in `core/registry.py`.

## Notes

- `run_cleanup.py` has been removed. Its behavior now lives inside the modular CLI and the `qwen_image_edit` adapter.
- Output runs go into timestamped directories under `output/` by default.
- The default interactive input folder is `input/`.
- GPU lock files live under `.suite_state/gpu_locks/`.
