from __future__ import annotations

from pathlib import Path


APP_NAME = "Image Video Suite"
CONFIG_HOME = Path.home() / ".image_video_suite"
CONFIG_PATH = CONFIG_HOME / "config.json"
REPO_STATE_DIR = Path(".suite_state")
GPU_LOCK_DIR = REPO_STATE_DIR / "gpu_locks"
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_GPU_BUSY_MEMORY_FRACTION = 0.20
DEFAULT_GPU_BUSY_UTILIZATION_PERCENT = 15
DEFAULT_ENABLE_LIVE_LAYER_TRACING = False
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
