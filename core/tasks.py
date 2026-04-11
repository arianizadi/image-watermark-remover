from __future__ import annotations

from pathlib import Path

from core.settings import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from core.types import MediaKind, TaskSpec


TASKS: dict[str, TaskSpec] = {
    "watermark_remove": TaskSpec(
        key="watermark_remove",
        label="Watermark remove",
        description="Remove watermarks, text overlays, lines, or logos from image inputs.",
        media_types=("image",),
        min_inputs=1,
        max_inputs=None,
    ),
    "image_edit": TaskSpec(
        key="image_edit",
        label="Image edit",
        description="Apply one prompt-driven edit across one or more image inputs.",
        media_types=("image",),
        min_inputs=1,
        max_inputs=None,
    ),
    "image_composite_two_refs": TaskSpec(
        key="image_composite_two_refs",
        label="Two-image composite",
        description="Blend two image references into one generated result.",
        media_types=("image",),
        min_inputs=2,
        max_inputs=2,
    ),
    "identity_stylize": TaskSpec(
        key="identity_stylize",
        label="Identity stylize",
        description="Use one or more face references to restyle a person while keeping likeness.",
        media_types=("image",),
        min_inputs=1,
        max_inputs=4,
    ),
    "image_to_video": TaskSpec(
        key="image_to_video",
        label="Image to video",
        description="Animate one image into a short generated video clip.",
        media_types=("image",),
        min_inputs=1,
        max_inputs=1,
    ),
}


def expand_inputs(raw_inputs: list[str]) -> tuple[list[Path], MediaKind]:
    discovered: list[Path] = []
    for raw in raw_inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and _detect_extension_media(child) is not None:
                    discovered.append(child)
        elif path.is_file():
            discovered.append(path)
        else:
            raise FileNotFoundError(f"Input path not found: {path}")

    if not discovered:
        raise ValueError("No supported image or video files found in the provided inputs.")

    media = {_detect_extension_media(path) for path in discovered}
    media.discard(None)
    if len(media) != 1:
        raise ValueError("Mixed image and video inputs are not supported in one run.")

    media_kind = media.pop()
    assert media_kind is not None
    return discovered, media_kind


def get_candidate_tasks(input_count: int, media_kind: MediaKind) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    for task in TASKS.values():
        if media_kind not in task.media_types:
            continue
        if input_count < task.min_inputs:
            continue
        if task.max_inputs is not None and input_count > task.max_inputs:
            continue
        tasks.append(task)
    return tasks


def _detect_extension_media(path: Path) -> MediaKind | None:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return "image"
    if suffix in SUPPORTED_VIDEO_EXTENSIONS:
        return "video"
    return None

