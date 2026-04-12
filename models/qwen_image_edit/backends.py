from __future__ import annotations

import importlib
import importlib.util


NUNCHAKU_INSTALL_HINT = "install the official Nunchaku wheel from nunchaku.tech to enable this build"
GGUF_INSTALL_HINT = "install the gguf package and a recent diffusers build with Qwen GGUF support"


def qwen_backend_for_variant(variant_key: str) -> str:
    if variant_key.startswith("nunchaku-"):
        return "nunchaku"
    if variant_key.startswith("gguf-"):
        return "gguf"
    return "diffusers"


def qwen_backend_ready(variant_key: str) -> bool:
    backend = qwen_backend_for_variant(variant_key)
    if backend == "diffusers":
        return True

    try:
        diffusers = importlib.import_module("diffusers")
    except ImportError:
        return False

    if backend == "nunchaku":
        return importlib.util.find_spec("nunchaku") is not None and hasattr(diffusers, "QwenImageEditPlusPipeline")

    if backend == "gguf":
        return (
            importlib.util.find_spec("gguf") is not None
            and hasattr(diffusers, "GGUFQuantizationConfig")
            and hasattr(diffusers, "QwenImageEditPlusPipeline")
            and hasattr(diffusers, "QwenImageTransformer2DModel")
        )

    return False


def qwen_backend_install_hint(variant_key: str) -> str | None:
    backend = qwen_backend_for_variant(variant_key)
    if backend == "nunchaku":
        return NUNCHAKU_INSTALL_HINT
    if backend == "gguf":
        return GGUF_INSTALL_HINT
    return None
