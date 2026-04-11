from __future__ import annotations

import json
import os
from pathlib import Path

from core.completion import ask_path, ask_text, ask_yes_no
from core.settings import (
    CONFIG_HOME,
    CONFIG_PATH,
    DEFAULT_ENABLE_LIVE_LAYER_TRACING,
    DEFAULT_GPU_BUSY_MEMORY_FRACTION,
    DEFAULT_GPU_BUSY_UTILIZATION_PERCENT,
    DEFAULT_OUTPUT_DIR,
)
from core.types import AppConfig


def load_or_init_config(interactive: bool) -> AppConfig:
    CONFIG_HOME.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if interactive and not payload.get("_setup_complete", False):
            config = _run_first_run_setup()
            save_config(config, setup_complete=True)
        else:
            config = _load_config_from_payload(CONFIG_PATH, payload)
    else:
        config = _run_first_run_setup() if interactive else _default_config(CONFIG_PATH)
        if interactive:
            save_config(config, setup_complete=True)

    apply_cache_environment(config)
    return config


def _default_config(path: Path) -> AppConfig:
    return AppConfig(
        config_path=path,
        model_cache_dir=None,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        allow_experimental_models=False,
        gpu_busy_memory_fraction=DEFAULT_GPU_BUSY_MEMORY_FRACTION,
        gpu_busy_utilization_percent=DEFAULT_GPU_BUSY_UTILIZATION_PERCENT,
        enable_live_layer_tracing=DEFAULT_ENABLE_LIVE_LAYER_TRACING,
    )


def _load_config(path: Path) -> AppConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return _load_config_from_payload(path, data)


def _load_config_from_payload(path: Path, data: dict) -> AppConfig:
    cache_dir = Path(data["model_cache_dir"]) if data.get("model_cache_dir") else None
    output_value = data.get("default_output_dir") or DEFAULT_OUTPUT_DIR
    if str(output_value) == "outputs":
        output_value = "output"
    return AppConfig(
        config_path=path,
        model_cache_dir=cache_dir,
        default_output_dir=Path(output_value),
        allow_experimental_models=bool(data.get("allow_experimental_models", False)),
        gpu_busy_memory_fraction=float(
            data.get("gpu_busy_memory_fraction", DEFAULT_GPU_BUSY_MEMORY_FRACTION)
        ),
        gpu_busy_utilization_percent=int(
            data.get("gpu_busy_utilization_percent", DEFAULT_GPU_BUSY_UTILIZATION_PERCENT)
        ),
        enable_live_layer_tracing=bool(
            data.get("enable_live_layer_tracing", DEFAULT_ENABLE_LIVE_LAYER_TRACING)
        ),
    )


def save_config(config: AppConfig, setup_complete: bool = True) -> None:
    payload = {
        "model_cache_dir": str(config.model_cache_dir) if config.model_cache_dir else None,
        "default_output_dir": str(config.default_output_dir),
        "allow_experimental_models": config.allow_experimental_models,
        "gpu_busy_memory_fraction": config.gpu_busy_memory_fraction,
        "gpu_busy_utilization_percent": config.gpu_busy_utilization_percent,
        "enable_live_layer_tracing": config.enable_live_layer_tracing,
        "_setup_complete": setup_complete,
    }
    config.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def apply_cache_environment(config: AppConfig) -> None:
    if config.model_cache_dir:
        os.environ.setdefault("HF_HOME", str(config.model_cache_dir))


def _run_first_run_setup() -> AppConfig:
    print("First run setup")
    print("Press Enter to accept the default shown in brackets.")

    cache_raw = ask_path(
        "Model storage",
        default="",
        directories_only=True,
    ).strip()
    cache_dir = Path(cache_raw).expanduser() if cache_raw else None

    output_raw = ask_path("Default output directory", default=str(DEFAULT_OUTPUT_DIR), directories_only=True).strip()
    output_dir = Path(output_raw) if output_raw else DEFAULT_OUTPUT_DIR

    allow_experimental = ask_yes_no(
        "Show experimental or restricted-license models by default?",
        default=False,
    )

    if ask_yes_no("Customize GPU busy thresholds now?", default=False):
        mem_raw = ask_text(
            "Busy memory fraction",
            default=f"{DEFAULT_GPU_BUSY_MEMORY_FRACTION:.2f}",
        ).strip()
        util_raw = ask_text(
            "Busy GPU utilization percent",
            default=str(DEFAULT_GPU_BUSY_UTILIZATION_PERCENT),
        ).strip()
        busy_memory_fraction = (
            float(mem_raw) if mem_raw else DEFAULT_GPU_BUSY_MEMORY_FRACTION
        )
        busy_utilization_percent = (
            int(util_raw) if util_raw else DEFAULT_GPU_BUSY_UTILIZATION_PERCENT
        )
    else:
        busy_memory_fraction = DEFAULT_GPU_BUSY_MEMORY_FRACTION
        busy_utilization_percent = DEFAULT_GPU_BUSY_UTILIZATION_PERCENT

    config = AppConfig(
        config_path=CONFIG_PATH,
        model_cache_dir=cache_dir,
        default_output_dir=output_dir,
        allow_experimental_models=allow_experimental,
        gpu_busy_memory_fraction=busy_memory_fraction,
        gpu_busy_utilization_percent=busy_utilization_percent,
        enable_live_layer_tracing=DEFAULT_ENABLE_LIVE_LAYER_TRACING,
    )

    return config
