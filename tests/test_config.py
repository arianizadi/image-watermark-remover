from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

completion_stub = types.ModuleType("core.completion")
completion_stub.ask_path = lambda *args, **kwargs: ""
completion_stub.ask_text = lambda *args, **kwargs: ""
completion_stub.ask_yes_no = lambda *args, **kwargs: False
sys.modules.setdefault("core.completion", completion_stub)

from core.config import _load_config_from_payload, save_config
from core.types import AppConfig


class ConfigTests(unittest.TestCase):
    def test_load_config_reads_live_tracing_flag(self) -> None:
        config = _load_config_from_payload(
            Path("/tmp/config.json"),
            {
                "default_output_dir": "output",
                "allow_experimental_models": False,
                "gpu_busy_memory_fraction": 0.2,
                "gpu_busy_utilization_percent": 15,
                "enable_live_layer_tracing": True,
            },
        )

        self.assertTrue(config.enable_live_layer_tracing)

    def test_save_config_persists_live_tracing_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config = AppConfig(
                config_path=config_path,
                model_cache_dir=None,
                default_output_dir=Path("output"),
                allow_experimental_models=False,
                gpu_busy_memory_fraction=0.2,
                gpu_busy_utilization_percent=15,
                enable_live_layer_tracing=True,
            )

            save_config(config)
            payload = json.loads(config_path.read_text(encoding="utf-8"))

        self.assertTrue(payload["enable_live_layer_tracing"])


if __name__ == "__main__":
    unittest.main()
