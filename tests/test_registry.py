from __future__ import annotations

import unittest
from pathlib import Path

from core.registry import build_registry, list_candidates
from core.types import AppConfig, GPUInfo, HardwareProfile


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig(
            config_path=Path("/tmp/config.json"),
            model_cache_dir=None,
            default_output_dir=Path("outputs"),
            allow_experimental_models=False,
            gpu_busy_memory_fraction=0.2,
            gpu_busy_utilization_percent=15,
        )
        self.hardware = HardwareProfile(
            has_nvidia_smi=True,
            gpus=(
                GPUInfo(
                    index=0,
                    uuid="gpu-0",
                    name="RTX",
                    total_memory_mb=24576,
                    used_memory_mb=1024,
                    utilization_gpu=2,
                ),
            ),
            cpu_cores=32,
            ram_gb=128.0,
        )

    def test_composite_task_prefers_omnigen(self) -> None:
        adapters = build_registry()
        candidates, hidden = list_candidates("image_composite_two_refs", self.hardware, self.config, adapters)
        keys = [candidate.model_key for candidate in candidates]
        self.assertIn("omnigen_composite", keys)
        self.assertTrue(all("qwen_image_edit" not in item for item in hidden))

    def test_experimental_model_hidden_by_default(self) -> None:
        adapters = build_registry()
        candidates, hidden = list_candidates("image_to_video", self.hardware, self.config, adapters)
        self.assertEqual(candidates, [])
        self.assertTrue(any("experimental" in item for item in hidden))


if __name__ == "__main__":
    unittest.main()

