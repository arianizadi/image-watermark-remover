from __future__ import annotations

import unittest
from pathlib import Path

from core.hardware import gpu_is_busy, recommend_gpu_ids
from core.types import AppConfig, GPUInfo, HardwareProfile


class HardwareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig(
            config_path=Path("/tmp/config.json"),
            model_cache_dir=None,
            default_output_dir=Path("outputs"),
            allow_experimental_models=False,
            gpu_busy_memory_fraction=0.2,
            gpu_busy_utilization_percent=15,
        )

    def test_gpu_busy_by_memory(self) -> None:
        gpu = GPUInfo(
            index=0,
            uuid="gpu-0",
            name="Test GPU",
            total_memory_mb=24576,
            used_memory_mb=8192,
            utilization_gpu=0,
        )
        busy, reason = gpu_is_busy(gpu, self.config)
        self.assertTrue(busy)
        self.assertIn("memory usage", reason or "")

    def test_recommend_gpu_ids_filters_busy_and_low_memory(self) -> None:
        profile = HardwareProfile(
            has_nvidia_smi=True,
            gpus=(
                GPUInfo(
                    index=0,
                    uuid="gpu-0",
                    name="Busy GPU",
                    total_memory_mb=24576,
                    used_memory_mb=12288,
                    utilization_gpu=0,
                ),
                GPUInfo(
                    index=1,
                    uuid="gpu-1",
                    name="Free GPU",
                    total_memory_mb=24576,
                    used_memory_mb=2048,
                    utilization_gpu=4,
                ),
            ),
            cpu_cores=32,
            ram_gb=128.0,
        )
        gpu_ids, reasons = recommend_gpu_ids(profile, self.config, min_free_vram_gb=16, count=1)
        self.assertEqual(gpu_ids, [1])
        self.assertTrue(any("GPU 0" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()

