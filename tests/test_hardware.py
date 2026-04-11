from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from core.hardware import gpu_is_busy, read_ram_usage, recommend_gpu_ids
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

    def test_read_ram_usage_parses_meminfo(self) -> None:
        with (
            patch("core.hardware.Path.exists", return_value=True),
            patch(
                "core.hardware.Path.read_text",
                return_value="MemTotal: 1048576 kB\nMemAvailable: 524288 kB\n",
            ),
        ):
            usage = read_ram_usage()

        self.assertIsNotNone(usage)
        assert usage is not None
        self.assertAlmostEqual(usage.total_gb, 1.0, places=3)
        self.assertAlmostEqual(usage.used_gb, 0.5, places=3)
        self.assertAlmostEqual(usage.available_gb, 0.5, places=3)
        self.assertAlmostEqual(usage.used_fraction, 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
