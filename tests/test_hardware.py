from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from core.hardware import gpu_is_busy, read_ram_usage, recommend_gpu_ids, summarize_model_placement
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

    def test_summarize_model_placement_uses_component_devices(self) -> None:
        class FakeTensor:
            def __init__(self, numel: int, element_size: int, device: str) -> None:
                self._numel = numel
                self._element_size = element_size
                self.device = device

            def numel(self) -> int:
                return self._numel

            def element_size(self) -> int:
                return self._element_size

        class FakeModule:
            def __init__(self, tensors: list[FakeTensor]) -> None:
                self._tensors = tensors

            def named_parameters(self, recurse: bool = True):
                return [(f"param_{index}", tensor) for index, tensor in enumerate(self._tensors)]

            def named_buffers(self, recurse: bool = True):
                return []

        class FakePipeline:
            def __init__(self) -> None:
                gib = 1024 ** 3
                self.components = {
                    "transformer": FakeModule([FakeTensor(gib // 2, 4, "meta"), FakeTensor(gib // 4, 4, "cpu")]),
                    "vae": FakeModule([FakeTensor(gib // 8, 4, "cuda:0")]),
                    "tokenizer": object(),
                }

        lines = summarize_model_placement(FakePipeline(), offload_mode="sequential_cpu_offload", max_components=2)

        self.assertEqual(lines[0], "mode: sequential_cpu_offload")
        self.assertTrue(any("transformer:" in line and "meta/offloaded" in line for line in lines))
        self.assertTrue(any("vae:" in line and "cuda:0" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
