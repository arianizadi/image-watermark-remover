from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

hf_stub = types.ModuleType("huggingface_hub")
hf_stub.hf_hub_download = lambda *args, **kwargs: "/tmp/fake"
sys.modules.setdefault("huggingface_hub", hf_stub)

def _register_runner_stub(module_name: str, func_name: str) -> None:
    module = types.ModuleType(module_name)
    setattr(module, func_name, lambda request: None)
    sys.modules.setdefault(module_name, module)


_register_runner_stub("models.instantid_identity.runner", "run_instantid_identity")
_register_runner_stub("models.photomaker_v2.runner", "run_photomaker_v2")
_register_runner_stub("models.omnigen_composite.runner", "run_omnigen_composite")
_register_runner_stub("models.ltx23_video.runner", "run_ltx23_video")
_register_runner_stub("models.qwen_image_edit.runner", "run_qwen_image_edit")

from core.registry import build_registry, list_candidates
from core.types import AppConfig, GPUInfo, HardwareProfile


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend_ready_patcher = patch(
            "models.qwen_image_edit.spec.qwen_backend_ready",
            side_effect=lambda variant_key: not variant_key.startswith(("nunchaku-", "gguf-")),
        )
        self.backend_ready_patcher.start()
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

    def tearDown(self) -> None:
        self.backend_ready_patcher.stop()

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

    def test_image_edit_lists_qwen_lightning(self) -> None:
        adapters = build_registry()
        candidates, _ = list_candidates("image_edit", self.hardware, self.config, adapters)
        labels = [(candidate.model_key, candidate.variant.key) for candidate in candidates]
        self.assertIn(("qwen_image_edit", "bf16-sequential-offload"), labels)
        self.assertIn(("qwen_image_edit", "lightning-4step-lora"), labels)
        self.assertNotIn(("qwen_image_edit", "nunchaku-int4-r32"), labels)
        self.assertNotIn(("qwen_image_edit", "gguf-q3-k-s"), labels)

    def test_watermark_remove_hides_qwen_lightning(self) -> None:
        adapters = build_registry()
        candidates, _ = list_candidates("watermark_remove", self.hardware, self.config, adapters)
        labels = [(candidate.model_key, candidate.variant.key) for candidate in candidates]
        self.assertIn(("qwen_image_edit", "bf16-sequential-offload"), labels)
        self.assertNotIn(("qwen_image_edit", "lightning-4step-lora"), labels)
        self.assertNotIn(("qwen_image_edit", "nunchaku-int4-r32"), labels)
        self.assertNotIn(("qwen_image_edit", "gguf-q3-k-s"), labels)

    def test_image_edit_lists_quantized_qwen_variants_when_backends_are_available(self) -> None:
        with patch("models.qwen_image_edit.spec.qwen_backend_ready", return_value=True):
            adapters = build_registry()
            candidates, _ = list_candidates("image_edit", self.hardware, self.config, adapters)

        labels = {(candidate.model_key, candidate.variant.key) for candidate in candidates}
        self.assertIn(("qwen_image_edit", "nunchaku-int4-r32"), labels)
        self.assertIn(("qwen_image_edit", "nunchaku-int4-r128"), labels)
        self.assertIn(("qwen_image_edit", "gguf-q3-k-s"), labels)
        self.assertIn(("qwen_image_edit", "gguf-q5-k-s"), labels)

    def test_qwen_quantized_downloads_target_selected_files(self) -> None:
        adapter = next(item for item in build_registry() if item.spec.key == "qwen_image_edit")
        variant = next(item for item in adapter.spec.variants if item.key == "gguf-q3-k-s")

        downloads = adapter.get_hf_downloads(variant=variant, task="image_edit")

        self.assertEqual(downloads[0].repo_id, "Qwen/Qwen-Image-Edit-2511")
        self.assertEqual(downloads[1].repo_id, "unsloth/Qwen-Image-Edit-2511-GGUF")
        self.assertEqual(downloads[1].filenames, ("qwen-image-edit-2511-Q3_K_S.gguf",))


if __name__ == "__main__":
    unittest.main()
