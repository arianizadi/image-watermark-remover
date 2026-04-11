from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.tasks import expand_inputs, get_candidate_tasks


class TaskTests(unittest.TestCase):
    def test_expand_inputs_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "a.png").write_bytes(b"png")
            (root / "b.jpg").write_bytes(b"jpg")
            inputs, media_kind = expand_inputs([temp_dir])
            self.assertEqual(media_kind, "image")
            self.assertEqual(len(inputs), 2)

    def test_get_candidate_tasks_for_two_images(self) -> None:
        tasks = get_candidate_tasks(2, "image")
        keys = {task.key for task in tasks}
        self.assertIn("image_composite_two_refs", keys)
        self.assertIn("watermark_remove", keys)
        self.assertNotIn("image_to_video", keys)


if __name__ == "__main__":
    unittest.main()

