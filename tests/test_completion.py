from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.completion import choice_suggestions, path_suggestions


class CompletionTests(unittest.TestCase):
    def test_choice_suggestions_filter_by_prefix(self) -> None:
        suggestions = choice_suggestions("re", ["retry", "reload", "quit"])
        self.assertEqual(suggestions, ["retry", "reload"])

    def test_path_suggestions_include_directories_with_trailing_slash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_cwd = Path.cwd()
            try:
                (root / "input").mkdir()
                (root / "image.png").write_bytes(b"x")
                (root / "notes.txt").write_text("x", encoding="utf-8")
                import os

                os.chdir(root)
                suggestions = path_suggestions("i")
                self.assertIn("input/", suggestions)
                self.assertIn("image.png", suggestions)
            finally:
                os.chdir(old_cwd)

    def test_path_suggestions_can_filter_to_directories_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_cwd = Path.cwd()
            try:
                (root / "input").mkdir()
                (root / "image.png").write_bytes(b"x")
                import os

                os.chdir(root)
                suggestions = path_suggestions("i", directories_only=True)
                self.assertEqual(suggestions, ["input/"])
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
