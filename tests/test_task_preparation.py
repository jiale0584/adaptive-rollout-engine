from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.image_refs import alibaba_image_reference
from adaptive_rollout.task_preparation import prepare_task_environments


class TaskPreparationTest(unittest.TestCase):
    def test_uses_short_deterministic_alibaba_image_tag(self) -> None:
        source = "ghcr.io/scaleapi/swe-bench_pro-v2:instance_" + "x" * 180
        first = alibaba_image_reference(source, "registry.example/namespace")
        second = alibaba_image_reference(source, "registry.example/namespace/")
        self.assertEqual(first, second)
        self.assertLessEqual(len(first.rsplit(":", 1)[-1]), 128)
        self.assertTrue(first.startswith("registry.example/namespace/swe-bench_pro-v2:"))

    def test_alibaba_preparation_requires_explicit_acr_registry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {}, clear=True
        ), patch("adaptive_rollout.task_preparation.validate_sandbox_provider"):
            root = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "ARE_ALIBABA_IMAGE_REGISTRY"):
                prepare_task_environments(
                    {"sandbox_provider": "alibaba-e2b", "tasks": []},
                    swebench_root=root,
                    output_path=root / "result.json",
                )


if __name__ == "__main__":
    unittest.main()
