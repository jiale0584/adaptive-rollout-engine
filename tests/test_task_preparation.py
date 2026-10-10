from __future__ import annotations

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.image_refs import alibaba_image_reference
from adaptive_rollout.task_preparation import (
    admit_completed_smoke_results,
    prepare_task_environments,
)


class TaskPreparationTest(unittest.TestCase):
    def test_admits_completed_smoke_job_using_result_task_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_id = "instance_repository__project-123-full-identity"
            job_name = "smoke-job"
            trial = root / "swebench" / "jobs" / job_name / "truncated__random"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "agent" / "replay.json").write_text(
                json.dumps({"task": task_id, "patch": None})
            )
            (trial / "verifier" / "reward.txt").write_text("0")
            (trial / "result.json").write_text(
                json.dumps({"task_name": f"swebench-pro/{task_id}"})
            )
            source = root / "source.json"
            source.write_text(
                json.dumps(
                    {
                        "schema_version": "are-task-environment-preparation-v0.1",
                        "tasks": [
                            {
                                "task_id": task_id,
                                "empty_patch_verifier_status": "not_completed",
                                "failures": [
                                    {
                                        "attempt": 1,
                                        "job_name": job_name,
                                        "message": "Smoke job task identity mismatch",
                                    }
                                ],
                            }
                        ],
                    }
                )
            )

            output = admit_completed_smoke_results(
                source,
                swebench_root=root / "swebench",
                output_path=root / "admitted.json",
            )
            result = json.loads(output.read_text())

        self.assertEqual(result["schema_version"], "are-task-environment-preparation-v0.2")
        self.assertEqual(result["tasks"][0]["empty_patch_verifier_status"], "completed")
        self.assertTrue(result["tasks"][0]["admitted_from_existing_job"])
        self.assertEqual(len(result["tasks"][0]["original_failures"]), 1)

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
