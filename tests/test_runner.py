from __future__ import annotations

import json
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.runner import (
    ContinuationFailure,
    _first_effective_modification,
    _validate_regrade_replay,
    extract_root_prefix_checkpoints,
    plan_checkpoint_preparation,
    prepare_checkpoints,
    run_checkpoint_continuation,
    run_root_rollout,
)


class ContinuationRecoveryTest(unittest.TestCase):
    def test_missing_source_checkpoint_does_not_partially_materialize(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_id = "task"
            (root / "v2" / "tasks" / task_id).mkdir(parents=True)
            job = root / "jobs" / "checkpoint-job"
            source = job / "trial" / "agent" / "checkpoints"
            for step in (3, 7):
                checkpoint = source / f"step-{step:04d}"
                checkpoint.mkdir(parents=True)
                files = {
                    "agent_state.json": b"{}",
                    "staged.patch": b"",
                    "unstaged.patch": b"",
                    "untracked.tar.gz": b"fixture",
                    "git_status.txt": b"",
                }
                for name, content in files.items():
                    (checkpoint / name).write_bytes(content)
                (checkpoint / "manifest.json").write_text(
                    json.dumps(
                        {
                            "checkpoint_version": 1,
                            "task_id": task_id,
                            "run_id": "run",
                            "step": step,
                            "repo": {"base_commit": "abc", "untracked_files": []},
                            "agent": {"api_calls": step, "cost_usd": 0.001},
                            "files": {
                                name: hashlib.sha256(content).hexdigest()
                                for name, content in files.items()
                            },
                        }
                    )
                )
            output = root / "output"
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "fixture"}), patch(
                "adaptive_rollout.runner.validate_sandbox_provider"
            ), patch("adaptive_rollout.runner._run_harbor", return_value=job):
                with self.assertRaisesRegex(RuntimeError, "step-0012"):
                    prepare_checkpoints(
                        task_id=task_id,
                        checkpoint_steps=[3, 7, 12],
                        model="fixture",
                        job_name="fixture",
                        swebench_root=root,
                        out_root=output,
                        sampling_config={},
                    )
            self.assertFalse((output / task_id).exists())

    def test_extracts_only_valid_internal_root_prefixes(self) -> None:
        import hashlib

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint_root = root / "job" / "trial" / "agent" / "checkpoints"
            for step in (1, 2):
                checkpoint = checkpoint_root / f"step-{step:04d}"
                checkpoint.mkdir(parents=True)
                files = {
                    "agent_state.json": json.dumps({"messages": [{"role": "assistant"}]}).encode(),
                    "staged.patch": b"",
                    "unstaged.patch": b"",
                    "untracked.tar.gz": b"fixture",
                    "git_status.txt": b"",
                }
                for name, content in files.items():
                    (checkpoint / name).write_bytes(content)
                (checkpoint / "manifest.json").write_text(
                    json.dumps(
                        {
                            "checkpoint_version": 1,
                            "task_id": "task",
                            "run_id": "root-run",
                            "step": step,
                            "repo": {"base_commit": "abc", "untracked_files": []},
                            "agent": {"api_calls": step, "cost_usd": 0.001 * step},
                            "files": {
                                name: hashlib.sha256(content).hexdigest()
                                for name, content in files.items()
                            },
                        }
                    )
                )

            legal, rejected = extract_root_prefix_checkpoints(
                root / "job",
                task_id="task",
                root_action_id="root-action-000",
                final_api_calls=2,
                destination_root=root / "saved",
            )
            self.assertEqual([row["step"] for row in legal], [1])
            self.assertEqual(rejected[0]["reason"], "not_internal_prefix")
            self.assertTrue(Path(legal[0]["path"]).is_dir())

    def test_finds_first_effective_modification_after_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoints = Path(temporary) / "trial" / "agent" / "checkpoints"
            for step, status in ((7, ""), (8, ""), (9, " M src/app.py\n")):
                checkpoint = checkpoints / f"step-{step:04d}"
                checkpoint.mkdir(parents=True)
                (checkpoint / "git_status.txt").write_text(status)
                (checkpoint / "staged.patch").write_text("")
                (checkpoint / "unstaged.patch").write_text("")

            self.assertEqual(
                _first_effective_modification(Path(temporary), 7),
                {
                    "absolute_api_call": 9,
                    "suffix_api_call": 2,
                    "git_status": ["M src/app.py"],
                },
            )

    def test_accepts_empty_patch_regrade(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary) / "trial"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "agent" / "replay.json").write_text(
                json.dumps({"patch": None})
            )
            (trial / "verifier" / "reward.txt").write_text("0.0")

            self.assertEqual(_validate_regrade_replay(Path(temporary)), 0.0)

    def test_rejects_failed_regrade_repository_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary) / "trial"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "agent" / "replay.json").write_text(
                json.dumps(
                    {
                        "patch": "model.patch",
                        "normalize_rc": 128,
                        "normalize_out": "fatal: not a git repository",
                        "apply_rc": 0,
                    }
                )
            )
            (trial / "verifier" / "reward.txt").write_text("1.0")

            with self.assertRaisesRegex(RuntimeError, "normalization failed"):
                _validate_regrade_replay(Path(temporary))

    def test_rejects_missing_verifier_command(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            trial = Path(temporary) / "trial"
            (trial / "agent").mkdir(parents=True)
            (trial / "verifier").mkdir()
            (trial / "agent" / "replay.json").write_text(
                json.dumps({"patch": None})
            )
            (trial / "verifier" / "reward.txt").write_text("0.0")
            (trial / "verifier" / "run-script-stderr.txt").write_text(
                "/tests/run_script.sh: line 31: go: command not found\n"
            )

            with self.assertRaisesRegex(RuntimeError, "required command"):
                _validate_regrade_replay(Path(temporary))

    def test_plans_nested_checkpoints_from_one_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_id = "task-1"
            (root / "v2" / "tasks" / task_id).mkdir(parents=True)
            plan = plan_checkpoint_preparation(
                task_id=task_id,
                checkpoint_steps=[12, 3, 7, 3],
                swebench_root=root,
                out_root=root / "out",
                model="fixture-model",
                sampling_config={"temperature": 0.7},
            )
            self.assertEqual(plan["checkpoint_steps"], [3, 7, 12])
            self.assertEqual(plan["maximum_prefix_api_calls"], 12)
            self.assertEqual(plan["sandbox_provider"], "modal")
            self.assertEqual(plan["sandbox_jobs"], 1)
            self.assertEqual(len(plan["checkpoints"]), 3)

    def test_reuses_completed_rollout_for_regrade_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rollout = root / "jobs" / "rollout"
            trial = rollout / "trial" / "agent"
            trial.mkdir(parents=True)
            (trial / "trajectory.json").write_text(
                json.dumps(
                    {
                        "agent": {},
                        "final_metrics": {"total_cost_usd": 0.3},
                        "steps": [],
                    }
                )
            )
            (trial / "model.patch").write_text("fixture patch")
            (trial / "checkpoint-phase.json").write_text(
                json.dumps(
                    {
                        "api_calls": 3,
                        "cost_usd": 0.3,
                        "exit_status": "Submitted",
                        "restore_seconds": 0.1,
                        "agent_seconds": 1.0,
                        "model_seconds": 0.7,
                        "tool_seconds": 0.2,
                    }
                )
            )

            regrades = []
            for index in range(1):
                regrade = root / "jobs" / f"regrade-{index}"
                scored = regrade / "trial"
                (scored / "agent").mkdir(parents=True)
                (scored / "verifier").mkdir()
                (scored / "agent" / "replay.json").write_text(
                    json.dumps({"apply_rc": 0})
                )
                (scored / "verifier" / "reward.txt").write_text("1.0")
                regrades.append(regrade)

            calls: list[str] = []

            def fake_harbor(**kwargs):
                calls.append(kwargs["model"])
                if kwargs["model"] == "replay":
                    if calls.count("replay") == 1:
                        raise RuntimeError("verifier unavailable")
                    return regrades[0]
                return rollout

            state_path = root / "state" / "branch.rollout.json"
            common = {
                "task_id": "task-1",
                "model": "model-1",
                "branch_id": "branch-000",
                "checkpoint_path": root / "checkpoint",
                "checkpoint_step": 2,
                "checkpoint_manifest": {
                    "agent": {"api_calls": 2, "cost_usd": 0.2}
                },
                "swebench_root": root,
                "out_root": root / "out",
                "env": {},
                "agent_env": [],
                "continuation_state_path": state_path,
                "experiment_identity": "identity",
                "checkpoint_fingerprint": "fingerprint",
            }
            with patch("adaptive_rollout.runner._run_harbor", side_effect=fake_harbor):
                with self.assertRaises(ContinuationFailure) as failure:
                    run_checkpoint_continuation(
                        **common,
                        job_name="attempt-1",
                        run_root=root / "run-1",
                    )
                second, _, _ = run_checkpoint_continuation(
                    **common,
                    job_name="attempt-2",
                    run_root=root / "run-2",
                )

            self.assertEqual(calls, ["model-1", "replay", "replay"])
            self.assertEqual(failure.exception.stage, "regrade_failure")
            self.assertTrue(failure.exception.recoverable)
            self.assertTrue(second["regrade_only_retry"])
            self.assertTrue(state_path.exists())
            self.assertEqual(second["incremental_calls"], 1)

    def test_interrupted_root_without_artifacts_is_not_relaunched(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "states" / "action-000.json"
            launch_path = state_path.with_suffix(".launch.json")
            launch_path.parent.mkdir(parents=True)
            launch_path.write_text(
                json.dumps(
                    {
                        "schema_version": "are-root-launch-v0.1",
                        "experiment_identity": "identity",
                        "task_id": "task-1",
                        "branch_id": "action-000",
                        "harbor_job": "interrupted-action-000",
                        "job_dir": str(root / "jobs" / "interrupted-action-000"),
                        "started_at_epoch": 1.0,
                    }
                )
            )
            with patch("adaptive_rollout.runner._run_harbor") as harbor:
                with self.assertRaises(ContinuationFailure) as failure:
                    run_root_rollout(
                        task_id="task-1",
                        model="model-1",
                        job_name="retry",
                        run_id="action-000",
                        swebench_root=root,
                        out_root=root / "out",
                        run_root=root / "run",
                        env={},
                        agent_env=[],
                        budget_config={
                            "remaining_api_calls": 3,
                            "remaining_cost_usd": 0.02,
                            "remaining_wall_seconds": 100,
                        },
                        rollout_state_path=state_path,
                        experiment_identity="identity",
                    )

            harbor.assert_not_called()
            self.assertEqual(failure.exception.stage, "ambiguous_rollout_failure")
            self.assertFalse(failure.exception.recoverable)
            self.assertEqual(failure.exception.partial["incremental_calls"], 3)
            self.assertEqual(failure.exception.partial["incremental_cost"], 0.02)

    def test_root_launch_exception_is_conservatively_nonrecoverable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "states" / "action-000.json"
            with patch(
                "adaptive_rollout.runner._run_harbor",
                side_effect=TimeoutError("connection lost"),
            ):
                with self.assertRaises(ContinuationFailure) as failure:
                    run_root_rollout(
                        task_id="task-1",
                        model="model-1",
                        job_name="root",
                        run_id="action-000",
                        swebench_root=root,
                        out_root=root / "out",
                        run_root=root / "run",
                        env={},
                        agent_env=[],
                        budget_config={
                            "remaining_api_calls": 3,
                            "remaining_cost_usd": 0.02,
                            "remaining_wall_seconds": 100,
                        },
                        rollout_state_path=state_path,
                        experiment_identity="identity",
                    )

            self.assertEqual(failure.exception.stage, "ambiguous_rollout_failure")
            self.assertFalse(failure.exception.recoverable)
            self.assertEqual(failure.exception.partial["incremental_calls"], 3)
            self.assertTrue(state_path.with_suffix(".launch.json").exists())


if __name__ == "__main__":
    unittest.main()
