from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.controller import BudgetValueEstimate, RemainingBudget
from adaptive_rollout.controller_runtime import run_controller
from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION, checkpoint_fingerprint
from adaptive_rollout.runner import ContinuationFailure


def write_checkpoint(path: Path) -> dict:
    path.mkdir()
    state = {"messages": [{"role": "user", "content": "task"}]}
    files = {
        "agent_state.json": json.dumps(state).encode(),
        "staged.patch": b"",
        "unstaged.patch": b"",
        "untracked.tar.gz": b"fixture",
        "git_status.txt": b"",
    }
    for name, content in files.items():
        (path / name).write_bytes(content)
    manifest = {
        "checkpoint_version": 1,
        "task_id": "task",
        "run_id": "prefix",
        "step": 1,
        "repo": {"base_commit": "abc", "untracked_files": []},
        "agent": {"api_calls": 1, "cost_usd": 0.001, "message_count": 1},
        "files": {
            name: hashlib.sha256(content).hexdigest() for name, content in files.items()
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class ControllerRuntimeTest(unittest.TestCase):
    def test_executes_selected_branch_and_updates_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            manifest = write_checkpoint(checkpoint)
            evidence = root / "evidence"
            evidence.mkdir()
            (evidence / "continuations.jsonl").write_text(
                json.dumps(
                    {
                        "schema_version": DATASET_SCHEMA_VERSION,
                        "experiment_id": "history",
                        "task_id": "task",
                        "checkpoint_id": "step-0001",
                        "checkpoint_fingerprint": checkpoint_fingerprint(manifest),
                        "branch_id": "branch-000",
                        "attempt": 1,
                        "status": "completed",
                        "model": "model",
                        "sampling_config": {},
                        "budget_config": {
                            "remaining_api_calls": 2,
                            "remaining_cost_usd": 0.01,
                            "remaining_wall_seconds": 100,
                        },
                        "value_reward": 0.0,
                        "incremental": {"api_calls": 2, "cost_usd": 0.005},
                    }
                )
                + "\n"
            )
            branch_record = root / "branch.json"
            branch_record.write_text(
                json.dumps(
                    {
                        "steps": [
                            {"source": "agent", "usage": {}},
                            {
                                "source": "agent",
                                "usage": {
                                    "input_tokens": 10,
                                    "cached_tokens": 8,
                                    "output_tokens": 2,
                                },
                            },
                            {
                                "source": "agent",
                                "usage": {
                                    "input_tokens": 20,
                                    "cached_tokens": 16,
                                    "output_tokens": 3,
                                },
                            },
                        ]
                    }
                )
            )
            summary = {
                "branch_record_path": str(branch_record),
                "incremental_calls": 2,
                "incremental_cost": 0.005,
                "regrade_reward": 0.0,
                "final_api_calls": 3,
                "termination_reason": "LimitsExceeded",
                "patch_sha256": "empty",
                "first_effective_modification": None,
                "timing": {
                    "rollout_wall_seconds": 10,
                    "regrade_wall_seconds": 5,
                },
            }
            config = {
                "experiment_id": "controller-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "sampling": {},
                "sandbox_provider": "alibaba-e2b",
                "strategy": "adaptive",
                "strategy_config": {"stop_on_success": True},
                "total_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 100},
                "action_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 100},
                "max_actions": 1,
                "max_branches_per_candidate": 1,
                "evidence_sources": [
                    {"path": str(evidence), "role": "formal_continuation"}
                ],
                "candidates": [
                    {
                        "candidate_id": "candidate",
                        "task_id": "task",
                        "checkpoint_path": str(checkpoint),
                        "expected_step": 1,
                    }
                ],
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                return_value=(summary, root / "rollout", root / "regrade"),
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                side_effect=RuntimeError("no checkpoint fixture"),
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            self.assertEqual(result["completed_actions"], 1)
            self.assertEqual(result["observations"][0]["action"], "branch")
            self.assertEqual(result["remaining_budget"]["model_calls"], 0)
            self.assertEqual(
                result["observations"][0]["incremental_tokens"]["input_tokens"], 30
            )

    def test_failure_is_retried_finitely_and_finalized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            write_checkpoint(checkpoint)
            config = {
                "experiment_id": "controller-failure-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "fixed",
                "fixed_plan": [{"candidate_id": "candidate", "action": "branch"}],
                "total_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 100},
                "action_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 100},
                "max_actions": 1,
                "max_action_retries": 1,
                "candidates": [
                    {
                        "candidate_id": "candidate",
                        "task_id": "task",
                        "checkpoint_path": str(checkpoint),
                    }
                ],
            }
            failure = ContinuationFailure(
                "regrade unavailable",
                stage="regrade_failure",
                recoverable=True,
                partial={"rollout_complete": True, "incremental_calls": 2},
            )
            estimate = BudgetValueEstimate(
                success_probability=0.5,
                sample_count=0,
                expected_incremental_cost_usd=0.005,
                budget=RemainingBudget(2, 0.01, 100),
                uncertainty_lower=0.1,
                uncertainty_upper=0.9,
                source="fixture",
            )
            estimator = unittest.mock.Mock()
            estimator.estimate.return_value = estimate
            estimator.to_dict.return_value = {"type": "fixture"}
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.SmoothedEmpiricalBudgetEstimator.from_sources",
                return_value=estimator,
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                side_effect=failure,
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            self.assertEqual(result["failed_actions"], 1)
            self.assertEqual(len(result["infrastructure_failures"]), 2)
            decision = json.loads(
                (root / "output" / "decisions" / "decision-000.json").read_text()
            )
            self.assertEqual(decision["status"], "failed")
            self.assertEqual(decision["attempt"], 2)
            self.assertTrue(decision["failures"][0]["recoverable"])
            failures = list((root / "output" / "failures").glob("failure-*.json"))
            self.assertEqual(len(failures), 2)

    def test_two_rollouts_overlap_and_settle_reserved_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints = []
            for index in range(2):
                checkpoint = root / f"checkpoint-{index}"
                write_checkpoint(checkpoint)
                checkpoints.append(checkpoint)
            lock = threading.Lock()
            intervals: dict[str, list[float]] = {}

            def continuation(**kwargs):
                name = kwargs["job_name"]
                branch_record = root / f"{name}.json"
                branch_record.write_text(
                    json.dumps(
                        {
                            "steps": [
                                {"source": "agent", "usage": {}},
                                {
                                    "source": "agent",
                                    "usage": {
                                        "input_tokens": 10,
                                        "cached_tokens": 8,
                                        "output_tokens": 2,
                                    },
                                },
                            ]
                        }
                    )
                )
                with lock:
                    intervals[name] = [time.monotonic()]
                time.sleep(0.08 if "first" in name else 0.03)
                with lock:
                    intervals[name].append(time.monotonic())
                summary = {
                    "branch_record_path": str(branch_record),
                    "incremental_calls": 1,
                    "incremental_cost": 0.004,
                    "regrade_reward": 0.0,
                    "final_api_calls": 2,
                    "termination_reason": "LimitsExceeded",
                    "patch_sha256": name,
                    "first_effective_modification": None,
                    "timing": {
                        "rollout_wall_seconds": 0.05,
                        "regrade_wall_seconds": 0.02,
                    },
                }
                return summary, root / f"{name}-rollout", root / f"{name}-regrade"

            config = {
                "experiment_id": "parallel-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "fixed",
                "fixed_plan": [
                    {"candidate_id": "first", "action": "branch"},
                    {"candidate_id": "second", "action": "branch"},
                ],
                "total_budget": {
                    "model_calls": 4,
                    "cost_usd": 0.02,
                    "wall_seconds": 200,
                    "input_tokens": 100,
                    "output_tokens": 20,
                },
                "action_budget": {
                    "model_calls": 2,
                    "cost_usd": 0.01,
                    "wall_seconds": 100,
                    "input_tokens": 50,
                    "output_tokens": 10,
                },
                "max_actions": 2,
                "max_concurrent_rollouts": 2,
                "candidates": [
                    {
                        "candidate_id": name,
                        "task_id": "task",
                        "checkpoint_path": str(path),
                    }
                    for name, path in zip(("first", "second"), checkpoints)
                ],
            }
            estimate = BudgetValueEstimate(
                success_probability=0.5,
                sample_count=0,
                expected_incremental_cost_usd=0.004,
                budget=RemainingBudget(2, 0.01, 100),
                uncertainty_lower=0.1,
                uncertainty_upper=0.9,
                source="fixture",
            )
            estimator = unittest.mock.Mock()
            estimator.estimate.return_value = estimate
            estimator.to_dict.return_value = {"type": "fixture"}
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.SmoothedEmpiricalBudgetEstimator.from_sources",
                return_value=estimator,
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                side_effect=continuation,
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                side_effect=RuntimeError("no checkpoint fixture"),
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            first, second = intervals.values()
            self.assertLess(max(first[0], second[0]), min(first[1], second[1]))
            self.assertEqual(result["max_concurrent_rollouts"], 2)
            self.assertEqual(result["completed_actions"], 2)
            self.assertEqual(result["reserved_budget"]["cost_usd"], 0.0)
            self.assertAlmostEqual(result["remaining_budget"]["cost_usd"], 0.012)
            self.assertEqual(result["observations"][0]["candidate_id"], "second")
            second_decision = result["decisions"][1]
            self.assertAlmostEqual(
                second_decision["reserved_budget_before"]["cost_usd"], 0.01
            )
            self.assertEqual(second_decision["observed_rewards_before"]["first"], [])

    def test_adaptive_waits_for_completed_checkpoint_before_continue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            write_checkpoint(checkpoint)
            calls = []

            def continuation(**kwargs):
                calls.append(kwargs)
                record = root / f"branch-{len(calls)}.json"
                record.write_text(
                    json.dumps(
                        {
                            "steps": [
                                {"source": "agent", "usage": {}},
                                {"source": "agent", "usage": {}},
                            ]
                        }
                    )
                )
                return (
                    {
                        "branch_record_path": str(record),
                        "incremental_calls": 1,
                        "incremental_cost": 0.001,
                        "regrade_reward": 0.0,
                        "final_api_calls": 2,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": str(len(calls)),
                        "first_effective_modification": None,
                        "timing": {
                            "rollout_wall_seconds": 1,
                            "regrade_wall_seconds": 1,
                        },
                    },
                    root / f"rollout-{len(calls)}",
                    root / f"regrade-{len(calls)}",
                )

            estimate = BudgetValueEstimate(
                success_probability=0.5,
                sample_count=0,
                expected_incremental_cost_usd=0.001,
                budget=RemainingBudget(1, 0.005, 10),
                uncertainty_lower=0.1,
                uncertainty_upper=0.9,
                source="fixture",
            )
            estimator = unittest.mock.Mock()
            estimator.estimate.return_value = estimate
            estimator.to_dict.return_value = {"type": "fixture"}
            config = {
                "experiment_id": "adaptive-dependency-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "adaptive",
                "strategy_config": {"stop_on_success": False},
                "total_budget": {
                    "model_calls": 2,
                    "cost_usd": 0.01,
                    "wall_seconds": 20,
                },
                "action_budget": {
                    "model_calls": 1,
                    "cost_usd": 0.005,
                    "wall_seconds": 10,
                },
                "max_actions": 2,
                "max_concurrent_rollouts": 2,
                "max_branches_per_candidate": 1,
                "max_continuations_per_candidate": 1,
                "candidates": [
                    {
                        "candidate_id": "candidate",
                        "task_id": "task",
                        "checkpoint_path": str(checkpoint),
                    }
                ],
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.SmoothedEmpiricalBudgetEstimator.from_sources",
                return_value=estimator,
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                side_effect=continuation,
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                return_value=checkpoint,
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            self.assertEqual([row["action"] for row in result["observations"]], ["branch", "continue"])
            self.assertEqual(result["decisions"][1]["observed_rewards_before"]["candidate"], [0.0])
            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
