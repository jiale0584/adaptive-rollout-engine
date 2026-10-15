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
from adaptive_rollout.estimator import LogisticPredictor
from adaptive_rollout.features import PREFIX_FEATURE_NAMES
from adaptive_rollout.runner import ContinuationFailure


def write_checkpoint(path: Path) -> dict:
    path.mkdir()
    state = {
        "messages": [
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": "work",
                "extra": {
                    "response": {
                        "usage": {
                            "prompt_tokens": 7,
                            "completion_tokens": 2,
                            "prompt_tokens_details": {"cached_tokens": 5},
                        }
                    }
                },
            },
        ]
    }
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
    def test_trace_two_stage_executes_same_root_fallback_without_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "v2" / "tasks" / "task").mkdir(parents=True)
            calls = []

            def root_rollout(**kwargs):
                index = len(calls)
                calls.append(kwargs)
                job = root / f"root-job-{index}"
                (job / "trial" / "agent").mkdir(parents=True)
                record = root / f"root-{index}.json"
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
                        "incremental_calls": 2,
                        "incremental_cost": 0.004,
                        "regrade_reward": 0.0,
                        "final_api_calls": 2,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": f"root-{index}",
                        "first_effective_modification": None,
                        "timing": {"rollout_wall_seconds": 2, "regrade_wall_seconds": 1},
                    },
                    job,
                    root / f"regrade-{index}",
                )

            config = {
                "experiment_id": "trace-fallback-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "trace_contrastive",
                "trace_two_stage": {
                    "root_budget": 2,
                    "expansion_factor": 1,
                    "prefix_success_probability": 0.5,
                },
                "root_tasks": [
                    {"candidate_id": "root-task", "task_id": "task", "success_probability": 0.5}
                ],
                "action_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 10},
                "total_budget": {"model_calls": 8, "cost_usd": 0.04, "wall_seconds": 40},
                "max_actions": 4,
                "post_rollout_wall_reserve_seconds": 2,
                "max_concurrent_rollouts": 2,
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_root_rollout", side_effect=root_rollout
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation"
            ) as continuation:
                output = run_controller(config, config_base=root)

            result = json.loads(output.read_text())
            self.assertEqual(len(calls), 4)
            continuation.assert_not_called()
            self.assertEqual(
                [row["trace_stage"] for row in result["observations"]],
                ["root", "root", "fallback_root", "fallback_root"],
            )
            self.assertEqual(result["trace_two_stage"]["fallback_root_rollouts"], {"root-task": 2})

    def test_trace_two_stage_hands_root_prefixes_to_local_branches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "v2" / "tasks" / "task").mkdir(parents=True)
            root_calls = []
            branch_calls = []

            def root_rollout(**kwargs):
                index = len(root_calls)
                root_calls.append(kwargs)
                job = root / f"root-job-{index}"
                checkpoint = job / "trial" / "agent" / "checkpoints" / "step-0001"
                checkpoint.parent.mkdir(parents=True)
                manifest = write_checkpoint(checkpoint)
                manifest.update({"task_id": "task", "run_id": f"root-{index}", "step": 1})
                manifest["agent"]["api_calls"] = 1
                (checkpoint / "manifest.json").write_text(json.dumps(manifest))
                record = root / f"root-{index}.json"
                record.write_text(json.dumps({"steps": [{"source": "agent", "usage": {}}, {"source": "agent", "usage": {}}]}))
                return (
                    {
                        "branch_record_path": str(record),
                        "incremental_calls": 2,
                        "incremental_cost": 0.004,
                        "regrade_reward": float(index),
                        "final_api_calls": 2,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": f"root-{index}",
                        "first_effective_modification": None,
                        "timing": {"rollout_wall_seconds": 2, "regrade_wall_seconds": 1},
                    },
                    job,
                    root / f"root-regrade-{index}",
                )

            def continuation(**kwargs):
                index = len(branch_calls)
                branch_calls.append(kwargs)
                record = root / f"branch-{index}.json"
                record.write_text(json.dumps({"steps": [{"source": "agent", "usage": {}}, {"source": "agent", "usage": {}}]}))
                return (
                    {
                        "branch_record_path": str(record),
                        "incremental_calls": 1,
                        "incremental_cost": 0.002,
                        "regrade_reward": float(index % 2),
                        "final_api_calls": 2,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": f"branch-{index}",
                        "first_effective_modification": None,
                        "timing": {"rollout_wall_seconds": 2, "regrade_wall_seconds": 1},
                    },
                    root / f"branch-job-{index}",
                    root / f"branch-regrade-{index}",
                )

            config = {
                "experiment_id": "trace-two-stage-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "trace_contrastive",
                "trace_two_stage": {
                    "root_budget": 2,
                    "expansion_factor": 1,
                    "prefix_success_probability": 0.5,
                },
                "root_tasks": [
                    {"candidate_id": "root-task", "task_id": "task", "success_probability": 0.5}
                ],
                "action_budget": {"model_calls": 1, "cost_usd": 0.01, "wall_seconds": 10},
                "root_action_budget": {"model_calls": 2, "cost_usd": 0.01, "wall_seconds": 10},
                "prefix_action_budget": {"model_calls": 1, "cost_usd": 0.01, "wall_seconds": 10},
                "total_budget": {"model_calls": 8, "cost_usd": 0.04, "wall_seconds": 40},
                "max_actions": 4,
                "post_rollout_wall_reserve_seconds": 2,
                "max_concurrent_rollouts": 2,
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_root_rollout", side_effect=root_rollout
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation", side_effect=continuation
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint", side_effect=RuntimeError("terminal")
            ):
                output = run_controller(config, config_base=root)

            result = json.loads(output.read_text())
            self.assertEqual(len(root_calls), 2)
            self.assertEqual(len(branch_calls), 2)
            self.assertTrue(all(call["checkpoint_every"] == 1 for call in root_calls))
            self.assertEqual(
                [row["trace_stage"] for row in result["observations"]],
                ["root", "root", "prefix", "prefix"],
            )
            prefixes = result["trace_two_stage"]["extracted_prefixes"]
            self.assertEqual(len(prefixes), 2)
            self.assertEqual(
                {row["factual_reward_provenance"] for row in prefixes},
                {"root_terminal_factual_suffix"},
            )
            self.assertEqual(result["shared_prefix_cost_usd"], 0.0)
            self.assertAlmostEqual(result["budget_matched_model_cost_usd"], 0.012)

    def test_trace_contrastive_dispatches_through_harbor_runner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            write_checkpoint(checkpoint)
            branch_record = root / "branch.json"
            branch_record.write_text(
                json.dumps(
                    {
                        "steps": [
                            {"source": "agent", "usage": {}},
                            {
                                "source": "agent",
                                "usage": {"input_tokens": 10, "output_tokens": 2},
                            },
                        ]
                    }
                )
            )
            summary = {
                "branch_record_path": str(branch_record),
                "incremental_calls": 1,
                "incremental_cost": 0.005,
                "regrade_reward": 1.0,
                "final_api_calls": 2,
                "termination_reason": "LimitsExceeded",
                "patch_sha256": "patch",
                "first_effective_modification": {"step": 2},
                "timing": {"rollout_wall_seconds": 4, "regrade_wall_seconds": 2},
            }
            estimate = BudgetValueEstimate(
                success_probability=0.5,
                sample_count=0,
                expected_incremental_cost_usd=0.005,
                budget=RemainingBudget(1, 0.01, 20),
                uncertainty_lower=0.0,
                uncertainty_upper=1.0,
                source="fixture",
            )
            estimator = unittest.mock.Mock()
            estimator.estimate.return_value = estimate
            estimator.to_dict.return_value = {"type": "fixture"}
            predictor = LogisticPredictor(
                intercept=0.0,
                coefficients={name: 0.0 for name in PREFIX_FEATURE_NAMES},
                means={name: 0.0 for name in PREFIX_FEATURE_NAMES},
                scales={name: 1.0 for name in PREFIX_FEATURE_NAMES},
                l2=1.0,
                iterations=1,
                training_successes=1,
                training_continuations=2,
            )
            model_path = root / "runtime-model.json"
            model_path.write_text(
                json.dumps(
                    {"model_version": "fixture-v1", "logistic": predictor.to_dict()}
                )
            )
            model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
            config = {
                "experiment_id": "trace-runtime-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "trace_contrastive",
                "total_budget": {"model_calls": 2, "cost_usd": 0.011, "wall_seconds": 30},
                "action_budget": {"model_calls": 1, "cost_usd": 0.01, "wall_seconds": 20},
                "post_rollout_wall_reserve_seconds": 5,
                "max_actions": 1,
                "evidence_sources": [{"path": str(root), "role": "formal_continuation"}],
                "logistic_model": {
                    "path": str(model_path),
                    "sha256": model_sha256,
                },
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
            ) as estimator_factory, patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                return_value=(summary, root / "rollout", root / "regrade"),
            ) as run, patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                side_effect=RuntimeError("no final checkpoint fixture"),
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            run.assert_called_once()
            loaded_predictor = estimator_factory.call_args.kwargs["predictor"]
            self.assertIsInstance(loaded_predictor, LogisticPredictor)
            self.assertEqual(
                estimator_factory.call_args.kwargs["predictor_version"], "fixture-v1"
            )
            query = estimator.estimate.call_args.args[0]
            self.assertEqual(set(query.checkpoint_features), set(PREFIX_FEATURE_NAMES))
            estimator.observe.assert_called_once()
            self.assertEqual(result["strategy"], "trace_contrastive")
            self.assertEqual(len(result["trajectory_tree"]["edges"]), 1)
            self.assertEqual(
                result["decisions"][0]["decision"]["inputs"]["objective"],
                "prefix_factual_bootstrap",
            )

    def test_trace_continue_uses_generated_checkpoint_reward_as_factual(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            child = root / "child"
            write_checkpoint(checkpoint)
            write_checkpoint(child)
            child_manifest = json.loads((child / "manifest.json").read_text())
            child_manifest["step"] = 2
            child_manifest["run_id"] = "child-prefix"
            (child / "manifest.json").write_text(json.dumps(child_manifest))
            branch_record = root / "branch.json"
            branch_record.write_text(
                json.dumps(
                    {
                        "steps": [
                            {"source": "agent", "usage": {}},
                            {"source": "agent", "usage": {}},
                        ]
                    }
                )
            )

            def summary(reward: float, final_calls: int) -> dict:
                return {
                    "branch_record_path": str(branch_record),
                    "incremental_calls": 1,
                    "incremental_cost": 0.005,
                    "regrade_reward": reward,
                    "final_api_calls": final_calls,
                    "termination_reason": "LimitsExceeded",
                    "patch_sha256": f"patch-{final_calls}",
                    "first_effective_modification": None,
                    "timing": {
                        "rollout_wall_seconds": 4,
                        "regrade_wall_seconds": 2,
                    },
                }

            estimate = BudgetValueEstimate(
                success_probability=0.5,
                sample_count=0,
                expected_incremental_cost_usd=0.005,
                budget=RemainingBudget(1, 0.01, 20),
                uncertainty_lower=0.0,
                uncertainty_upper=1.0,
                source="fixture",
            )
            estimator = unittest.mock.Mock()
            estimator.estimate.return_value = estimate
            estimator.to_dict.return_value = {"type": "fixture"}
            config = {
                "experiment_id": "trace-continue-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "trace_contrastive",
                "total_budget": {
                    "model_calls": 3,
                    "cost_usd": 0.021,
                    "wall_seconds": 50,
                },
                "action_budget": {
                    "model_calls": 1,
                    "cost_usd": 0.01,
                    "wall_seconds": 20,
                },
                "post_rollout_wall_reserve_seconds": 5,
                "max_actions": 2,
                "max_concurrent_rollouts": 1,
                "max_branches_per_candidate": 1,
                "evidence_sources": [
                    {"path": str(root), "role": "formal_continuation"}
                ],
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
                side_effect=[
                    (summary(1.0, 2), root / "rollout-1", root / "regrade-1"),
                    (summary(0.0, 3), root / "rollout-2", root / "regrade-2"),
                ],
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                side_effect=[child, RuntimeError("no next checkpoint")],
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            self.assertEqual(
                [row["action"] for row in result["observations"]],
                ["branch", "continue"],
            )
            second = result["decisions"][1]["decision"]
            self.assertEqual(second["inputs"]["observed_rewards"], [1.0])
            self.assertNotEqual(
                result["observations"][0]["contrast_group_id"],
                result["observations"][1]["contrast_group_id"],
            )
            self.assertEqual(
                result["rl_oriented_metrics"]["informative_prefix_groups"], 1
            )
            self.assertEqual(
                result["rl_oriented_metrics"]["success_failure_pair_count"], 1
            )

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
                "total_budget": {"model_calls": 3, "cost_usd": 0.011, "wall_seconds": 100},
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
            self.assertEqual(result["shared_prefix_usage"]["input_tokens"], 7)
            self.assertEqual(result["shared_prefix_usage"]["cached_tokens"], 5)
            self.assertEqual(result["shared_prefix_usage"]["output_tokens"], 2)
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
                "total_budget": {"model_calls": 3, "cost_usd": 0.011, "wall_seconds": 200},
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
                partial={
                    "rollout_complete": True,
                    "incremental_calls": 2,
                    "rollout_wall_seconds": 40,
                    "regrade_wall_seconds": 5,
                },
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
            self.assertEqual(decision["settled_usage"]["wall_seconds"], 50)
            self.assertEqual(result["remaining_budget"]["wall_seconds"], 150)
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
                    "model_calls": 5,
                    "cost_usd": 0.021,
                    "wall_seconds": 200,
                    "input_tokens": 107,
                    "output_tokens": 22,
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
                    "model_calls": 3,
                    "cost_usd": 0.011,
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

    def test_adaptive_waits_for_reward_before_rebranching_same_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints = []
            for index in range(2):
                checkpoint = root / f"checkpoint-{index}"
                manifest = write_checkpoint(checkpoint)
                manifest["run_id"] = f"prefix-{index}"
                manifest["step"] = index + 1
                (checkpoint / "manifest.json").write_text(json.dumps(manifest))
                checkpoints.append(checkpoint)

            evidence = root / "evidence"
            evidence.mkdir()
            evidence_row = {
                "schema_version": DATASET_SCHEMA_VERSION,
                "experiment_id": "history",
                "task_id": "task",
                "checkpoint_id": "unrelated",
                "checkpoint_fingerprint": "unrelated",
                "branch_id": "branch-000",
                "attempt": 1,
                "status": "completed",
                "model": "model",
                "sampling_config": {},
                "budget_config": {
                    "remaining_api_calls": 1,
                    "remaining_cost_usd": 0.005,
                    "remaining_wall_seconds": 10,
                },
                "value_reward": 0.0,
                "incremental": {"api_calls": 1, "cost_usd": 0.001},
            }
            (evidence / "continuations.jsonl").write_text(
                json.dumps(evidence_row) + "\n"
            )

            lock = threading.Lock()
            intervals: dict[str, list[list[float]]] = {"first": [], "second": []}

            def continuation(**kwargs):
                candidate_id = "first" if "first" in kwargs["job_name"] else "second"
                with lock:
                    attempt = len(intervals[candidate_id])
                    interval = [time.monotonic()]
                    intervals[candidate_id].append(interval)
                time.sleep(0.12 if candidate_id == "first" and attempt == 0 else 0.03)
                interval.append(time.monotonic())
                record = root / f"{candidate_id}-{attempt}.json"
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
                        "regrade_reward": 1.0,
                        "final_api_calls": 2,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": f"{candidate_id}-{attempt}",
                        "first_effective_modification": None,
                        "timing": {
                            "rollout_wall_seconds": 1,
                            "regrade_wall_seconds": 1,
                        },
                    },
                    root / f"{candidate_id}-{attempt}-rollout",
                    root / f"{candidate_id}-{attempt}-regrade",
                )

            config = {
                "experiment_id": "adaptive-rebranch-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "adaptive",
                "strategy_config": {"stop_on_success": False},
                "total_budget": {
                    "model_calls": 5,
                    "cost_usd": 0.021,
                    "wall_seconds": 40,
                },
                "action_budget": {
                    "model_calls": 1,
                    "cost_usd": 0.005,
                    "wall_seconds": 10,
                },
                "max_actions": 4,
                "max_concurrent_rollouts": 2,
                "max_branches_per_candidate": 2,
                "max_continuations_per_candidate": 0,
                "shared_prefix_accounting": "externally_charged",
                "evidence_sources": [
                    {"path": str(evidence), "role": "formal_continuation"}
                ],
                "candidates": [
                    {
                        "candidate_id": candidate_id,
                        "task_id": "task",
                        "checkpoint_path": str(checkpoint),
                    }
                    for candidate_id, checkpoint in zip(
                        ("first", "second"), checkpoints
                    )
                ],
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_checkpoint_continuation",
                side_effect=continuation,
            ), patch(
                "adaptive_rollout.controller_runtime._find_checkpoint",
                side_effect=RuntimeError("no checkpoint fixture"),
            ):
                output = run_controller(config, config_base=root)

            result = json.loads(output.read_text())
            first_initial = intervals["first"][0]
            second_initial = intervals["second"][0]
            self.assertLess(
                max(first_initial[0], second_initial[0]),
                min(first_initial[1], second_initial[1]),
            )
            for candidate_intervals in intervals.values():
                self.assertEqual(len(candidate_intervals), 2)
                self.assertGreaterEqual(
                    candidate_intervals[1][0], candidate_intervals[0][1]
                )

            second_decision = result["decisions"][2]
            self.assertEqual(second_decision["decision"]["candidate_id"], "second")
            self.assertEqual(second_decision["observed_rewards_before"]["second"], [1.0])
            self.assertEqual(second_decision["observed_rewards_before"]["first"], [])
            self.assertEqual(second_decision["decision"]["estimate"]["sample_count"], 1)
            self.assertEqual(
                second_decision["decision"]["estimate"]["source"],
                "exact_checkpoint_budget_with_online_observation",
            )
            self.assertEqual(
                second_decision["decision"]["inputs"]["posterior_mean"],
                second_decision["decision"]["estimate"]["success_probability"],
            )
            self.assertEqual(
                second_decision["decision"]["inputs"]["cold_start_bonus"], 0.0
            )
            self.assertEqual(result["estimator"]["online_observations"], 4)

    def test_root_rollouts_share_parallel_budget_infrastructure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for task_id in ("task-a", "task-b"):
                (root / "v2" / "tasks" / task_id).mkdir(parents=True)
            intervals = {}
            lock = threading.Lock()

            def root_rollout(**kwargs):
                run_id = kwargs["run_id"]
                record = root / f"{run_id}.json"
                record.write_text(
                    json.dumps(
                        {
                            "steps": [
                                {
                                    "source": "agent",
                                    "usage": {
                                        "input_tokens": 20,
                                        "cached_tokens": 10,
                                        "output_tokens": 3,
                                    },
                                }
                            ]
                        }
                    )
                )
                with lock:
                    intervals[run_id] = [time.monotonic()]
                time.sleep(0.04)
                with lock:
                    intervals[run_id].append(time.monotonic())
                return (
                    {
                        "branch_record_path": str(record),
                        "incremental_calls": 1,
                        "incremental_cost": 0.003,
                        "regrade_reward": 0.0,
                        "final_api_calls": 1,
                        "termination_reason": "LimitsExceeded",
                        "patch_sha256": run_id,
                        "first_effective_modification": None,
                        "timing": {
                            "rollout_wall_seconds": 2,
                            "regrade_wall_seconds": 1,
                            "agent_seconds": 1,
                            "model_seconds": 0.5,
                            "tool_seconds": 0.5,
                            "patch_export_seconds": 0.1,
                            "sandbox_and_harbor_overhead_seconds": 0.9,
                        },
                    },
                    root / f"{run_id}-rollout",
                    root / f"{run_id}-regrade",
                )

            config = {
                "experiment_id": "root-parallel-test",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "root",
                "root_tasks": [
                    {"candidate_id": "root-a", "task_id": "task-a"},
                    {"candidate_id": "root-b", "task_id": "task-b"},
                ],
                "root_plan": [
                    {"candidate_id": "root-a", "action": "root"},
                    {"candidate_id": "root-b", "action": "root"},
                ],
                "total_budget": {
                    "model_calls": 4,
                    "cost_usd": 0.02,
                    "wall_seconds": 40,
                },
                "action_budget": {
                    "model_calls": 2,
                    "cost_usd": 0.01,
                    "wall_seconds": 20,
                },
                "max_actions": 2,
                "max_concurrent_rollouts": 2,
                "max_root_rollouts_per_task": 1,
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_root_rollout",
                side_effect=root_rollout,
            ):
                output = run_controller(config, config_base=root)
            result = json.loads(output.read_text())
            first, second = intervals.values()
            self.assertLess(max(first[0], second[0]), min(first[1], second[1]))
            self.assertEqual(result["schema_version"], "are-controller-run-v0.3")
            self.assertEqual(result["shared_prefix_cost_usd"], 0.0)
            self.assertEqual(result["incremental_model_cost_usd"], 0.006)
            self.assertEqual(result["budget_matched_model_cost_usd"], 0.006)
            self.assertEqual(
                [row["action"] for row in result["observations"]], ["root", "root"]
            )
            self.assertTrue(
                all(row["checkpoint_path"] is None for row in result["observations"])
            )

    def test_root_regrade_retry_uses_existing_action_wall_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "v2" / "tasks" / "task-a").mkdir(parents=True)
            record = root / "root.json"
            record.write_text(
                json.dumps(
                    {
                        "steps": [{"source": "agent", "usage": {}}],
                    }
                )
            )
            success = {
                "branch_record_path": str(record),
                "incremental_calls": 1,
                "incremental_cost": 0.003,
                "regrade_reward": 0.0,
                "final_api_calls": 1,
                "termination_reason": "Submitted",
                "patch_sha256": "patch",
                "first_effective_modification": None,
                "timing": {"rollout_wall_seconds": 40, "regrade_wall_seconds": 5},
            }
            failure = ContinuationFailure(
                "temporary regrade failure",
                stage="regrade_failure",
                recoverable=True,
                partial={
                    "rollout_complete": True,
                    "rollout_wall_seconds": 40,
                    "regrade_wall_seconds": 5,
                    "incremental_calls": 1,
                    "incremental_cost": 0.003,
                },
            )
            config = {
                "experiment_id": "root-regrade-retry",
                "output_dir": str(root / "output"),
                "swebench_root": str(root),
                "model": "model",
                "strategy": "root",
                "root_tasks": [{"candidate_id": "root-a", "task_id": "task-a"}],
                "total_budget": {
                    "model_calls": 2,
                    "cost_usd": 0.01,
                    "wall_seconds": 100,
                },
                "action_budget": {
                    "model_calls": 2,
                    "cost_usd": 0.01,
                    "wall_seconds": 100,
                },
                "post_rollout_wall_reserve_seconds": 20,
                "max_actions": 1,
                "max_action_retries": 1,
            }
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch(
                "adaptive_rollout.controller_runtime.validate_sandbox_provider"
            ), patch(
                "adaptive_rollout.controller_runtime.run_root_rollout",
                side_effect=[failure, (success, root / "rollout", root / "regrade")],
            ) as rollout:
                output = run_controller(config, config_base=root)

            result = json.loads(output.read_text())
            self.assertEqual(rollout.call_count, 2)
            self.assertEqual(result["completed_actions"], 1)
            self.assertEqual(result["remaining_budget"]["wall_seconds"], 50)
            self.assertEqual(result["observations"][0]["retry_wall_seconds"], 5)


if __name__ == "__main__":
    unittest.main()
