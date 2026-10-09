from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from adaptive_rollout.dataset import collect_dataset, validate_dataset_config
from adaptive_rollout.runner import ContinuationFailure


class PrefixValueDatasetTest(unittest.TestCase):
    def test_validates_planned_missing_checkpoints_without_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_id = "task-1"
            (root / "swebench" / "v2" / "tasks" / task_id).mkdir(parents=True)
            config = {
                "swebench_root": str(root / "swebench"),
                "continuations_per_checkpoint": 1,
                "budget": {"remaining_cost_usd": 0.02},
                "tasks": [
                    {
                        "task_id": task_id,
                        "checkpoints": [
                            {
                                "path": "missing/step-0003",
                                "expected_step": 3,
                            }
                        ],
                    }
                ],
            }
            plan = validate_dataset_config(
                config,
                config_base=root,
                allow_missing_checkpoints=True,
            )
            self.assertFalse(plan["ready_for_collection"])
            self.assertEqual(plan["missing_checkpoint_count"], 1)
            self.assertIsNone(plan["unique_checkpoint_states"])
            self.assertEqual(
                plan["configured_incremental_model_cost_limit_usd"], 0.02
            )

    def test_collects_same_state_and_excludes_infrastructure_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            agent_state = {
                "messages": [
                    {
                        "role": "assistant",
                        "extra": {
                            "response": {
                                "usage": {
                                    "prompt_tokens": 10,
                                    "completion_tokens": 2,
                                    "prompt_tokens_details": {"cached_tokens": 4},
                                }
                            }
                        },
                    },
                    {
                        "role": "assistant",
                        "extra": {
                            "response": {
                                "usage": {
                                    "prompt_tokens": 20,
                                    "completion_tokens": 3,
                                    "prompt_tokens_details": {"cached_tokens": 8},
                                }
                            }
                        },
                    },
                ]
            }
            files = {
                "agent_state.json": json.dumps(agent_state).encode(),
                "staged.patch": b"",
                "unstaged.patch": b"",
                "untracked.tar.gz": b"fixture",
                "git_status.txt": b"",
            }
            for name, content in files.items():
                (checkpoint / name).write_bytes(content)
            manifest = {
                "checkpoint_version": 1,
                "task_id": "task-1",
                "run_id": "prefix-run",
                "step": 2,
                "repo": {"base_commit": "abc", "untracked_files": []},
                "agent": {"api_calls": 2, "cost_usd": 0.25, "message_count": 6},
                "files": {
                    name: hashlib.sha256(content).hexdigest()
                    for name, content in files.items()
                },
            }
            (checkpoint / "manifest.json").write_text(json.dumps(manifest))

            calls: list[str] = []

            def executor(**kwargs: Any) -> dict[str, Any]:
                branch_id = kwargs["branch_id"]
                calls.append(branch_id)
                if branch_id == "branch-002" and calls.count(branch_id) == 1:
                    raise RuntimeError("sandbox unavailable")
                reward = 1.0 if branch_id == "branch-000" else 0.0
                record_path = kwargs["run_root"] / "branches" / branch_id / "branch.json"
                record_path.parent.mkdir(parents=True, exist_ok=True)
                branch_record = {
                    "metrics": {
                        "input_tokens": 40,
                        "output_tokens": 8,
                        "cached_tokens": 15,
                    },
                    "steps": [
                        {"source": "agent", "actions": [{}]},
                        {"source": "agent", "actions": [{}]},
                        {"source": "agent", "actions": [{}, {}]},
                    ],
                }
                record_path.write_text(json.dumps(branch_record))
                return {
                    "branch_id": branch_id,
                    "harbor_job": f"job-{branch_id}",
                    "incremental_calls": 1,
                    "incremental_cost": 0.1,
                    "rollout_reward": reward,
                    "regrade_reward": reward,
                    "patch_sha256": branch_id,
                    "termination_reason": "Submitted",
                    "restore_seconds": 0.2,
                    "branch_record_path": str(record_path),
                }

            config = {
                "experiment_id": "fixture-experiment",
                "output_dir": "output",
                "model": "fixture-model",
                "sampling": {"temperature": 0.7},
                "budget": {
                    "remaining_api_calls": 3,
                    "restore_overhead_cost_usd": 0.01,
                },
                "continuations_per_checkpoint": 3,
                "tasks": [
                    {
                        "task_id": "task-1",
                        "checkpoints": [
                            {"checkpoint_id": "step-2", "path": str(checkpoint)}
                        ],
                    }
                ],
            }
            nested_config = {
                **config,
                "tasks": [
                    {
                        "task_id": "task-1",
                        "shared_prefix_trajectory": True,
                        "checkpoints": [
                            {"checkpoint_id": "a", "path": str(checkpoint)},
                            {"checkpoint_id": "b", "path": str(checkpoint)},
                        ],
                    }
                ],
            }
            nested_plan = validate_dataset_config(
                nested_config,
                config_base=root,
            )
            self.assertEqual(nested_plan["shared_prefix_cost_usd"], 0.25)

            output = collect_dataset(config, config_base=root, executor=executor)
            continuations = [
                json.loads(line)
                for line in (output / "continuations.jsonl").read_text().splitlines()
            ]
            values = [
                json.loads(line)
                for line in (output / "checkpoint_values.jsonl").read_text().splitlines()
            ]

            self.assertEqual(calls, ["branch-000", "branch-001", "branch-002"])
            self.assertEqual(len({row["checkpoint_fingerprint"] for row in continuations}), 1)
            self.assertEqual(values[0]["valid_continuations"], 2)
            self.assertEqual(values[0]["infrastructure_failures"], 1)
            self.assertEqual(values[0]["empirical_continuation_value"], 0.5)
            self.assertAlmostEqual(
                values[0]["cost_accounting"]["measured_model_cost_usd"], 0.45
            )
            self.assertIsNone(
                values[0]["cost_accounting"]["total_checkpoint_experiment_cost_usd"]
            )
            self.assertEqual(values[0]["cost_accounting"]["unaccounted_attempts"], 1)
            self.assertEqual(continuations[0]["incremental"]["input_tokens"], 10)
            self.assertEqual(continuations[0]["incremental"]["tool_steps"], 2)

            collect_dataset(config, config_base=root, executor=executor)
            self.assertEqual(calls.count("branch-000"), 1)
            self.assertEqual(calls.count("branch-001"), 1)
            self.assertEqual(calls.count("branch-002"), 2)
            retried_value = json.loads(
                (output / "checkpoint_values.jsonl").read_text().splitlines()[0]
            )
            self.assertEqual(retried_value["valid_continuations"], 3)
            self.assertEqual(retried_value["infrastructure_failures"], 0)
            self.assertEqual(retried_value["infrastructure_failure_attempts"], 1)
            self.assertFalse(retried_value["cost_accounting"]["fully_accounted"])

            failed_calls = 0

            def unrecoverable_executor(**kwargs: Any) -> dict[str, Any]:
                nonlocal failed_calls
                failed_calls += 1
                raise ContinuationFailure(
                    "missing canonical patch",
                    stage="artifact_retrieval_failure",
                    recoverable=False,
                )

            failed_config = {
                **config,
                "output_dir": "failed-output",
                "continuations_per_checkpoint": 1,
                "max_attempts_per_branch": 1,
            }
            failed_output = collect_dataset(
                failed_config,
                config_base=root,
                executor=unrecoverable_executor,
            )
            collect_dataset(
                failed_config,
                config_base=root,
                executor=unrecoverable_executor,
            )
            failed = json.loads(
                (failed_output / "continuations.jsonl").read_text().splitlines()[0]
            )
            self.assertEqual(failed_calls, 1)
            self.assertEqual(failed["failure_stage"], "artifact_retrieval_failure")
            self.assertFalse(failed["recoverable"])
            self.assertEqual(failed["retry_action"], "none")

            wrong_step_config = {
                **config,
                "output_dir": "wrong-step-output",
                "tasks": [
                    {
                        "task_id": "task-1",
                        "checkpoints": [
                            {
                                "path": str(checkpoint),
                                "expected_step": 3,
                            }
                        ],
                    }
                ],
            }
            with self.assertRaisesRegex(ValueError, "Checkpoint step mismatch"):
                collect_dataset(
                    wrong_step_config,
                    config_base=root,
                    executor=executor,
                )

            limited_calls = 0

            def costly_executor(**kwargs: Any) -> dict[str, Any]:
                nonlocal limited_calls
                limited_calls += 1
                return executor(**kwargs)

            limited_config = {
                **config,
                "output_dir": "limited-output",
                "collection_limits": {"max_observed_model_cost_usd": 0.05},
            }
            with self.assertRaisesRegex(RuntimeError, "observed model cost"):
                collect_dataset(
                    limited_config,
                    config_base=root,
                    executor=costly_executor,
                )
            self.assertEqual(limited_calls, 1)

            reserved_config = {
                **config,
                "output_dir": "reserved-output",
                "budget": {"remaining_cost_usd": 0.1},
                "continuations_per_checkpoint": 2,
                "collection_limits": {
                    "max_total_model_cost_usd": 0.4,
                    "max_continuation_model_cost_usd": 0.1,
                },
            }
            with self.assertRaisesRegex(ValueError, "reservations exceed"):
                validate_dataset_config(reserved_config, config_base=root)

            per_continuation_config = {
                **config,
                "budget": {"remaining_cost_usd": 0.11},
                "collection_limits": {
                    "max_continuation_model_cost_usd": 0.1
                },
            }
            with self.assertRaisesRegex(ValueError, "exceeds the configured cap"):
                validate_dataset_config(per_continuation_config, config_base=root)


if __name__ == "__main__":
    unittest.main()
