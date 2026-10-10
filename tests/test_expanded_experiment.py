from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.expanded_experiment import (
    create_environment_config,
    load_master,
    materialize_expanded_experiment,
    prepare_all_checkpoints,
    write_suite_protocols,
)


SHARED = {
    "model": "fixture-model",
    "sampling": {"temperature": 0.7, "max_tokens": 8192},
    "sandbox_provider": "fixture-provider",
    "checkpoint_steps": [3, 7, 12],
    "max_actions": 18,
    "max_concurrent_rollouts": 2,
    "total_budget": {
        "model_calls": 216,
        "cost_usd": 0.54,
        "wall_seconds": 32400,
        "input_tokens": 21000000,
        "output_tokens": 2100000,
        "max_output_tokens_per_call": 8192,
    },
    "root_action_budget": {"model_calls": 12, "cost_usd": 0.03, "wall_seconds": 1800},
}
STRATEGIES = {
    "root_uniform": {"runtime_strategy": "root"},
    "fixed_branching": {"runtime_strategy": "fixed"},
    "success_oriented_adaptive": {"runtime_strategy": "adaptive"},
    "trace_contrastive": {"runtime_strategy": "trace_contrastive"},
    "cost_aware_contrastive": {"runtime_strategy": "cost_aware_contrastive"},
}


class ExpandedExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.swebench = self.root / "swebench"
        suites = []
        for suite_index in range(9):
            tasks = [f"task-{suite_index}-{task_index}" for task_index in range(3)]
            suites.append({"suite_id": f"suite-{suite_index}", "evaluation_task_ids": tasks})
            for task in tasks:
                task_dir = self.swebench / "v2" / "tasks" / task
                task_dir.mkdir(parents=True)
                (task_dir / "task.toml").write_text(
                    f'[environment]\ndocker_image = "registry/{task}:latest"\n'
                )
        self.master_value = {
            "schema_version": "are-expanded-comparison-v0.7",
            "historical_task_ids": ["old-task"],
            "development_task_ids": ["development-task"],
            "replicate_seeds": [101, 102, 103],
            "suites": suites,
            "shared": SHARED,
            "two_stage": {"root_budget": 6, "expansion_factor": 2},
            "strategies": STRATEGIES,
            "adaptive_estimator": {"prior_strength": 2.0, "evidence_sources": []},
        }
        self.master = self.root / "master.json"
        self.master.write_text(json.dumps(self.master_value))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_validates_exactly_twenty_seven_new_tasks_and_frozen_fields(self) -> None:
        loaded = load_master(self.master)
        self.assertEqual(len(loaded["task_ids"]), 27)
        duplicate = dict(self.master_value)
        duplicate["suites"] = [dict(row) for row in self.master_value["suites"]]
        duplicate["suites"][1]["evaluation_task_ids"] = list(
            duplicate["suites"][0]["evaluation_task_ids"]
        )
        self.master.write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(ValueError, "27 globally unique"):
            load_master(self.master)

        duplicate["suites"][1]["evaluation_task_ids"] = [
            "development-task",
            "replacement-1",
            "replacement-2",
        ]
        self.master.write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(ValueError, "exclude historical and development"):
            load_master(self.master)

    def test_writes_task_images_and_independent_v07_protocols(self) -> None:
        environment_path = create_environment_config(
            self.master, self.swebench, self.root / "environment.json"
        )
        environment = json.loads(environment_path.read_text())
        self.assertEqual(len(environment["tasks"]), 27)
        self.assertEqual(environment["tasks"][0]["source_image"], "registry/task-0-0:latest")

        protocols = write_suite_protocols(self.master, self.root / "protocols")
        self.assertEqual(len(protocols), 9)
        first = json.loads(protocols["suite-0"].read_text())
        second = json.loads(protocols["suite-1"].read_text())
        self.assertEqual(first["schema_version"], "are-algorithm-comparison-suite-v0.7")
        self.assertEqual(first["formal_unit_count"], 15)
        self.assertEqual(first["shared"], second["shared"])
        self.assertEqual(first["strategies"], self.master_value["strategies"])
        self.assertNotEqual(first["evaluation_task_ids"], second["evaluation_task_ids"])

    def test_amendment_excludes_two_tasks_and_scales_only_suite_totals(self) -> None:
        parent_sha = __import__("hashlib").sha256(self.master.read_bytes()).hexdigest()
        amendment = self.root / "amendment.json"
        amendment.write_text(
            json.dumps(
                {
                    "schema_version": "are-expanded-comparison-v0.7.1",
                    "parent_protocol": self.master.name,
                    "parent_protocol_sha256": parent_sha,
                    "infrastructure_exclusion": {
                        "task_ids": ["task-0-2", "task-4-2"],
                        "replacement_tasks": [],
                    },
                }
            )
        )
        loaded = load_master(amendment)
        self.assertEqual(len(loaded["task_ids"]), 25)
        protocols = write_suite_protocols(amendment, self.root / "amended-protocols")
        reduced = json.loads(protocols["suite-0"].read_text())
        unchanged = json.loads(protocols["suite-1"].read_text())
        self.assertEqual(reduced["schema_version"], "are-algorithm-comparison-suite-v0.7.1")
        self.assertEqual(reduced["experiment_id_prefix"], "suite-0-v0.7.1")
        self.assertEqual(len(reduced["evaluation_task_ids"]), 2)
        self.assertEqual(reduced["shared"]["max_actions"], 12)
        self.assertEqual(reduced["two_stage"]["root_budget"], 4)
        self.assertEqual(reduced["shared"]["total_budget"]["model_calls"], 144)
        self.assertEqual(reduced["shared"]["total_budget"]["cost_usd"], 0.36)
        self.assertEqual(
            reduced["shared"]["total_budget"]["max_output_tokens_per_call"],
            8192,
        )
        self.assertEqual(unchanged["shared"], SHARED)
        self.assertEqual(unchanged["two_stage"]["root_budget"], 6)

    def test_amendment_migrates_ledger_without_rerunning_completed_jobs(self) -> None:
        checkpoint_root = self.root / "migration-checkpoints"

        def prepare(**kwargs):
            task_root = kwargs["out_root"] / kwargs["task_id"]
            rows = []
            for step in kwargs["checkpoint_steps"]:
                path = task_root / f"step-{step:04d}"
                path.mkdir(parents=True)
                rows.append({"step": step, "path": str(path)})
            path = task_root / "preparation.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "task_id": kwargs["task_id"],
                        "model": kwargs["model"],
                        "sampling_config": kwargs["sampling_config"],
                        "checkpoint_steps": kwargs["checkpoint_steps"],
                        "sandbox_provider": kwargs["sandbox_provider"],
                        "checkpoints": rows,
                    }
                )
            )
            return path

        with patch(
            "adaptive_rollout.expanded_experiment.prepare_checkpoints",
            side_effect=prepare,
        ) as mocked:
            prepare_all_checkpoints(self.master, self.swebench, checkpoint_root)
            initial_calls = mocked.call_count
            parent_sha = __import__("hashlib").sha256(self.master.read_bytes()).hexdigest()
            amendment = self.root / "migration-amendment.json"
            amendment.write_text(
                json.dumps(
                    {
                        "schema_version": "are-expanded-comparison-v0.7.1",
                        "parent_protocol": self.master.name,
                        "parent_protocol_sha256": parent_sha,
                        "infrastructure_exclusion": {
                            "task_ids": ["task-0-2", "task-4-2"]
                        },
                    }
                )
            )
            ledger_path = prepare_all_checkpoints(
                amendment,
                self.swebench,
                checkpoint_root,
                max_attempts=3,
            )
        ledger = json.loads(ledger_path.read_text())
        self.assertEqual(mocked.call_count, initial_calls)
        self.assertEqual(len(ledger["jobs"]), 75)
        self.assertEqual(len(ledger["excluded_jobs"]), 6)
        self.assertEqual(ledger["max_attempts"], 3)
        self.assertEqual(
            ledger["events"][-1]["kind"], "versioned_infrastructure_exclusion"
        )

    def test_checkpoint_preparation_is_bounded_retried_atomic_and_resumable(self) -> None:
        checkpoint_root = self.root / "checkpoints"
        active = 0
        peak = 0
        lock = threading.Lock()
        calls: dict[str, int] = {}

        def prepare(**kwargs):
            nonlocal active, peak
            key = kwargs["job_name"].rsplit("-attempt-", 1)[0]
            calls[key] = calls.get(key, 0) + 1
            if len(calls) == 1 and calls[key] == 1:
                raise RuntimeError("transient")
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.001)
            task_root = kwargs["out_root"] / kwargs["task_id"]
            rows = []
            for step in kwargs["checkpoint_steps"]:
                path = task_root / f"step-{step:04d}"
                path.mkdir(parents=True)
                rows.append({"step": step, "path": str(path)})
            preparation = {
                "status": "completed",
                "task_id": kwargs["task_id"],
                "model": kwargs["model"],
                "sampling_config": kwargs["sampling_config"],
                "checkpoint_steps": kwargs["checkpoint_steps"],
                "sandbox_provider": kwargs["sandbox_provider"],
                "checkpoints": rows,
            }
            path = task_root / "preparation.json"
            path.write_text(json.dumps(preparation))
            with lock:
                active -= 1
            return path

        with patch(
            "adaptive_rollout.expanded_experiment.prepare_checkpoints",
            side_effect=prepare,
        ) as mocked:
            ledger_path = prepare_all_checkpoints(
                self.master,
                self.swebench,
                checkpoint_root,
                max_concurrent=4,
                max_attempts=2,
            )
            first_count = mocked.call_count
            prepare_all_checkpoints(
                self.master,
                self.swebench,
                checkpoint_root,
                max_concurrent=4,
                max_attempts=2,
            )
        ledger = json.loads(ledger_path.read_text())
        self.assertEqual(len(ledger["jobs"]), 81)
        self.assertEqual({row["status"] for row in ledger["jobs"].values()}, {"completed"})
        self.assertEqual(first_count, 82)
        self.assertEqual(mocked.call_count, first_count)
        self.assertLessEqual(peak, 4)
        self.assertFalse(list(checkpoint_root.rglob("*.tmp")))
        names = [row["job_name"] for row in ledger["jobs"].values()]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all("suite-" in name and "seed-" in name for name in names))

    def test_checkpoint_preparation_backs_off_only_on_resource_pressure(self) -> None:
        checkpoint_root = self.root / "pressure-checkpoints"
        failed = False
        failure_lock = threading.Lock()

        def prepare(**kwargs):
            nonlocal failed
            with failure_lock:
                if not failed:
                    failed = True
                    raise RuntimeError("status code 429: rate limit")
            task_root = kwargs["out_root"] / kwargs["task_id"]
            rows = []
            for step in kwargs["checkpoint_steps"]:
                path = task_root / f"step-{step:04d}"
                path.mkdir(parents=True, exist_ok=True)
                rows.append({"step": step, "path": str(path)})
            path = task_root / "preparation.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "task_id": kwargs["task_id"],
                        "model": kwargs["model"],
                        "sampling_config": kwargs["sampling_config"],
                        "checkpoint_steps": kwargs["checkpoint_steps"],
                        "sandbox_provider": kwargs["sandbox_provider"],
                        "checkpoints": rows,
                    }
                )
            )
            return path

        with patch(
            "adaptive_rollout.expanded_experiment.prepare_checkpoints",
            side_effect=prepare,
        ):
            ledger_path = prepare_all_checkpoints(
                self.master,
                self.swebench,
                checkpoint_root,
                max_concurrent=4,
                max_attempts=2,
            )
        ledger = json.loads(ledger_path.read_text())
        self.assertEqual(ledger["max_concurrent_requested"], 4)
        self.assertEqual(ledger["active_concurrent_limit"], 3)
        self.assertEqual(len(ledger["events"]), 1)
        self.assertEqual(ledger["events"][0]["kind"], "resource_pressure_backoff")
        self.assertEqual({row["status"] for row in ledger["jobs"].values()}, {"completed"})

    def test_materializes_nine_suites_and_coordinator_after_complete_ledger(self) -> None:
        checkpoint_root = self.root / "checkpoints"

        def prepare(**kwargs):
            task_root = kwargs["out_root"] / kwargs["task_id"]
            rows = []
            for step in kwargs["checkpoint_steps"]:
                path = task_root / f"step-{step:04d}"
                path.mkdir(parents=True)
                rows.append({"step": step, "path": str(path)})
            path = task_root / "preparation.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "task_id": kwargs["task_id"],
                        "model": kwargs["model"],
                        "sampling_config": kwargs["sampling_config"],
                        "checkpoint_steps": kwargs["checkpoint_steps"],
                        "sandbox_provider": kwargs["sandbox_provider"],
                        "checkpoints": rows,
                    }
                )
            )
            return path

        with patch(
            "adaptive_rollout.expanded_experiment.prepare_checkpoints",
            side_effect=prepare,
        ):
            prepare_all_checkpoints(self.master, self.swebench, checkpoint_root)

        def materialize(protocol, checkpoints, output, swebench):
            self.assertEqual(swebench, self.swebench)
            self.assertTrue(str(checkpoints).endswith(json.loads(protocol.read_text())["suite_id"]))
            output.mkdir(parents=True)
            manifest = output / "materialization_manifest.json"
            manifest.write_text("{}")
            return manifest

        with patch(
            "adaptive_rollout.expanded_experiment.comparison_suite.materialize_suite",
            side_effect=materialize,
        ) as mocked:
            coordinator_path = materialize_expanded_experiment(
                self.master, checkpoint_root, self.root / "expanded", self.swebench
            )
        coordinator = json.loads(coordinator_path.read_text())
        self.assertEqual(coordinator["schema_version"], "are-multisuite-coordinator-v0.7")
        self.assertEqual(len(coordinator["suites"]), 9)
        self.assertEqual(mocked.call_count, 9)


if __name__ == "__main__":
    unittest.main()
