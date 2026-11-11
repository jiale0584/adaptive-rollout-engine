from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.comparison_suite import (
    audit_usage,
    initialize_revised_ledger,
    materialize_suite,
    plan_protocol,
    run_suite,
    validate_completion,
    validate_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "algorithm-comparison-suite-trace-v0.5.json"


def write_checkpoint_fixture(
    path: Path,
    *,
    task_id: str,
    run_id: str,
    step: int,
    model: str,
    sampling: dict,
    action_budget: dict,
) -> None:
    path.mkdir(parents=True)
    state = {
        "messages": [{"role": "user", "content": "task"}],
        "info": {
            "config": {
                "model": {"model_name": model, "model_kwargs": sampling},
                "agent": {
                    "step_limit": action_budget["model_calls"],
                    "cost_limit": action_budget["cost_usd"],
                    "wall_time_limit_seconds": action_budget["wall_seconds"],
                },
            }
        },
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
        "task_id": task_id,
        "run_id": run_id,
        "step": step,
        "repo": {"base_commit": "abc", "untracked_files": []},
        "agent": {"api_calls": step, "cost_usd": 0.001 * step},
        "files": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in files.items()
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))


def write_checkpoint_tree(root: Path, protocol_path: Path = PROTOCOL) -> None:
    protocol = json.loads(protocol_path.read_text())
    shared = protocol["shared"]
    for seed in protocol["replicate_seeds"]:
        for task_id in protocol["evaluation_task_ids"]:
            task_root = root / f"seed-{seed}" / "checkpoints" / task_id
            run_id = f"fixture-{seed}-{task_id}"
            checkpoints = []
            for step in shared["checkpoint_steps"]:
                path = task_root / f"step-{step:04d}"
                write_checkpoint_fixture(
                    path,
                    task_id=task_id,
                    run_id=run_id,
                    step=step,
                    model=shared["model"],
                    sampling=shared["sampling"],
                    action_budget=shared["root_action_budget"],
                )
                checkpoints.append({"step": step, "path": str(path.resolve())})
            budget = shared["root_action_budget"]
            preparation = {
                "status": "completed",
                "task_id": task_id,
                "model": shared["model"],
                "sampling_config": shared["sampling"],
                "checkpoint_steps": shared["checkpoint_steps"],
                "sandbox_provider": shared["sandbox_provider"],
                "maximum_prefix_api_calls": budget["model_calls"],
                "maximum_prefix_cost_usd": budget["cost_usd"],
                "maximum_prefix_wall_seconds": budget["wall_seconds"],
                "observed_model_cost_usd": 0.012,
                "end_to_end_wall_seconds": 12.0,
                "checkpoints": checkpoints,
            }
            (task_root / "preparation.json").write_text(json.dumps(preparation))


def completed_result(config: dict) -> dict:
    tasks = [
        row["task_id"]
        for row in config.get("root_tasks", config.get("candidates", []))
    ]
    tasks = list(dict.fromkeys(tasks))
    observations = []
    if config["strategy"] == "root":
        for _ in range(6):
            for candidate in config["root_tasks"]:
                observations.append(
                    {
                        "task_id": candidate["task_id"],
                        "candidate_id": candidate["candidate_id"],
                        "action": "root",
                        "reservation_overrun": {},
                    }
                )
    elif config["strategy"] == "fixed":
        for _ in range(2):
            for candidate in config["candidates"]:
                observations.append(
                    {
                        "task_id": candidate["task_id"],
                        "candidate_id": candidate["candidate_id"],
                        "action": "branch",
                        "reservation_overrun": {},
                    }
                )
    elif config["strategy"] == "adaptive":
        for _ in range(2):
            for candidate in config["candidates"]:
                observations.append(
                    {
                        "task_id": candidate["task_id"],
                        "candidate_id": candidate["candidate_id"],
                        "action": "branch",
                        "reservation_overrun": {},
                    }
                )
    else:
        for index in range(18):
            candidate = config["root_tasks"][index % 3]
            observations.append(
                {
                    "task_id": candidate["task_id"],
                    "candidate_id": candidate["candidate_id"],
                    "action": "root" if index < 6 else "branch",
                    "trace_stage": "root" if index < 6 else "prefix",
                    "reservation_overrun": {},
                }
            )
    total = config["total_budget"]
    action_count = len(observations)
    return {
        "schema_version": (
            "are-controller-run-v0.4"
            if config.get("trace_two_stage")
            else "are-controller-run-v0.3"
        ),
        "suite_unit_id": config["suite_unit_id"],
        "unit_spec_sha256": config["unit_spec_sha256"],
        "suite_sha256": config["suite_sha256"],
        "experiment_id": config["experiment_id"],
        "experiment_seed": config["experiment_seed"],
        "strategy": config["strategy"],
        "model": config["model"],
        "sampling_config": config["sampling"],
        "initial_total_budget": total,
        "remaining_budget": {
            **total,
            "model_calls": total["model_calls"] - action_count,
            "cost_usd": total["cost_usd"] - action_count * 0.01,
            "wall_seconds": total["wall_seconds"] - action_count * 10,
        },
        "completed_actions": action_count,
        "failed_actions": 0,
        "infrastructure_failures": [],
        "observations": observations,
    }


class ComparisonSuiteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoints = self.root / "checkpoints"
        write_checkpoint_tree(self.checkpoints)
        self.swebench_root = self.root / "swebench"
        protocol = json.loads(PROTOCOL.read_text())
        for task_id in protocol["evaluation_task_ids"]:
            (self.swebench_root / "v2" / "tasks" / task_id).mkdir(parents=True)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_subset_protocol(
        self, *, role: str = "formal", parent: Path | None = None
    ) -> Path:
        protocol = json.loads(
            (ROOT / "configs" / "agentic-rl-three-strategy-v1.json").read_text()
        )
        protocol["protocol_role"] = role
        protocol["suite_id"] = f"fixture-{role}"
        protocol["experiment_id_prefix"] = f"fixture-{role}"
        protocol["evaluation_task_ids"] = json.loads(PROTOCOL.read_text())[
            "evaluation_task_ids"
        ]
        protocol["replicate_seeds"] = [20261009, 20261010, 20261011]
        if role == "canary":
            protocol["evaluation_task_ids"] = protocol["evaluation_task_ids"][:1]
            protocol["replicate_seeds"] = protocol["replicate_seeds"][:1]
            protocol["formal_unit_count"] = 3
            protocol["shared"]["max_actions"] = 6
            protocol["shared"]["total_budget"] = {
                "model_calls": 72,
                "cost_usd": 0.18,
                "wall_seconds": 10800,
                "input_tokens": 7000000,
                "output_tokens": 700000,
                "max_output_tokens_per_call": 8192,
            }
            protocol["shared"]["prefix_budget"] = {
                "model_calls": 12,
                "cost_usd": 0.03,
                "wall_seconds": 1800,
                "input_tokens": 1000000,
                "output_tokens": 98304,
            }
            protocol["global_budget"] = {
                "model_calls": 216.0,
                "cost_usd": 0.54,
                "wall_seconds": 32400.0,
                "input_tokens": 21000000.0,
                "output_tokens": 2100000.0,
            }
            protocol["budget_projection"].update(
                {
                    "endpoint_actions": 18,
                    "physical_calls_clean": 204,
                    "physical_calls_hard_limit": 216,
                    "protocol_accounted_calls": 216,
                }
            )
            assert parent is not None
            protocol["parent_protocol"] = {
                "path": str(parent),
                "sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
            }
        tasks = protocol["evaluation_task_ids"]
        protocol["task_selection"]["task_ids"] = tasks
        protocol["task_selection"]["task_ids_sha256"] = hashlib.sha256(
            "".join(f"{task}\n" for task in sorted(tasks)).encode()
        ).hexdigest()
        task_hashes = {}
        for task in tasks:
            task_path = self.swebench_root / "v2" / "tasks" / task / "task.toml"
            task_path.parent.mkdir(parents=True, exist_ok=True)
            task_path.write_bytes(b"fixture")
            task_hashes[task] = hashlib.sha256(task_path.read_bytes()).hexdigest()
        protocol["task_selection"]["task_file_sha256"] = task_hashes
        for source in protocol["adaptive_estimator"]["evidence_sources"]:
            source["path"] = str(
                (ROOT / "configs" / source["path"]).resolve()
            )
        for key in ("logistic_model", "training_data"):
            value = protocol["adaptive_estimator"][key]
            value["path"] = str((ROOT / "configs" / value["path"]).resolve())
        path = self.root / f"{role}-protocol.json"
        path.write_text(json.dumps(protocol))
        return path

    def test_validates_frozen_checkpoint_inventory(self) -> None:
        validated = validate_inputs(PROTOCOL, self.checkpoints)
        inventory = validated["inventory"]
        self.assertEqual(len(inventory["preparations"]), 9)
        self.assertEqual(len(inventory["checkpoints"]), 27)
        for seed in validated["protocol"]["replicate_seeds"]:
            for task in validated["protocol"]["evaluation_task_ids"]:
                rows = [
                    row
                    for row in inventory["checkpoints"]
                    if row["seed"] == seed and row["task_id"] == task
                ]
                self.assertEqual([row["step"] for row in rows], [3, 7, 12])
                self.assertEqual(len({row["run_id"] for row in rows}), 1)

    def test_materializes_fifteen_deterministic_controller_configs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            first_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            first = json.loads(first_path.read_text())
            second_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            second = json.loads(second_path.read_text())
            self.assertEqual(first, second)
            self.assertEqual(first["unit_count"], 15)
            self.assertEqual(len(list((suite / "configs").glob("*.json"))), 15)
            self.assertEqual(first["global_budget"]["model_calls"], 15 * 216)
            self.assertAlmostEqual(first["global_budget"]["cost_usd"], 15 * 0.54)
            self.assertEqual(first["global_budget"]["wall_seconds"], 15 * 32400)

            configs = [
                json.loads(Path(unit["config_path"]).read_text())
                for unit in first["units"]
            ]
            fixed = next(row for row in configs if row["strategy"] == "fixed")
            adaptive = next(row for row in configs if row["strategy"] == "adaptive")
            root = next(row for row in configs if row["strategy"] == "root")
            trace = next(row for row in configs if row["strategy"] == "trace_contrastive")
            self.assertEqual(len(fixed["candidates"]), 9)
            self.assertEqual(len(fixed["fixed_plan"]), 18)
            self.assertFalse(adaptive["strategy_config"]["stop_on_success"])
            self.assertEqual(
                [row["candidate_id"] for row in root["root_plan"][:6]],
                ["task-01", "task-02", "task-03"] * 2,
            )
            self.assertEqual(trace["trace_two_stage"]["root_budget"], 6)
            self.assertEqual(trace["trace_two_stage"]["expansion_factor"], 2)
            self.assertEqual(
                [row["max_root_rollouts"] for row in trace["root_tasks"]],
                [2, 2, 2],
            )
            self.assertIn("continuations_sha256", trace["evidence_sources"][0])
            for config in configs:
                self.assertEqual(config["suite_sha256"], first["suite_sha256"])
                self.assertEqual(
                    config["checkpoint_inventory_sha256"],
                    first["checkpoint_inventory_sha256"],
                )

    def test_materializes_three_strategy_subset_and_canary(self) -> None:
        formal_protocol = self.write_subset_protocol()
        formal_checkpoints = self.root / "formal-checkpoints"
        write_checkpoint_tree(formal_checkpoints, formal_protocol)
        formal_suite = self.root / "formal-suite"
        manifest_path = materialize_suite(
            formal_protocol, formal_checkpoints, formal_suite, self.swebench_root
        )
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["unit_count"], 9)
        self.assertEqual(
            manifest["active_strategies"],
            [
                "root_uniform",
                "fixed_branching",
                "success_oriented_adaptive",
            ],
        )
        self.assertEqual(manifest["global_budget"]["model_calls"], 1944)
        configs = [
            json.loads(Path(unit["config_path"]).read_text())
            for unit in manifest["units"]
        ]
        self.assertEqual(
            {config["strategy"] for config in configs}, {"root", "fixed", "adaptive"}
        )
        adaptive = next(
            config for config in configs if config["strategy"] == "adaptive"
        )
        self.assertFalse(adaptive["strategy_config"]["stop_on_success"])
        self.assertEqual(
            adaptive["logistic_model"]["sha256"],
            "08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375",
        )
        self.assertEqual(plan_protocol(formal_protocol)["endpoint_actions"], 162)
        with self.assertRaisesRegex(ValueError, "paid-execution authorization"):
            run_suite(manifest_path, controller_command="fake-controller")

        def controller(command, check):
            self.assertFalse(check)
            config = json.loads(Path(command[2]).read_text())
            output = Path(config["output_dir"]) / "controller_run.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(completed_result(config)))
            return unittest.mock.Mock(returncode=0)

        with patch(
            "adaptive_rollout.comparison_suite.subprocess.run",
            side_effect=controller,
        ):
            summary_path = run_suite(
                manifest_path,
                controller_command="fake-controller",
                authorize_paid_execution=True,
            )
        self.assertEqual(json.loads(summary_path.read_text())["completed_units"], 9)

        canary_protocol = self.write_subset_protocol(
            role="canary", parent=formal_protocol
        )
        canary_checkpoints = self.root / "canary-checkpoints"
        write_checkpoint_tree(canary_checkpoints, canary_protocol)
        canary_manifest_path = materialize_suite(
            canary_protocol,
            canary_checkpoints,
            self.root / "canary-suite",
            self.swebench_root,
        )
        canary_manifest = json.loads(canary_manifest_path.read_text())
        self.assertEqual(canary_manifest["unit_count"], 3)
        self.assertEqual(plan_protocol(canary_protocol)["endpoint_actions"], 18)
        self.assertEqual(canary_manifest["global_budget"]["model_calls"], 216)
        canary_unit = canary_manifest["units"][0]
        canary_config = json.loads(Path(canary_unit["config_path"]).read_text())
        canary_result_path = self.root / "canary-result.json"
        canary_result_path.write_text(json.dumps(completed_result(canary_config)))
        validate_completion(canary_result_path, canary_config)

    def test_run_uses_atomic_ledger_and_skips_only_valid_finals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            invocations = []

            def controller(command, check):
                self.assertFalse(check)
                config = json.loads(Path(command[2]).read_text())
                output = Path(config["output_dir"]) / "controller_run.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(completed_result(config)))
                invocations.append(config["suite_unit_id"])
                return unittest.mock.Mock(returncode=0)

            with patch(
                "adaptive_rollout.comparison_suite.subprocess.run",
                side_effect=controller,
            ):
                summary_path = run_suite(
                    manifest_path, controller_command="fake-controller"
                )
            summary = json.loads(summary_path.read_text())
            ledger = json.loads((suite / "execution_ledger.json").read_text())
            self.assertEqual(summary["completed_units"], 15)
            self.assertEqual(len(invocations), 15)
            self.assertEqual(
                {row["status"] for row in ledger["units"].values()}, {"completed"}
            )

            with patch("adaptive_rollout.comparison_suite.subprocess.run") as run:
                run_suite(manifest_path, controller_command="fake-controller")
            run.assert_not_called()

            unit = json.loads(manifest_path.read_text())["units"][0]
            config = json.loads(Path(unit["config_path"]).read_text())
            result_path = Path(unit["output_dir"]) / "controller_run.json"
            result = json.loads(result_path.read_text())
            result["suite_sha256"] = "wrong"
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "suite_sha256 mismatch"):
                validate_completion(result_path, config)
            with self.assertRaisesRegex(ValueError, "suite_sha256 mismatch"):
                run_suite(manifest_path, controller_command="fake-controller")
            ledger = json.loads((suite / "execution_ledger.json").read_text())
            self.assertEqual(
                ledger["units"][unit["suite_unit_id"]]["status"],
                "failed_validation",
            )

    def test_cost_tail_is_soft_only_under_revised_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            unit = json.loads(manifest_path.read_text())["units"][0]
            config = json.loads(Path(unit["config_path"]).read_text())
            result = completed_result(config)
            result["observations"][0]["reservation_overrun"] = {"cost_usd": 0.001}
            result_path = self.root / "cost-tail.json"
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "action reservation overrun"):
                validate_completion(result_path, config)
            config["formal_protocol_revision"] = (
                "TRACE-v0.6-post-hoc-budget-clarification"
            )
            validate_completion(result_path, config)

            result["observations"][0]["reservation_overrun"] = {"model_calls": 1}
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "non-cost"):
                validate_completion(result_path, config)

    def test_validates_reduced_two_task_trace_distribution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            units = json.loads(manifest_path.read_text())["units"]
            unit = next(row for row in units if "trace_contrastive" in row["suite_unit_id"])
            config = json.loads(Path(unit["config_path"]).read_text())
            result = completed_result(config)
            config["root_tasks"] = config["root_tasks"][:2]
            config["max_actions"] = 12
            config["trace_two_stage"]["root_budget"] = 4

            result["completed_actions"] = 12
            result["observations"] = []
            for trace_stage, repeats in (("root", 2), ("prefix", 4)):
                for task in config["root_tasks"]:
                    result["observations"].extend(
                        {
                            "task_id": task["task_id"],
                            "candidate_id": task["candidate_id"],
                            "action": "root" if trace_stage == "root" else "branch",
                            "trace_stage": trace_stage,
                            "reservation_overrun": {},
                        }
                        for _ in range(repeats)
                    )
            result_path = self.root / "reduced-trace.json"
            result_path.write_text(json.dumps(result))

            validate_completion(result_path, config)

    def test_actual_usage_cannot_be_hidden_by_clamped_remaining_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            unit = json.loads(manifest_path.read_text())["units"][0]
            config = json.loads(Path(unit["config_path"]).read_text())
            result = completed_result(config)
            for row in result["observations"]:
                row["incremental_cost_usd"] = 0.04
            result["remaining_budget"]["cost_usd"] = 0.0
            result["cost_accounting"] = {"model_api_actual_usd": 0.72}
            result_path = self.root / "hidden-overrun.json"
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "hard unit cost_usd"):
                validate_completion(result_path, config)

    def test_recovered_infrastructure_failure_remains_auditable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            unit = json.loads(manifest_path.read_text())["units"][0]
            config = json.loads(Path(unit["config_path"]).read_text())
            result = completed_result(config)
            failure = {
                "attempt": 1,
                "decision_index": 0,
                "recoverable": True,
                "stage": "regrade_failure",
            }
            result["infrastructure_failures"] = [failure]
            result["decisions"] = [
                {
                    "attempt": 2,
                    "decision_index": 0,
                    "status": "completed",
                    "failures": [failure],
                    "observation": {"decision_index": 0},
                }
            ]
            result_path = self.root / "recovered-infrastructure.json"
            result_path.write_text(json.dumps(result))

            validated = validate_completion(result_path, config)
            self.assertEqual(validated["infrastructure_failures"], [failure])

            result["decisions"][0]["status"] = "failed"
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "unresolved infrastructure"):
                validate_completion(result_path, config)

    def test_reaudits_five_historical_results_from_raw_usage(self) -> None:
        historical = ROOT / "runs" / "formal-comparison-trace-v0.5"
        if not historical.exists():
            self.skipTest("Local formal artifacts are not present")
        manifest = json.loads((historical / "materialization_manifest.json").read_text())
        units = {row["suite_unit_id"]: row for row in manifest["units"]}
        expected_hashes = {
            "root_uniform-seed-20261009": "8322e5b2ca4d3994ce62fc24b60c61093f27801e09ff4aaad7a8d6b3aed68284",
            "root_uniform-seed-20261010": "9a2509fe3c638ad1c7032376135282363d5dcef2a8eba2caeef4b9ca08bab1f9",
            "root_uniform-seed-20261011": "825eac344b544003f3446d307f73bd200d6ab225af28844c8f41251ba6a36e75",
            "fixed_branching-seed-20261009": "55727b8ee0014cbce223a95c50f97bd3a791159fe14f8aa95dc84827ace673fb",
            "fixed_branching-seed-20261010": "59bfe19a4029f6cbe6c6bbe65ca27f7dfc7493ef9bc5a9561810b71272668cb1",
        }

        def local_artifact(recorded_path: str) -> Path:
            # Historical manifests retain the original machine's absolute paths.
            parts = Path(recorded_path).parts
            return historical.joinpath(*parts[parts.index(historical.name) + 1:])

        artifacts = {
            unit_id: (
                local_artifact(units[unit_id]["output_dir"]) / "controller_run.json",
                local_artifact(units[unit_id]["config_path"]),
            )
            for unit_id in expected_hashes
        }
        if any(not path.is_file() for paths in artifacts.values() for path in paths):
            self.skipTest("Original controller results/configs are not included in the public evidence")
        totals = {key: 0.0 for key in ("model_calls", "cost_usd", "wall_seconds", "input_tokens", "output_tokens")}
        for unit_id, expected_hash in expected_hashes.items():
            result_path, config_path = artifacts[unit_id]
            self.assertEqual(hashlib.sha256(result_path.read_bytes()).hexdigest(), expected_hash)
            config = json.loads(config_path.read_text())
            result = validate_completion(
                result_path, config, allow_soft_cost_overrun=True
            )
            usage = audit_usage(result)
            for key in totals:
                self.assertLessEqual(usage[key], config["total_budget"][key])
                totals[key] += usage[key]
        self.assertEqual(totals["model_calls"], 1078)
        self.assertAlmostEqual(totals["cost_usd"], 0.80765367)
        self.assertEqual(totals["input_tokens"], 18313360)
        self.assertEqual(totals["output_tokens"], 709182)
        self.assertAlmostEqual(totals["wall_seconds"], 19865.993225997896)

    def test_recovery_rejects_non_revised_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            with self.assertRaisesRegex(ValueError, "revised materialization"):
                initialize_revised_ledger(manifest_path)

    def test_parallel_runner_keeps_atomic_ledger_and_resumes_units(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite"
            manifest_path = materialize_suite(
                PROTOCOL, self.checkpoints, suite, self.swebench_root
            )
            invocations: list[str] = []
            active = 0
            peak = 0
            lock = threading.Lock()

            def controller(command, check):
                nonlocal active, peak
                self.assertFalse(check)
                config = json.loads(Path(command[2]).read_text())
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.01)
                output = Path(config["output_dir"]) / "controller_run.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(completed_result(config)))
                with lock:
                    invocations.append(config["suite_unit_id"])
                    active -= 1
                return unittest.mock.Mock(returncode=0)

            with patch(
                "adaptive_rollout.comparison_suite.subprocess.run",
                side_effect=controller,
            ):
                first = run_suite(
                    manifest_path,
                    controller_command="fake-controller",
                    max_parallel_units=2,
                    max_units=2,
                )
                self.assertEqual(first, (suite / "execution_ledger.json").resolve())
                self.assertEqual(len(invocations), 2)
                run_suite(
                    manifest_path,
                    controller_command="fake-controller",
                    max_parallel_units=3,
                )
            self.assertEqual(len(invocations), 15)
            self.assertEqual(len(set(invocations)), 15)
            self.assertEqual(peak, 3)


if __name__ == "__main__":
    unittest.main()
