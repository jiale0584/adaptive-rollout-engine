from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from adaptive_rollout.multisuite import load_coordinator, run_multisuite


BUDGET = {
    "model_calls": 100,
    "cost_usd": 10.0,
    "wall_seconds": 1000.0,
    "input_tokens": 10000,
    "output_tokens": 10000,
}


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def result() -> dict:
    return {"observations": [], "decisions": []}


class MultisuiteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def coordinator(self, units_per_suite: int = 1) -> Path:
        suites = []
        for suite_index in range(9):
            suite_id = f"suite-{suite_index}"
            suite_root = self.root / suite_id
            inventory = f"inventory-{suite_index}"
            suite_sha = f"suite-sha-{suite_index}"
            units = []
            for unit_index in range(units_per_suite):
                local_id = f"shared-unit-{unit_index}"
                config = {
                    "suite_sha256": suite_sha,
                    "suite_unit_id": local_id,
                    "unit_spec_sha256": f"spec-{suite_index}-{unit_index}",
                    "max_concurrent_rollouts": 2,
                    "checkpoint_inventory_sha256": inventory,
                    "root_tasks": [
                        {"task_id": f"task-{suite_index}-{task}"}
                        for task in range(3)
                    ],
                    "output_dir": str(suite_root / "results" / local_id),
                    "total_budget": {
                        **BUDGET,
                        "max_output_tokens_per_call": 8192,
                    },
                }
                config_path = suite_root / "configs" / f"{local_id}.json"
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_text(json.dumps(config))
                units.append(
                    {
                        "suite_unit_id": local_id,
                        "config_path": str(config_path),
                        "config_sha256": canonical_hash(config),
                        "unit_spec_sha256": config["unit_spec_sha256"],
                        "output_dir": config["output_dir"],
                        "unit_budget": BUDGET,
                    }
                )
            manifest = {
                "schema_version": "are-comparison-suite-materialization-v0.2",
                "suite_sha256": suite_sha,
                "checkpoint_inventory_sha256": inventory,
                "global_budget": BUDGET,
                "unit_count": len(units),
                "units": units,
            }
            manifest_path = suite_root / "materialization_manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            suites.append({"suite_id": suite_id, "manifest": str(manifest_path)})
        path = self.root / "coordinator.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": "are-multisuite-coordinator-v0.7",
                    "suites": suites,
                }
            )
        )
        return path

    def test_requires_nine_three_task_suites_and_rollout_limit_two(self) -> None:
        path = self.coordinator()
        loaded = load_coordinator(path)
        self.assertEqual(len(loaded["suites"]), 9)
        self.assertEqual(len({row["global_unit_id"] for suite in loaded["suites"] for row in suite["units"]}), 9)

        manifest_path = Path(loaded["suites"][0]["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        config_path = Path(manifest["units"][0]["config_path"])
        config = json.loads(config_path.read_text())
        config["max_concurrent_rollouts"] = 3
        config_path.write_text(json.dumps(config))
        manifest["units"][0]["config_sha256"] = canonical_hash(config)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "max_concurrent_rollouts=2"):
            load_coordinator(path)

    def test_global_schedule_is_bounded_namespaced_atomic_and_resumable(self) -> None:
        path = self.coordinator(units_per_suite=2)
        state = self.root / "state"
        active = 0
        peak = 0
        invocations: list[str] = []
        lock = threading.Lock()

        def controller(command, **kwargs):
            nonlocal active, peak
            config = json.loads(Path(command[2]).read_text())
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.005)
            output = Path(config["output_dir"]) / "controller_run.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"valid": True}))
            with lock:
                invocations.append(f"{config['suite_sha256']}:{config['suite_unit_id']}")
                active -= 1
            return Mock(returncode=0, stderr="")

        with (
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
            patch("adaptive_rollout.multisuite.validate_completion", return_value=result()) as validate,
        ):
            summary_path = run_multisuite(path, state_dir=state, max_active_configs=4)
            run_multisuite(path, state_dir=state, max_active_configs=4)

        summary = json.loads(summary_path.read_text())
        central = json.loads((state / "execution_ledger.json").read_text())
        self.assertEqual(peak, 4)
        self.assertEqual(len(invocations), 18)
        self.assertEqual(len(set(invocations)), 18)
        self.assertEqual(len(central["units"]), 18)
        self.assertTrue(all(":" in key for key in central["units"]))
        self.assertEqual(summary["suite_count"], 9)
        self.assertNotIn("global_budget", summary)
        self.assertEqual(validate.call_count, 36)
        self.assertEqual(len(list((state / "suites").glob("*/execution_ledger.json"))), 9)
        self.assertFalse(list(state.rglob("*.tmp")))

    def test_rejects_hard_budget_mismatch(self) -> None:
        path = self.coordinator()
        loaded = load_coordinator(path)
        manifest_path = Path(loaded["suites"][0]["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        config_path = Path(manifest["units"][0]["config_path"])
        config = json.loads(config_path.read_text())
        config["total_budget"]["model_calls"] += 1
        config_path.write_text(json.dumps(config))
        manifest["units"][0]["config_sha256"] = canonical_hash(config)
        manifest_path.write_text(json.dumps(manifest))

        with self.assertRaisesRegex(ValueError, "Unit budget does not match"):
            load_coordinator(path)

    def test_invalid_existing_output_is_retained_while_pending_units_execute(self) -> None:
        path = self.coordinator()
        loaded = load_coordinator(path)
        output = loaded["suites"][0]["units"][0]["result_path"]
        output.parent.mkdir(parents=True)
        output.write_text("{}")
        calls = 0

        def controller(command, **kwargs):
            nonlocal calls
            calls += 1
            return Mock(returncode=1, stderr="independent failure")

        with (
            patch("adaptive_rollout.multisuite.validate_completion", side_effect=ValueError("bad final")),
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
        ):
            with self.assertRaisesRegex(ValueError, "bad final"):
                run_multisuite(path, state_dir=self.root / "state")
        self.assertEqual(calls, 8)
        central = json.loads((self.root / "state" / "execution_ledger.json").read_text())
        retained = central["units"][loaded["suites"][0]["units"][0]["global_unit_id"]]
        self.assertEqual(retained["status"], "failed_validation")
        self.assertEqual(retained["result_path"], str(output))

    def test_controller_failure_does_not_block_remaining_units(self) -> None:
        path = self.coordinator()
        state = self.root / "state"
        calls = 0

        def controller(command, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return Mock(returncode=1, stderr="failed")
            config = json.loads(Path(command[2]).read_text())
            output = Path(config["output_dir"]) / "controller_run.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")
            return Mock(returncode=0, stderr="")

        with (
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
            patch("adaptive_rollout.multisuite.validate_completion", return_value=result()),
        ):
            with self.assertRaisesRegex(RuntimeError, "Controller failed"):
                run_multisuite(path, state_dir=state, max_active_configs=1)

        self.assertEqual(calls, 9)
        statuses = [
            entry["status"]
            for entry in json.loads((state / "execution_ledger.json").read_text())["units"].values()
        ]
        self.assertEqual(statuses.count("failed"), 1)
        self.assertEqual(statuses.count("completed"), 8)

    def test_execution_exception_does_not_block_remaining_units(self) -> None:
        path = self.coordinator()
        state = self.root / "state"
        calls = 0

        def controller(command, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("cannot spawn")
            config = json.loads(Path(command[2]).read_text())
            output = Path(config["output_dir"]) / "controller_run.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")
            return Mock(returncode=0, stderr="")

        with (
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
            patch("adaptive_rollout.multisuite.validate_completion", return_value=result()),
        ):
            with self.assertRaisesRegex(OSError, "cannot spawn"):
                run_multisuite(path, state_dir=state, max_active_configs=1)

        self.assertEqual(calls, 9)
        central = json.loads((state / "execution_ledger.json").read_text())
        failed = next(
            entry
            for entry in central["units"].values()
            if entry["status"] == "launch_failure"
        )
        self.assertEqual(failed["launch_failures"][0]["attempt"], 1)

        with (
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
            patch("adaptive_rollout.multisuite.validate_completion", return_value=result()),
        ):
            run_multisuite(path, state_dir=state, max_active_configs=1)
        self.assertEqual(calls, 10)

    def test_resource_pressure_reduces_limit_records_event_and_resumes(self) -> None:
        path = self.coordinator()
        state = self.root / "state"
        failed_once = False

        def controller(command, **kwargs):
            nonlocal failed_once
            config = json.loads(Path(command[2]).read_text())
            if not failed_once:
                failed_once = True
                return Mock(returncode=137, stderr="out of memory")
            output = Path(config["output_dir"]) / "controller_run.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")
            return Mock(returncode=0, stderr="")

        with (
            patch("adaptive_rollout.multisuite.subprocess.run", side_effect=controller),
            patch("adaptive_rollout.multisuite.validate_completion", return_value=result()),
        ):
            summary_path = run_multisuite(path, state_dir=state, max_active_configs=3)
            central = json.loads((state / "execution_ledger.json").read_text())
            self.assertEqual(central["events"][0]["active_config_limit"], 2)
            run_multisuite(path, state_dir=state, max_active_configs=3)

        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["completed_units"], 9)
        self.assertEqual(summary["events"][0]["kind"], "resource_pressure_backoff")
        self.assertEqual(summary["final_active_config_limit"], 2)
        self.assertEqual(sum(row.get("attempts", 0) for row in central["units"].values()), 10)


if __name__ == "__main__":
    unittest.main()
