from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from adaptive_rollout.comparison_suite import (
    GLOBAL_BUDGET,
    HARD_BUDGET_KEYS,
    REVISED_SUITE_SCHEMA_VERSION,
    SUITE_SCHEMA_VERSION,
    _load_config,
    _usage,
    validate_completion,
)


COORDINATOR_SCHEMA_VERSION = "are-multisuite-coordinator-v0.7"
CENTRAL_LEDGER_SCHEMA_VERSION = "are-multisuite-ledger-v0.7"
SUITE_LEDGER_SCHEMA_VERSION = "are-multisuite-suite-ledger-v0.7"
SUMMARY_SCHEMA_VERSION = "are-multisuite-summary-v0.7"
DEFAULT_PRESSURE_PATTERNS = (
    "out of memory",
    "resource temporarily unavailable",
    "too many open files",
    "cannot allocate memory",
    "no space left on device",
    "too many sandboxes",
    "capacity exceeded",
    "quota exceeded",
    "rate limit",
    "status code 429",
)
DEFAULT_PRESSURE_EXIT_CODES = (137,)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _task_ids(config: dict[str, Any]) -> set[str]:
    candidates = config.get("root_tasks") or config.get("candidates") or []
    return {str(row["task_id"]) for row in candidates}


def _resolved_path(path: str | Path, relative_to: Path) -> Path:
    value = Path(path).expanduser()
    return (relative_to / value).resolve() if not value.is_absolute() else value.resolve()


def load_coordinator(coordinator_path: Path) -> dict[str, Any]:
    """Validate and expand a nine-suite v0.7 coordinator manifest."""
    coordinator_path = coordinator_path.expanduser().resolve()
    raw = json.loads(coordinator_path.read_text(encoding="utf-8"))
    _require(
        raw.get("schema_version") == COORDINATOR_SCHEMA_VERSION,
        "Unsupported multisuite coordinator schema",
    )
    suite_specs = raw.get("suites") or []
    _require(len(suite_specs) == 9, "Coordinator must contain exactly nine suites")
    suite_ids = [str(row.get("suite_id") or "") for row in suite_specs]
    _require(all(suite_ids), "Every suite must have a non-empty suite_id")
    _require(len(set(suite_ids)) == 9, "Coordinator suite IDs must be unique")

    suites: list[dict[str, Any]] = []
    manifest_paths: set[Path] = set()
    output_paths: set[Path] = set()
    global_ids: set[str] = set()
    for spec, suite_id in zip(suite_specs, suite_ids):
        manifest_path = _resolved_path(spec["manifest"], coordinator_path.parent)
        _require(manifest_path not in manifest_paths, "Suite manifest paths must be independent")
        manifest_paths.add(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _require(
            manifest.get("schema_version")
            in {SUITE_SCHEMA_VERSION, REVISED_SUITE_SCHEMA_VERSION},
            f"Unsupported suite manifest: {manifest_path}",
        )
        units = manifest.get("units") or []
        _require(
            manifest.get("unit_count") == len(units) and units,
            f"Suite unit count mismatch: {suite_id}",
        )
        _require(manifest.get("global_budget"), f"Suite budget is missing: {suite_id}")
        suite_tasks: set[str] | None = None
        prepared = []
        local_ids: set[str] = set()
        for unit in units:
            local_id = str(unit.get("suite_unit_id") or "")
            _require(local_id and local_id not in local_ids, f"Duplicate unit in suite: {suite_id}")
            local_ids.add(local_id)
            global_id = f"{suite_id}:{local_id}"
            _require(global_id not in global_ids, f"Duplicate global unit identity: {global_id}")
            global_ids.add(global_id)
            config = _load_config(unit, manifest["suite_sha256"])
            _require(
                config.get("max_concurrent_rollouts") == 2,
                f"Controller config must retain max_concurrent_rollouts=2: {global_id}",
            )
            tasks = _task_ids(config)
            _require(
                len(tasks) in {2, 3},
                f"Controller config must contain two or three tasks: {global_id}",
            )
            if suite_tasks is None:
                suite_tasks = tasks
            _require(tasks == suite_tasks, f"Controller task set differs within suite: {global_id}")
            _require(
                config.get("checkpoint_inventory_sha256")
                == manifest.get("checkpoint_inventory_sha256"),
                f"Checkpoint identity mismatch: {global_id}",
            )
            budget_keys = (
                HARD_BUDGET_KEYS
                if manifest["schema_version"] == REVISED_SUITE_SCHEMA_VERSION
                else GLOBAL_BUDGET
            )
            _require(
                unit.get("unit_budget")
                == {key: config["total_budget"][key] for key in budget_keys},
                f"Unit budget does not match its controller config: {global_id}",
            )
            output_path = Path(unit["output_dir"]).expanduser().resolve()
            _require(
                output_path not in output_paths,
                f"Controller result directories must be globally independent: {output_path}",
            )
            output_paths.add(output_path)
            prepared.append(
                {
                    "global_unit_id": global_id,
                    "local_unit_id": local_id,
                    "unit": unit,
                    "config": config,
                    "result_path": output_path / "controller_run.json",
                }
            )
        suites.append(
            {
                "suite_id": suite_id,
                "manifest_path": manifest_path,
                "manifest": manifest,
                "units": prepared,
            }
        )
    return {
        "path": coordinator_path,
        "sha256": hashlib.sha256(coordinator_path.read_bytes()).hexdigest(),
        "raw": raw,
        "suites": suites,
    }


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def _coordinator_lock(state_dir: Path) -> Iterator[None]:
    lock_path = state_dir / "coordinator.lock"
    state_dir.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid()}, stream)
            break
        except FileExistsError:
            try:
                owner = json.loads(lock_path.read_text(encoding="utf-8"))
                pid = int(owner["pid"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                raise RuntimeError(f"Invalid multisuite coordinator lock: {lock_path}") from None
            if _pid_is_running(pid):
                raise RuntimeError(f"Multisuite coordinator is already running with pid {pid}")
            lock_path.unlink()
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _initial_ledgers(
    loaded: dict[str, Any], state_dir: Path
) -> tuple[Path, dict[str, Any], dict[str, tuple[Path, dict[str, Any]]]]:
    central_path = state_dir / "execution_ledger.json"
    if central_path.exists():
        central = json.loads(central_path.read_text(encoding="utf-8"))
        _require(
            central.get("schema_version") == CENTRAL_LEDGER_SCHEMA_VERSION,
            "Unsupported central execution ledger",
        )
        _require(
            central.get("coordinator_path") == str(loaded["path"]),
            "Central ledger belongs to another coordinator",
        )
    else:
        central = {
            "schema_version": CENTRAL_LEDGER_SCHEMA_VERSION,
            "coordinator_path": str(loaded["path"]),
            "coordinator_sha256": loaded["sha256"],
            "active_config_limit": None,
            "events": [],
            "units": {
                row["global_unit_id"]: {
                    "suite_id": suite["suite_id"],
                    "local_unit_id": row["local_unit_id"],
                    "status": "pending",
                }
                for suite in loaded["suites"]
                for row in suite["units"]
            },
        }
        _write_json(central_path, central)

    _require(
        central.get("coordinator_sha256") == loaded["sha256"],
        "Central ledger coordinator hash mismatch",
    )

    expected_ids = {
        row["global_unit_id"]
        for suite in loaded["suites"]
        for row in suite["units"]
    }
    _require(set(central.get("units") or {}) == expected_ids, "Central ledger unit set mismatch")
    suite_ledgers: dict[str, tuple[Path, dict[str, Any]]] = {}
    for suite in loaded["suites"]:
        path = state_dir / "suites" / suite["suite_id"] / "execution_ledger.json"
        if path.exists():
            ledger = json.loads(path.read_text(encoding="utf-8"))
            _require(
                ledger.get("schema_version") == SUITE_LEDGER_SCHEMA_VERSION
                and ledger.get("suite_sha256") == suite["manifest"]["suite_sha256"],
                f"Suite ledger identity mismatch: {suite['suite_id']}",
            )
        else:
            ledger = {
                "schema_version": SUITE_LEDGER_SCHEMA_VERSION,
                "suite_id": suite["suite_id"],
                "suite_sha256": suite["manifest"]["suite_sha256"],
                "checkpoint_inventory_sha256": suite["manifest"]["checkpoint_inventory_sha256"],
                "budget": suite["manifest"]["global_budget"],
                "units": {
                    row["local_unit_id"]: {"status": "pending"}
                    for row in suite["units"]
                },
            }
            _write_json(path, ledger)
        _require(
            set(ledger.get("units") or {})
            == {row["local_unit_id"] for row in suite["units"]},
            f"Suite ledger unit set mismatch: {suite['suite_id']}",
        )
        suite_ledgers[suite["suite_id"]] = (path, ledger)
    return central_path, central, suite_ledgers


def _pressure_reason(
    completed: subprocess.CompletedProcess[Any],
    patterns: tuple[str, ...],
    exit_codes: tuple[int, ...],
) -> str | None:
    stderr = completed.stderr or ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    lowered = stderr.lower()
    matched = next((pattern for pattern in patterns if pattern.lower() in lowered), None)
    if matched:
        return f"stderr matched {matched!r}"
    if completed.returncode in exit_codes:
        return f"exit code {completed.returncode}"
    return None


def _auditable_failed_usage(result_path: Path, config: dict[str, Any]) -> dict[str, float] | None:
    """Return usage only when a failed result still has the frozen unit identity."""
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        expected_schema = (
            "are-controller-run-v0.4"
            if config.get("trace_two_stage")
            else "are-controller-run-v0.3"
        )
        if result.get("schema_version") != expected_schema:
            return None
        for field in (
            "suite_unit_id",
            "unit_spec_sha256",
            "suite_sha256",
            "experiment_id",
            "strategy",
            "experiment_seed",
            "model",
        ):
            if result.get(field) != config.get(field):
                return None
        if result.get("sampling_config") != config.get("sampling"):
            return None
        initial = result.get("initial_total_budget") or {}
        if any(
            float(initial.get(key, -1)) != float(config["total_budget"][key])
            for key in HARD_BUDGET_KEYS
        ):
            return None
        usage = _usage(result)
        if any(
            usage[key] > float(config["total_budget"][key]) + 1e-12
            for key in HARD_BUDGET_KEYS
        ):
            return None
        return usage
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None


def run_multisuite(
    coordinator_path: Path,
    *,
    state_dir: Path | None = None,
    controller_command: str = "are-run-controller",
    max_active_configs: int = 30,
    max_pressure_attempts: int = 2,
    pressure_patterns: tuple[str, ...] = DEFAULT_PRESSURE_PATTERNS,
    pressure_exit_codes: tuple[int, ...] = DEFAULT_PRESSURE_EXIT_CODES,
) -> Path:
    """Run configs across nine suites without sharing or reserving their budgets."""
    _require(
        1 <= max_active_configs <= 30,
        "max_active_configs must be between 1 and 30",
    )
    _require(max_pressure_attempts > 0, "max_pressure_attempts must be positive")
    loaded = load_coordinator(coordinator_path)
    state_dir = (
        state_dir.expanduser().resolve()
        if state_dir is not None
        else loaded["path"].parent / "multisuite-v0.7-state"
    )
    with _coordinator_lock(state_dir):
        central_path, central, suite_ledgers = _initial_ledgers(loaded, state_dir)
        rows_by_id = {
            row["global_unit_id"]: (suite, row)
            for suite in loaded["suites"]
            for row in suite["units"]
        }

        def persist(global_id: str) -> None:
            suite, row = rows_by_id[global_id]
            suite_path, suite_ledger = suite_ledgers[suite["suite_id"]]
            central_entry = central["units"][global_id]
            suite_ledger["units"][row["local_unit_id"]] = {
                key: value
                for key, value in central_entry.items()
                if key not in {"suite_id", "local_unit_id"}
            }
            _write_json(suite_path, suite_ledger)
            _write_json(central_path, central)

        def record_event_once(event: dict[str, Any]) -> None:
            if event not in central["events"]:
                central["events"].append(event)

        queue: list[str] = []
        first_error: Exception | None = None
        for global_id, (suite, row) in rows_by_id.items():
            entry = central["units"][global_id]
            final_path = row["result_path"]
            if final_path.exists():
                try:
                    result = validate_completion(final_path, row["config"])
                except (KeyError, TypeError, ValueError) as error:
                    entry.update(
                        status="failed_validation",
                        result_path=str(final_path),
                        validation_error=str(error),
                    )
                    usage = _auditable_failed_usage(final_path, row["config"])
                    if usage is not None:
                        entry["usage"] = usage
                    record_event_once(
                        {
                            "kind": "historical_failure_retained",
                            "global_unit_id": global_id,
                            "status": "failed_validation",
                            "result_path": str(final_path),
                            "error": str(error),
                        }
                    )
                    persist(global_id)
                    first_error = first_error or error
                    continue
                entry.update(
                    status="completed",
                    result_path=str(final_path),
                    usage=_usage(result),
                )
                persist(global_id)
                continue
            status = entry.get("status")
            if (
                status == "failed"
                and str(entry.get("execution_error", "")).startswith("FileNotFoundError:")
                and int(entry.get("attempts", 0)) == 1
            ):
                entry["status"] = status = "launch_failure"
                entry.setdefault(
                    "launch_failures",
                    [
                        {
                            "attempt": 1,
                            "error": entry["execution_error"],
                        }
                    ],
                )
            _require(
                status
                in {
                    "pending",
                    "running",
                    "failed",
                    "failed_validation",
                    "launch_failure",
                    "resource_pressure",
                },
                f"Unit cannot be resumed safely: {global_id}",
            )
            if status == "pending" or (
                status == "launch_failure" and int(entry.get("attempts", 0)) < 2
            ) or (
                status == "resource_pressure"
                and int(entry.get("attempts", 0)) < max_pressure_attempts
            ):
                entry["status"] = "pending"
                queue.append(global_id)
            else:
                error = RuntimeError(
                    f"Historical {status} unit retained without automatic retry: {global_id}"
                )
                record_event_once(
                    {
                        "kind": "historical_failure_retained",
                        "global_unit_id": global_id,
                        "status": status,
                    }
                )
                first_error = first_error or error
            persist(global_id)

        executable = shutil.which(controller_command) or controller_command
        recorded_limit = central.get("active_config_limit")
        active_limit = min(
            max_active_configs,
            int(recorded_limit) if recorded_limit is not None else max_active_configs,
        )
        central["active_config_limit"] = active_limit
        _write_json(central_path, central)
        active: dict[concurrent.futures.Future[subprocess.CompletedProcess[Any]], str] = {}

        def submit(executor: concurrent.futures.ThreadPoolExecutor, global_id: str) -> None:
            _, row = rows_by_id[global_id]
            entry = central["units"][global_id]
            entry["status"] = "running"
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            persist(global_id)
            active[
                executor.submit(
                    subprocess.run,
                    [executable, "--config", str(row["unit"]["config_path"])],
                    check=False,
                    capture_output=True,
                    text=True,
                )
            ] = global_id

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_active_configs) as executor:
            while queue or active:
                while queue and len(active) < active_limit:
                    submit(executor, queue.pop(0))
                if not active:
                    break
                done, _ = concurrent.futures.wait(
                    active, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    global_id = active.pop(future)
                    _, row = rows_by_id[global_id]
                    entry = central["units"][global_id]
                    try:
                        completed = future.result()
                    except Exception as error:
                        failure = {
                            "attempt": int(entry.get("attempts", 0)),
                            "error": f"{type(error).__name__}: {error}",
                        }
                        failures = list(entry.get("launch_failures") or [])
                        failures.append(failure)
                        entry.update(
                            status="launch_failure",
                            execution_error=failure["error"],
                            launch_failures=failures,
                        )
                        persist(global_id)
                        first_error = first_error or error
                        continue
                    if completed.returncode != 0:
                        reason = _pressure_reason(
                            completed, pressure_patterns, pressure_exit_codes
                        )
                        if reason is not None:
                            previous_limit = active_limit
                            active_limit = max(1, active_limit - 1)
                            central["active_config_limit"] = active_limit
                            entry.update(
                                status="resource_pressure",
                                returncode=completed.returncode,
                                pressure_reason=reason,
                                stderr=completed.stderr,
                            )
                            central["events"].append(
                                {
                                    "kind": "resource_pressure_backoff",
                                    "global_unit_id": global_id,
                                    "reason": reason,
                                    "previous_active_config_limit": previous_limit,
                                    "active_config_limit": active_limit,
                                }
                            )
                            persist(global_id)
                            if int(entry.get("attempts", 0)) < max_pressure_attempts:
                                queue.append(global_id)
                            continue
                        entry.update(
                            status="failed",
                            returncode=completed.returncode,
                            stderr=completed.stderr,
                        )
                        persist(global_id)
                        first_error = first_error or RuntimeError(
                            f"Controller failed for {global_id} with exit code {completed.returncode}"
                        )
                        continue
                    try:
                        result = validate_completion(row["result_path"], row["config"])
                    except (KeyError, TypeError, ValueError) as error:
                        entry.update(
                            status="failed_validation",
                            result_path=str(row["result_path"]),
                            validation_error=str(error),
                        )
                        usage = _auditable_failed_usage(row["result_path"], row["config"])
                        if usage is not None:
                            entry["usage"] = usage
                        persist(global_id)
                        first_error = first_error or error
                        continue
                    entry.update(
                        status="completed",
                        result_path=str(row["result_path"]),
                        usage=_usage(result),
                    )
                    persist(global_id)
        if first_error is not None:
            raise first_error
        if any(row.get("status") != "completed" for row in central["units"].values()):
            return central_path

        suite_summaries = []
        for suite in loaded["suites"]:
            _, ledger = suite_ledgers[suite["suite_id"]]
            budget = suite["manifest"]["global_budget"]
            budget_keys = [key for key in HARD_BUDGET_KEYS if key in budget]
            totals = {key: 0.0 for key in budget_keys}
            for entry in ledger["units"].values():
                for key in totals:
                    totals[key] += float((entry.get("usage") or {}).get(key, 0.0))
            for key in totals:
                _require(
                    totals[key] <= float(budget[key]) + 1e-12,
                    f"Suite {suite['suite_id']} exceeded its independent {key} budget",
                )
            suite_summaries.append(
                {
                    "suite_id": suite["suite_id"],
                    "suite_sha256": suite["manifest"]["suite_sha256"],
                    "checkpoint_inventory_sha256": suite["manifest"]["checkpoint_inventory_sha256"],
                    "completed_units": len(ledger["units"]),
                    "budget": budget,
                    "actual_usage": totals,
                    "remaining_budget": {
                        key: float(budget[key]) - totals[key] for key in totals
                    },
                }
            )
        summary = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "completed_units": len(central["units"]),
            "suite_count": len(suite_summaries),
            "max_active_configs": max_active_configs,
            "final_active_config_limit": active_limit,
            "events": central["events"],
            "suites": suite_summaries,
        }
        summary_path = state_dir / "summary.json"
        _write_json(summary_path, summary)
        return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the v0.7 nine-suite coordinator.")
    parser.add_argument("--coordinator", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--controller-command", default="are-run-controller")
    parser.add_argument("--max-active-configs", type=int, default=30)
    parser.add_argument("--max-pressure-attempts", type=int, default=2)
    parser.add_argument("--pressure-pattern", action="append")
    parser.add_argument("--pressure-exit-code", action="append", type=int)
    args = parser.parse_args()
    print(
        run_multisuite(
            args.coordinator,
            state_dir=args.state_dir,
            controller_command=args.controller_command,
            max_active_configs=args.max_active_configs,
            max_pressure_attempts=args.max_pressure_attempts,
            pressure_patterns=tuple(args.pressure_pattern or DEFAULT_PRESSURE_PATTERNS),
            pressure_exit_codes=tuple(
                args.pressure_exit_code or DEFAULT_PRESSURE_EXIT_CODES
            ),
        )
    )


if __name__ == "__main__":
    main()
