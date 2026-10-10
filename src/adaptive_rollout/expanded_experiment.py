from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import threading
import tomllib
from pathlib import Path
from typing import Any

from adaptive_rollout import comparison_suite
from adaptive_rollout.runner import prepare_checkpoints
from adaptive_rollout.task_preparation import admit_completed_smoke_results


MASTER_SCHEMA_VERSION = "are-expanded-comparison-v0.7"
AMENDED_MASTER_SCHEMA_VERSION = "are-expanded-comparison-v0.7.1"
PROTOCOL_SCHEMA_VERSION = "are-algorithm-comparison-suite-v0.7"
AMENDED_PROTOCOL_SCHEMA_VERSION = "are-algorithm-comparison-suite-v0.7.1"
COORDINATOR_SCHEMA_VERSION = "are-multisuite-coordinator-v0.7"
ENVIRONMENT_SCHEMA_VERSION = "are-expanded-environment-preparation-v0.7"
LEDGER_SCHEMA_VERSION = "are-expanded-checkpoint-preparation-v0.7"
STRATEGIES = (
    "root_uniform",
    "fixed_branching",
    "success_oriented_adaptive",
    "trace_contrastive",
    "cost_aware_contrastive",
)
RESOURCE_PRESSURE_PATTERNS = (
    "too many sandboxes",
    "capacity exceeded",
    "quota exceeded",
    "rate limit",
    "status code 429",
    "resource temporarily unavailable",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _resource_pressure_reason(error: Exception) -> str | None:
    message = str(error).lower()
    matched = next(
        (pattern for pattern in RESOURCE_PRESSURE_PATTERNS if pattern in message),
        None,
    )
    return f"error matched {matched!r}" if matched else None


def _suite_tasks(suite: dict[str, Any]) -> list[str]:
    tasks = suite.get("evaluation_task_ids", suite.get("task_ids"))
    _require(isinstance(tasks, list), "Every suite must define evaluation_task_ids")
    return [str(task) for task in tasks]


def load_master(master_path: Path) -> dict[str, Any]:
    """Load and validate the frozen nine-suite expanded experiment."""
    master_path = master_path.expanduser().resolve()
    raw = json.loads(master_path.read_text(encoding="utf-8"))
    amendment = raw.get("schema_version") == AMENDED_MASTER_SCHEMA_VERSION
    if amendment:
        parent_path = (master_path.parent / raw["parent_protocol"]).resolve()
        parent_bytes = parent_path.read_bytes()
        _require(
            hashlib.sha256(parent_bytes).hexdigest() == raw.get("parent_protocol_sha256"),
            "Amended comparison parent hash mismatch",
        )
        parent = json.loads(parent_bytes)
        _require(
            parent.get("schema_version") == MASTER_SCHEMA_VERSION,
            "Amended comparison must reference a v0.7 parent",
        )
        exclusion = raw.get("infrastructure_exclusion") or {}
        excluded_tasks = [str(task) for task in exclusion.get("task_ids") or []]
        _require(
            len(excluded_tasks) == 2 and len(set(excluded_tasks)) == 2,
            "v0.7.1 must exclude exactly two unique infrastructure-failed tasks",
        )
        raw = {
            **parent,
            **raw,
            "suites": [
                {
                    **suite,
                    "evaluation_task_ids": [
                        task
                        for task in suite["evaluation_task_ids"]
                        if task not in excluded_tasks
                    ],
                }
                for suite in parent["suites"]
            ],
        }
    _require(
        raw.get("schema_version")
        in {MASTER_SCHEMA_VERSION, AMENDED_MASTER_SCHEMA_VERSION},
        "Unsupported expanded comparison schema",
    )
    suites = raw.get("suites") or []
    _require(len(suites) == 9, "Expanded comparison must contain exactly nine suites")
    suite_ids = [str(suite.get("suite_id") or "") for suite in suites]
    _require(all(suite_ids), "Every suite must have a non-empty suite_id")
    _require(len(set(suite_ids)) == 9, "Suite IDs must be unique")

    all_tasks: list[str] = []
    normalized_suites = []
    for suite in suites:
        tasks = _suite_tasks(suite)
        expected_sizes = {2, 3} if amendment else {3}
        _require(len(tasks) in expected_sizes and len(set(tasks)) == len(tasks),
                 f"Suite {suite['suite_id']} has an invalid task count")
        all_tasks.extend(tasks)
        normalized_suites.append({**suite, "evaluation_task_ids": tasks})
    expected_task_count = 25 if amendment else 27
    _require(
        len(all_tasks) == expected_task_count
        and len(set(all_tasks)) == len(all_tasks),
        f"Expanded comparison must contain exactly {expected_task_count} globally unique tasks",
    )

    development = [str(task) for task in raw.get("development_task_ids") or []]
    historical = [str(task) for task in raw.get("historical_task_ids") or []]
    _require(development, "development_task_ids must be non-empty")
    _require(historical, "historical_task_ids must be non-empty")
    excluded = set(development) | set(historical)
    _require(
        not (set(all_tasks) & excluded),
        "Expanded tasks must exclude historical and development task IDs",
    )

    seeds = raw.get("replicate_seeds")
    _require(
        isinstance(seeds, list) and len(seeds) == 3 and len(set(seeds)) == 3,
        "Expanded comparison must define exactly three unique replicate seeds",
    )
    _require(
        list((raw.get("strategies") or {}).keys()) == list(STRATEGIES),
        "Expanded comparison must define the five frozen strategies in order",
    )
    shared = raw.get("shared") or {}
    _require(
        shared.get("max_concurrent_rollouts") == 2,
        "shared.max_concurrent_rollouts must be 2",
    )
    for field in ("two_stage", "adaptive_estimator"):
        _require(isinstance(raw.get(field), dict), f"{field} must be defined")
    return {
        "path": master_path,
        "raw": {**raw, "suites": normalized_suites},
        "suite_ids": suite_ids,
        "task_ids": all_tasks,
        "sha256": hashlib.sha256(master_path.read_bytes()).hexdigest(),
    }


def create_environment_config(
    master_path: Path, swebench_root: Path, output_path: Path
) -> Path:
    loaded = load_master(master_path)
    swebench_root = swebench_root.expanduser().resolve()
    tasks = []
    for task_id in loaded["task_ids"]:
        task_path = swebench_root / "v2" / "tasks" / task_id / "task.toml"
        _require(task_path.is_file(), f"Task configuration is missing: {task_path}")
        task = tomllib.loads(task_path.read_text(encoding="utf-8"))
        image = (task.get("environment") or {}).get("docker_image")
        _require(bool(image), f"Task docker image is missing: {task_path}")
        tasks.append({"task_id": task_id, "source_image": str(image)})
    config = {
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "master_path": str(loaded["path"]),
        "master_sha256": loaded["sha256"],
        "sandbox_provider": loaded["raw"]["shared"]["sandbox_provider"],
        "tasks": tasks,
    }
    output_path = output_path.expanduser().resolve()
    _write_json(output_path, config)
    return output_path


def write_suite_protocols(master_path: Path, output_dir: Path) -> dict[str, Path]:
    loaded = load_master(master_path)
    raw = loaded["raw"]
    output_dir = output_dir.expanduser().resolve()
    paths: dict[str, Path] = {}
    optional_fields = ("comparison_rules", "metrics")
    estimator = {
        **raw["adaptive_estimator"],
        "evidence_sources": [
            {
                **source,
                "path": str(
                    (loaded["path"].parent / source["path"]).expanduser().resolve()
                ),
            }
            for source in raw["adaptive_estimator"]["evidence_sources"]
        ],
    }
    for suite in raw["suites"]:
        task_count = len(suite["evaluation_task_ids"])
        shared = json.loads(json.dumps(raw["shared"]))
        if task_count != 3:
            shared["max_actions"] = 6 * task_count
            shared["total_budget"] = {
                key: (
                    value
                    if key == "max_output_tokens_per_call"
                    else (
                        value * task_count // 3
                        if isinstance(value, int)
                        else round(value * task_count / 3, 12)
                    )
                )
                for key, value in shared["total_budget"].items()
            }
        protocol = {
            "schema_version": (
                AMENDED_PROTOCOL_SCHEMA_VERSION
                if raw["schema_version"] == AMENDED_MASTER_SCHEMA_VERSION
                else PROTOCOL_SCHEMA_VERSION
            ),
            "status": "frozen_pre_reward",
            "master_protocol_path": str(loaded["path"]),
            "master_protocol_sha256": loaded["sha256"],
            "suite_id": suite["suite_id"],
            **(
                {"experiment_id_prefix": f"{suite['suite_id']}-v0.7.1"}
                if raw["schema_version"] == AMENDED_MASTER_SCHEMA_VERSION
                else {}
            ),
            "development_task_ids": raw["development_task_ids"],
            "evaluation_task_ids": suite["evaluation_task_ids"],
            "replicate_seeds": raw["replicate_seeds"],
            "formal_unit_count": 15,
            "shared": shared,
            "two_stage": {
                **raw["two_stage"],
                "root_budget": 2 * task_count,
            },
            "strategies": raw["strategies"],
            "adaptive_estimator": estimator,
            **{field: raw[field] for field in optional_fields if field in raw},
        }
        if "infrastructure_exclusion" in raw:
            protocol["infrastructure_exclusion"] = raw["infrastructure_exclusion"]
        path = output_dir / f"{suite['suite_id']}.json"
        _write_json(path, protocol)
        paths[str(suite["suite_id"])] = path
    return paths


def _preparation_path(checkpoint_root: Path, suite_id: str, seed: Any, task: str) -> Path:
    return (
        checkpoint_root
        / suite_id
        / f"seed-{seed}"
        / "checkpoints"
        / task
        / "preparation.json"
    )


def _validate_preparation(
    path: Path, *, task_id: str, shared: dict[str, Any]
) -> None:
    _require(path.is_file(), f"Checkpoint preparation is missing: {path}")
    preparation = json.loads(path.read_text(encoding="utf-8"))
    _require(preparation.get("status") == "completed", f"Preparation is incomplete: {path}")
    _require(preparation.get("task_id") == task_id, f"Preparation task mismatch: {path}")
    _require(preparation.get("model") == shared["model"], f"Preparation model mismatch: {path}")
    _require(
        preparation.get("sampling_config") == shared["sampling"],
        f"Preparation sampling mismatch: {path}",
    )
    _require(
        preparation.get("checkpoint_steps") == shared["checkpoint_steps"],
        f"Preparation checkpoint steps mismatch: {path}",
    )
    _require(
        preparation.get("sandbox_provider") == shared["sandbox_provider"],
        f"Preparation provider mismatch: {path}",
    )
    rows = preparation.get("checkpoints") or []
    _require(
        [row.get("step") for row in rows] == shared["checkpoint_steps"],
        f"Preparation checkpoint inventory mismatch: {path}",
    )
    for row, step in zip(rows, shared["checkpoint_steps"]):
        expected = path.parent / f"step-{step:04d}"
        _require(
            Path(str(row.get("path"))).expanduser().resolve() == expected.resolve()
            and expected.is_dir(),
            f"Prepared checkpoint path mismatch: {expected}",
        )


def prepare_all_checkpoints(
    master_path: Path,
    swebench_root: Path,
    checkpoint_root: Path,
    *,
    max_concurrent: int = 2,
    max_attempts: int = 2,
) -> Path:
    _require(max_concurrent > 0, "max_concurrent must be positive")
    _require(max_attempts > 0, "max_attempts must be positive")
    loaded = load_master(master_path)
    raw = loaded["raw"]
    shared = raw["shared"]
    checkpoint_root = checkpoint_root.expanduser().resolve()
    swebench_root = swebench_root.expanduser().resolve()
    ledger_path = checkpoint_root / "preparation_ledger.json"
    jobs = {
        f"{suite['suite_id']}:seed-{seed}:{task}": {
            "suite_id": suite["suite_id"],
            "seed": seed,
            "task_id": task,
            "status": "pending",
            "attempts": 0,
            "preparation_path": str(
                _preparation_path(checkpoint_root, suite["suite_id"], seed, task)
            ),
        }
        for suite in raw["suites"]
        for seed in raw["replicate_seeds"]
        for task in suite["evaluation_task_ids"]
    }
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        _require(ledger.get("schema_version") == LEDGER_SCHEMA_VERSION, "Unsupported preparation ledger")
        if ledger.get("master_sha256") != loaded["sha256"]:
            exclusion = raw.get("infrastructure_exclusion") or {}
            _require(
                ledger.get("master_sha256") == raw.get("parent_protocol_sha256"),
                "Preparation ledger belongs to another master",
            )
            excluded_ids = set(exclusion.get("task_ids") or [])
            removed = {
                job_id: entry
                for job_id, entry in ledger["jobs"].items()
                if entry.get("task_id") in excluded_ids
            }
            _require(len(removed) == 6, "Expected six excluded checkpoint units")
            ledger["excluded_jobs"] = removed
            ledger["jobs"] = {
                job_id: entry
                for job_id, entry in ledger["jobs"].items()
                if job_id not in removed
            }
            ledger["parent_master_path"] = ledger["master_path"]
            ledger["parent_master_sha256"] = ledger["master_sha256"]
            ledger["master_path"] = str(loaded["path"])
            ledger["master_sha256"] = loaded["sha256"]
            ledger.setdefault("events", []).append(
                {
                    "kind": "versioned_infrastructure_exclusion",
                    "excluded_task_ids": sorted(excluded_ids),
                    "excluded_job_count": len(removed),
                }
            )
        _require(
            max_attempts >= int(ledger.get("max_attempts", 0)),
            "Preparation ledger max_attempts cannot decrease",
        )
        ledger["max_attempts"] = max_attempts
        _require(set(ledger.get("jobs") or {}) == set(jobs), "Preparation ledger job set mismatch")
        for job_id, expected in jobs.items():
            entry = ledger["jobs"][job_id]
            _require(
                all(entry.get(key) == expected[key] for key in ("suite_id", "seed", "task_id", "preparation_path")),
                f"Preparation ledger identity mismatch: {job_id}",
            )
    else:
        ledger = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "master_path": str(loaded["path"]),
            "master_sha256": loaded["sha256"],
            "max_attempts": max_attempts,
            "max_concurrent_requested": max_concurrent,
            "active_concurrent_limit": max_concurrent,
            "events": [],
            "jobs": jobs,
        }
        _write_json(ledger_path, ledger)

    lock = threading.Lock()

    def persist() -> None:
        _write_json(ledger_path, ledger)

    queue = []
    for job_id, entry in ledger["jobs"].items():
        path = Path(entry["preparation_path"])
        if entry.get("status") == "completed" or path.exists():
            _validate_preparation(path, task_id=entry["task_id"], shared=shared)
            entry["status"] = "completed"
            continue
        _require(
            entry.get("status") in {"pending", "running", "failed"},
            f"Preparation cannot be resumed safely: {job_id}",
        )
        _require(
            int(entry.get("attempts", 0)) < max_attempts,
            f"Preparation exhausted {max_attempts} attempts: {job_id}",
        )
        entry["status"] = "pending"
        queue.append(job_id)
    persist()

    def run_attempt(job_id: str) -> None:
        entry = ledger["jobs"][job_id]
        with lock:
            entry["status"] = "running"
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            attempt = entry["attempts"]
            persist()
        task_hash = hashlib.sha256(entry["task_id"].encode()).hexdigest()[:10]
        job_name = (
            f"expanded-{entry['suite_id']}-seed-{entry['seed']}-{task_hash}"
            f"-attempt-{attempt}"
        )
        try:
            path = prepare_checkpoints(
                task_id=entry["task_id"],
                checkpoint_steps=shared["checkpoint_steps"],
                model=shared["model"],
                job_name=job_name,
                swebench_root=swebench_root,
                out_root=Path(entry["preparation_path"]).parents[1],
                sampling_config=shared["sampling"],
                prefix_cost_usd=shared["root_action_budget"]["cost_usd"],
                prefix_wall_seconds=shared["root_action_budget"]["wall_seconds"],
                sandbox_provider=shared["sandbox_provider"],
            )
            expected = Path(entry["preparation_path"])
            _require(
                path.expanduser().resolve() == expected.resolve(),
                f"Preparation output mismatch: {job_id}",
            )
            _validate_preparation(
                expected, task_id=entry["task_id"], shared=shared
            )
        except Exception as error:
            with lock:
                entry.setdefault("failures", []).append(
                    {
                        "attempt": attempt,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                entry.update(
                    status="failed",
                    error_type=type(error).__name__,
                    error=str(error),
                )
                persist()
            raise
        with lock:
            entry.update(status="completed", job_name=job_name)
            entry.pop("error_type", None)
            entry.pop("error", None)
            persist()

    errors: list[tuple[str, Exception]] = []
    active_limit = min(
        max_concurrent, int(ledger.get("active_concurrent_limit", max_concurrent))
    )
    ledger["max_concurrent_requested"] = max_concurrent
    ledger["active_concurrent_limit"] = active_limit
    ledger.setdefault("events", [])
    persist()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        active: dict[concurrent.futures.Future[None], str] = {}
        while queue or active:
            while queue and len(active) < active_limit:
                job_id = queue.pop(0)
                active[executor.submit(run_attempt, job_id)] = job_id
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                job_id = active.pop(future)
                try:
                    future.result()
                except Exception as error:
                    reason = _resource_pressure_reason(error)
                    if reason is not None:
                        previous_limit = active_limit
                        active_limit = max(1, active_limit - 1)
                        ledger["active_concurrent_limit"] = active_limit
                        ledger["events"].append(
                            {
                                "kind": "resource_pressure_backoff",
                                "job_id": job_id,
                                "reason": reason,
                                "previous_active_concurrent_limit": previous_limit,
                                "active_concurrent_limit": active_limit,
                            }
                        )
                        persist()
                    if int(ledger["jobs"][job_id]["attempts"]) < max_attempts:
                        queue.append(job_id)
                    else:
                        errors.append((job_id, error))
    if errors:
        job_id, error = errors[0]
        raise RuntimeError(f"Checkpoint preparation failed: {job_id}: {error}") from error
    _require(
        all(entry.get("status") == "completed" for entry in ledger["jobs"].values()),
        "Not all checkpoint preparations completed",
    )
    return ledger_path


def materialize_expanded_experiment(
    master_path: Path,
    checkpoint_root: Path,
    output_dir: Path,
    swebench_root: Path,
) -> Path:
    loaded = load_master(master_path)
    checkpoint_root = checkpoint_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    ledger_path = checkpoint_root / "preparation_ledger.json"
    _require(ledger_path.is_file(), "Checkpoint preparation ledger is missing")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    _require(ledger.get("master_sha256") == loaded["sha256"], "Preparation ledger belongs to another master")
    _require(
        len(ledger.get("jobs") or {}) == len(loaded["task_ids"]) * 3
        and all(row.get("status") == "completed" for row in ledger["jobs"].values()),
        "All included checkpoint preparations must complete before materialization",
    )
    shared = loaded["raw"]["shared"]
    for row in ledger["jobs"].values():
        _validate_preparation(
            Path(row["preparation_path"]), task_id=row["task_id"], shared=shared
        )

    protocols = write_suite_protocols(master_path, output_dir / "protocols")
    suites = []
    for suite in loaded["raw"]["suites"]:
        suite_id = str(suite["suite_id"])
        manifest = comparison_suite.materialize_suite(
            protocols[suite_id],
            checkpoint_root / suite_id,
            output_dir / "suites" / suite_id,
            swebench_root,
        )
        suites.append({"suite_id": suite_id, "manifest": str(manifest.resolve())})
    coordinator_path = output_dir / "coordinator.json"
    _write_json(
        coordinator_path,
        {"schema_version": COORDINATOR_SCHEMA_VERSION, "suites": suites},
    )
    return coordinator_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up the v0.7 expanded comparison.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--master", type=Path, required=True)
    environment = subparsers.add_parser("environment-config")
    environment.add_argument("--master", type=Path, required=True)
    environment.add_argument("--swebench-root", type=Path, required=True)
    environment.add_argument("--output", type=Path, required=True)
    prepare = subparsers.add_parser("prepare-checkpoints")
    prepare.add_argument("--master", type=Path, required=True)
    prepare.add_argument("--swebench-root", type=Path, required=True)
    prepare.add_argument("--checkpoint-root", type=Path, required=True)
    prepare.add_argument("--max-concurrent", type=int, default=2)
    prepare.add_argument("--max-attempts", type=int, default=2)
    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--master", type=Path, required=True)
    materialize.add_argument("--checkpoint-root", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--swebench-root", type=Path, required=True)
    environments = subparsers.add_parser("admit-environments")
    environments.add_argument("--input", type=Path, required=True)
    environments.add_argument("--swebench-root", type=Path, required=True)
    environments.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        loaded = load_master(args.master)
        print(json.dumps({"suite_count": 9, "task_count": len(loaded["task_ids"])}))
    elif args.command == "environment-config":
        print(create_environment_config(args.master, args.swebench_root, args.output))
    elif args.command == "prepare-checkpoints":
        print(
            prepare_all_checkpoints(
                args.master,
                args.swebench_root,
                args.checkpoint_root,
                max_concurrent=args.max_concurrent,
                max_attempts=args.max_attempts,
            )
        )
    elif args.command == "materialize":
        print(
            materialize_expanded_experiment(
                args.master, args.checkpoint_root, args.output, args.swebench_root
            )
        )
    else:
        print(
            admit_completed_smoke_results(
                args.input,
                swebench_root=args.swebench_root,
                output_path=args.output,
            )
        )


if __name__ == "__main__":
    main()
