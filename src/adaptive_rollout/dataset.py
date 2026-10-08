from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.runner import (
    ContinuationFailure,
    DEFAULT_SWEBENCH_ROOT,
    make_job_name,
    run_checkpoint_continuation,
)


DATASET_SCHEMA_VERSION = "are-prefix-value-v0.1"
ContinuationExecutor = Callable[..., dict[str, Any]]


def _json_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_fingerprint(manifest: dict[str, Any]) -> str:
    """Content identity shared by every continuation from one checkpoint."""
    identity = {
        "checkpoint_version": manifest.get("checkpoint_version"),
        "task_id": manifest.get("task_id"),
        "run_id": manifest.get("run_id"),
        "step": manifest.get("step"),
        "repo": manifest.get("repo"),
        "agent": manifest.get("agent"),
        "files": manifest.get("files"),
    }
    return _json_hash(identity)


def _checkpoint_usage(agent_state: dict[str, Any]) -> dict[str, int]:
    totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    for message in agent_state.get("messages", []):
        response = (message.get("extra") or {}).get("response") or {}
        usage = response.get("usage") or {}
        totals["input_tokens"] += int(usage.get("prompt_tokens") or 0)
        totals["output_tokens"] += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        totals["cached_tokens"] += int(
            details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        )
    return totals


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _suffix_metrics(
    branch_record: dict[str, Any],
    prefix_usage: dict[str, int],
    pre_calls: int,
) -> dict[str, int | float | None]:
    metrics = branch_record.get("metrics") or {}
    agent_steps = [
        step for step in branch_record.get("steps", []) if step.get("source") == "agent"
    ]
    suffix_steps = agent_steps[pre_calls:]
    result: dict[str, int | float | None] = {
        "input_tokens": max(
            0, int(metrics.get("input_tokens") or 0) - prefix_usage["input_tokens"]
        ),
        "output_tokens": max(
            0, int(metrics.get("output_tokens") or 0) - prefix_usage["output_tokens"]
        ),
        "cached_tokens": max(
            0, int(metrics.get("cached_tokens") or 0) - prefix_usage["cached_tokens"]
        ),
        "environment_steps": len(suffix_steps),
        "tool_steps": sum(len(step.get("actions") or []) for step in suffix_steps),
    }
    return result


def _default_executor(**kwargs: Any) -> dict[str, Any]:
    summary, _, _ = run_checkpoint_continuation(**kwargs)
    return summary


def _validate_budget(budget: dict[str, Any]) -> None:
    for key in ("remaining_api_calls", "remaining_cost_usd", "remaining_wall_seconds"):
        value = budget.get(key)
        if value is not None and value <= 0:
            raise ValueError(f"budget.{key} must be greater than zero")


def validate_dataset_config(
    config: dict[str, Any], *, config_base: Path
) -> dict[str, Any]:
    default_k = int(config.get("continuations_per_checkpoint", 4))
    if default_k <= 0:
        raise ValueError("continuations_per_checkpoint must be greater than zero")
    max_attempts = int(config.get("max_attempts_per_branch", 2))
    if max_attempts <= 0:
        raise ValueError("max_attempts_per_branch must be greater than zero")
    default_budget = config.get("budget") or {}
    sampling = config.get("sampling") or {}
    if not isinstance(default_budget, dict) or not isinstance(sampling, dict):
        raise ValueError("sampling and budget must be objects")
    _validate_budget(default_budget)
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a non-empty list")

    checkpoints = []
    continuation_count = 0
    prefix_cost = 0.0
    maximum_incremental_cost = 0.0
    for task in tasks:
        task_id = task.get("task_id")
        configured = task.get("checkpoints")
        if not task_id or not isinstance(configured, list) or not configured:
            raise ValueError("Each task requires task_id and a non-empty checkpoints list")
        for checkpoint_config in configured:
            path = Path(checkpoint_config["path"]).expanduser()
            if not path.is_absolute():
                path = config_base / path
            path = path.resolve()
            manifest, _ = load_checkpoint(path)
            if manifest.get("task_id") != task_id:
                raise ValueError(
                    f"Checkpoint task mismatch: {manifest.get('task_id')} != {task_id}"
                )
            k = int(checkpoint_config.get("continuations", default_k))
            if k <= 0:
                raise ValueError("checkpoint continuations must be greater than zero")
            budget = {**default_budget, **(checkpoint_config.get("budget") or {})}
            _validate_budget(budget)
            continuation_count += k
            prefix_cost += float(manifest["agent"]["cost_usd"])
            if budget.get("remaining_cost_usd") is not None:
                maximum_incremental_cost += k * float(budget["remaining_cost_usd"])
            checkpoints.append(
                {
                    "task_id": task_id,
                    "checkpoint_id": checkpoint_config.get("checkpoint_id") or path.name,
                    "path": str(path),
                    "step": manifest.get("step"),
                    "fingerprint": checkpoint_fingerprint(manifest),
                    "continuations": k,
                    "prefix_cost_usd": manifest["agent"]["cost_usd"],
                }
            )
    return {
        "valid": True,
        "task_count": len({checkpoint["task_id"] for checkpoint in checkpoints}),
        "checkpoint_count": len(checkpoints),
        "unique_checkpoint_states": len(
            {checkpoint["fingerprint"] for checkpoint in checkpoints}
        ),
        "continuation_count": continuation_count,
        "max_attempts_per_branch": max_attempts,
        "shared_prefix_cost_usd": prefix_cost,
        "configured_incremental_model_cost_limit_usd": maximum_incremental_cost,
        "configured_budget_matched_model_cost_usd": (
            prefix_cost + maximum_incremental_cost
        ),
        "hard_model_cost_upper_bound_usd": None,
        "cost_limit_semantics": "pre-request soft limit; one final request may overshoot",
        "checkpoints": checkpoints,
    }


def collect_dataset(
    config: dict[str, Any],
    *,
    config_base: Path,
    executor: ContinuationExecutor = _default_executor,
) -> Path:
    """Collect configured continuations, resuming completed branches by identity."""
    output_dir = Path(config.get("output_dir", "datasets/prefix-values"))
    if not output_dir.is_absolute():
        output_dir = config_base / output_dir
    output_dir = output_dir.expanduser().resolve()
    swebench_root = Path(
        config.get("swebench_root", str(DEFAULT_SWEBENCH_ROOT))
    ).expanduser().resolve()
    model = config.get("model", "deepseek/deepseek-flash")
    sampling = config.get("sampling") or {}
    default_budget = config.get("budget") or {}
    default_k = int(config.get("continuations_per_checkpoint", 4))
    if default_k <= 0:
        raise ValueError("continuations_per_checkpoint must be greater than zero")
    max_attempts = int(config.get("max_attempts_per_branch", 2))
    if max_attempts <= 0:
        raise ValueError("max_attempts_per_branch must be greater than zero")
    if not isinstance(sampling, dict) or not isinstance(default_budget, dict):
        raise ValueError("sampling and budget must be objects")
    _validate_budget(default_budget)

    if executor is _default_executor and not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not loaded; load it from a repository-external "
            "secrets file before collecting real continuations"
        )

    env = os.environ.copy()
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )
    agent_env = ["DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}"]
    experiment_id = config.get("experiment_id") or make_job_name()
    records: list[dict[str, Any]] = []

    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a non-empty list")

    for task in tasks:
        task_id = task.get("task_id")
        task_group = task.get("task_group") or task_id
        checkpoints = task.get("checkpoints")
        if not task_id or not isinstance(checkpoints, list) or not checkpoints:
            raise ValueError("Each task requires task_id and a non-empty checkpoints list")
        for checkpoint_config in checkpoints:
            checkpoint_path = Path(checkpoint_config["path"]).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = config_base / checkpoint_path
            checkpoint_path = checkpoint_path.resolve()
            manifest, agent_state = load_checkpoint(checkpoint_path)
            if manifest.get("task_id") != task_id:
                raise ValueError(
                    f"Checkpoint task mismatch: {manifest.get('task_id')} != {task_id}"
                )
            fingerprint = checkpoint_fingerprint(manifest)
            checkpoint_id = checkpoint_config.get("checkpoint_id") or checkpoint_path.name
            checkpoint_step = int(manifest["step"])
            prefix_usage = _checkpoint_usage(agent_state)
            pre_calls = int(manifest["agent"]["api_calls"])
            pre_cost = float(manifest["agent"]["cost_usd"])
            k = int(checkpoint_config.get("continuations", default_k))
            if k <= 0:
                raise ValueError("checkpoint continuations must be greater than zero")
            budget = {**default_budget, **(checkpoint_config.get("budget") or {})}
            _validate_budget(budget)
            identity = _json_hash(
                {
                    "checkpoint_fingerprint": fingerprint,
                    "task_group": task_group,
                    "model": model,
                    "sampling": sampling,
                    "budget": budget,
                }
            )
            state_dir = (
                output_dir
                / "records"
                / _safe_name(task_id)
                / _safe_name(checkpoint_id)
            )

            for index in range(k):
                branch_id = f"branch-{index:03d}"
                record_path = state_dir / f"{branch_id}.json"
                attempt = 1
                prior_infrastructure_attempts = 0
                if record_path.exists():
                    existing = json.loads(record_path.read_text(encoding="utf-8"))
                    if (
                        existing.get("experiment_identity") == identity
                        and existing.get("status") == "completed"
                    ):
                        records.append(existing)
                        continue
                    if existing.get("experiment_identity") == identity:
                        # Legacy failures have no reliable stage metadata; never
                        # risk rerunning a paid continuation implicitly.
                        recoverable = existing.get("recoverable", False)
                        exhausted = int(existing.get("attempt", 1)) >= max_attempts
                        if not recoverable or exhausted:
                            existing["retry_exhausted"] = bool(
                                recoverable and exhausted
                            )
                            _write_json(record_path, existing)
                            records.append(existing)
                            continue
                        attempt = int(existing.get("attempt", 1)) + 1
                        prior_infrastructure_attempts = int(
                            existing.get("infrastructure_failure_attempts", 1)
                        )

                base_record = {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "experiment_id": experiment_id,
                    "experiment_identity": identity,
                    "task_id": task_id,
                    "task_group": task_group,
                    "checkpoint_id": checkpoint_id,
                    "branch_id": branch_id,
                    "attempt": attempt,
                    "infrastructure_failure_attempts": prior_infrastructure_attempts,
                    "max_attempts": max_attempts,
                    "checkpoint_fingerprint": fingerprint,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_position": checkpoint_step,
                    "checkpoint_metadata": {
                        "checkpoint_version": manifest.get("checkpoint_version"),
                        "created_at": manifest.get("created_at"),
                        "source_run_id": manifest.get("run_id"),
                        "repo_base_commit": (manifest.get("repo") or {}).get(
                            "base_commit"
                        ),
                    },
                    "model": model,
                    "sampling_config": sampling,
                    "budget_config": budget,
                    "shared_prefix": {
                        "api_calls": pre_calls,
                        "tokens": prefix_usage,
                        "cost_usd": pre_cost,
                        "message_count": manifest["agent"].get("message_count"),
                    },
                    "checkpoint_restore": {
                        "cost_usd": budget.get("restore_overhead_cost_usd"),
                        "cost_source": (
                            "configured"
                            if budget.get("restore_overhead_cost_usd") is not None
                            else "not_metered"
                        ),
                    },
                }
                task_key = _json_hash(task_id)[:10]
                job_name = (
                    f"{_safe_name(experiment_id)}-{task_key}-"
                    f"{_safe_name(checkpoint_id)}"
                )
                if attempt > 1:
                    job_name += f"-attempt-{attempt:03d}"
                try:
                    summary = executor(
                        task_id=task_id,
                        model=model,
                        job_name=job_name,
                        branch_id=branch_id,
                        checkpoint_path=checkpoint_path,
                        checkpoint_step=checkpoint_step,
                        checkpoint_manifest=manifest,
                        swebench_root=swebench_root,
                        out_root=output_dir / "runs",
                        run_root=output_dir / "runs" / job_name,
                        env=env,
                        agent_env=agent_env,
                        sampling_config=sampling,
                        budget_config=budget,
                        continuation_state_path=state_dir
                        / f"{branch_id}.rollout.json",
                        experiment_identity=identity,
                        checkpoint_fingerprint=fingerprint,
                    )
                    branch_record_path = Path(summary["branch_record_path"])
                    branch_record = json.loads(
                        branch_record_path.read_text(encoding="utf-8")
                    )
                    suffix = _suffix_metrics(branch_record, prefix_usage, pre_calls)
                    suffix.update(
                        {
                            "api_calls": summary["incremental_calls"],
                            "cost_usd": summary["incremental_cost"],
                        }
                    )
                    termination = summary.get("termination_reason") or "unknown"
                    reward = summary.get("regrade_reward")
                    if not isinstance(reward, (int, float)):
                        raise RuntimeError(
                            "Continuation completed without a numeric pristine regrade reward"
                        )
                    budget_exceeded = {
                        "api_calls": (
                            budget.get("remaining_api_calls") is not None
                            and summary["incremental_calls"]
                            > budget["remaining_api_calls"]
                        ),
                        "cost_usd": (
                            budget.get("remaining_cost_usd") is not None
                            and summary["incremental_cost"]
                            > budget["remaining_cost_usd"] + 1e-12
                        ),
                    }
                    budget_truncated = termination in {
                        "LimitsExceeded",
                        "TimeExceeded",
                    } or any(budget_exceeded.values())
                    if reward > 0:
                        outcome = (
                            "budget_truncated_patch_success"
                            if budget_truncated
                            else "natural_terminal_success"
                        )
                    else:
                        outcome = (
                            "budget_truncated_task_failure"
                            if budget_truncated
                            else "task_failure"
                        )
                    record = {
                        **base_record,
                        "status": "completed",
                        "outcome": outcome,
                        "terminal_reward": summary.get("rollout_reward"),
                        "pristine_regrade_reward": summary.get("regrade_reward"),
                        "value_reward": reward,
                        "value_target": {
                            "event": "pristine_regrade_reward == 1.0",
                            "conditioning": "fixed checkpoint, model, sampling, and remaining budget",
                        },
                        "incremental": suffix,
                        "checkpoint_restore": {
                            **base_record["checkpoint_restore"],
                            "wall_seconds": summary.get("restore_seconds"),
                        },
                        "termination_reason": termination,
                        "budget_truncated": budget_truncated,
                        "budget_exceeded": budget_exceeded,
                        "patch_sha256": summary.get("patch_sha256"),
                        "run_record_path": str(branch_record_path),
                        "harbor_job": summary.get("harbor_job"),
                        "timing": summary.get("timing"),
                        "regrade_only_retry": bool(
                            summary.get("regrade_only_retry")
                        ),
                        "failure_stage": None,
                        "recoverable": False,
                        "retry_exhausted": False,
                        "error": None,
                    }
                except ContinuationFailure as exc:
                    record = {
                        **base_record,
                        "infrastructure_failure_attempts": (
                            prior_infrastructure_attempts + 1
                        ),
                        "status": "infrastructure_failure",
                        "outcome": None,
                        "terminal_reward": None,
                        "pristine_regrade_reward": None,
                        "value_reward": None,
                        "value_target": {
                            "event": "pristine_regrade_reward == 1.0",
                            "conditioning": "fixed checkpoint, model, sampling, and remaining budget",
                        },
                        "incremental": None,
                        "partial_accounting": exc.partial,
                        "termination_reason": None,
                        "budget_truncated": False,
                        "failure_stage": exc.stage,
                        "recoverable": exc.recoverable,
                        "retry_action": (
                            "regrade_only"
                            if exc.stage
                            in {"regrade_failure", "artifact_retrieval_failure"}
                            and exc.recoverable
                            else "full_rollout"
                            if exc.recoverable
                            else "none"
                        ),
                        "retry_exhausted": attempt >= max_attempts,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                except Exception as exc:
                    record = {
                        **base_record,
                        "infrastructure_failure_attempts": (
                            prior_infrastructure_attempts + 1
                        ),
                        "status": "infrastructure_failure",
                        "outcome": None,
                        "terminal_reward": None,
                        "pristine_regrade_reward": None,
                        "value_reward": None,
                        "incremental": None,
                        "termination_reason": None,
                        "budget_truncated": False,
                        "failure_stage": "rollout_execution_failure",
                        "recoverable": True,
                        "retry_action": "full_rollout",
                        "retry_exhausted": attempt >= max_attempts,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                _write_json(record_path, record)
                records.append(record)

    values = aggregate_checkpoint_values(records)
    _write_jsonl(output_dir / "continuations.jsonl", records)
    _write_jsonl(output_dir / "checkpoint_values.jsonl", values)
    valid = sum(record["status"] == "completed" for record in records)
    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "sampling_config": sampling,
        "default_budget_config": default_budget,
        "expected_continuations": len(records),
        "valid_continuations": valid,
        "infrastructure_failures": len(records) - valid,
        "max_attempts_per_branch": max_attempts,
        "failure_stages": {
            stage: sum(record.get("failure_stage") == stage for record in records)
            for stage in (
                "rollout_execution_failure",
                "artifact_retrieval_failure",
                "regrade_failure",
            )
        },
        "checkpoint_count": len(values),
        "files": {
            "continuations": "continuations.jsonl",
            "checkpoint_values": "checkpoint_values.jsonl",
        },
        "config": config,
    }
    _write_json(output_dir / "dataset_manifest.json", manifest)
    return output_dir


def _confidence_interval(rewards: list[float]) -> dict[str, float | str | None]:
    n = len(rewards)
    mean = statistics.fmean(rewards)
    standard_error = statistics.stdev(rewards) / math.sqrt(n) if n > 1 else None
    if all(reward in {0.0, 1.0} for reward in rewards):
        z = 1.959963984540054
        denominator = 1 + z * z / n
        center = (mean + z * z / (2 * n)) / denominator
        margin = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / denominator
        return {
            "method": "wilson-95",
            "standard_error": standard_error,
            "lower": max(0.0, center - margin),
            "upper": min(1.0, center + margin),
        }
    margin = 1.959963984540054 * standard_error if standard_error is not None else None
    return {
        "method": "normal-95",
        "standard_error": standard_error,
        "lower": mean - margin if margin is not None else None,
        "upper": mean + margin if margin is not None else None,
    }


def aggregate_checkpoint_values(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (
            record["task_id"],
            record["checkpoint_id"],
            record["checkpoint_fingerprint"],
            record["experiment_identity"],
        )
        groups.setdefault(key, []).append(record)

    values = []
    for (task_id, checkpoint_id, fingerprint, experiment_identity), group in groups.items():
        valid = [
            record
            for record in group
            if record.get("status") == "completed"
            and isinstance(record.get("value_reward"), (int, float))
        ]
        rewards = [float(record["value_reward"]) for record in valid]
        costs = [float(record["incremental"]["cost_usd"]) for record in valid]
        prefix = group[0]["shared_prefix"]
        overheads = [
            record["checkpoint_restore"].get("cost_usd") for record in group
        ]
        known_overheads = [float(value) for value in overheads if value is not None]
        infrastructure_failures = sum(
            record.get("status") == "infrastructure_failure" for record in group
        )
        infrastructure_failure_attempts = sum(
            int(record.get("infrastructure_failure_attempts", 0)) for record in group
        )
        fully_accounted = (
            infrastructure_failure_attempts == 0
            and len(known_overheads) == len(group)
        )
        measured_model_cost = float(prefix["cost_usd"]) + sum(costs)
        values.append(
            {
                "schema_version": DATASET_SCHEMA_VERSION,
                "task_id": task_id,
                "task_group": group[0].get("task_group", task_id),
                "checkpoint_id": checkpoint_id,
                "checkpoint_fingerprint": fingerprint,
                "experiment_identity": experiment_identity,
                "checkpoint_position": group[0]["checkpoint_position"],
                "checkpoint_metadata": {
                    "path": group[0]["checkpoint_path"],
                    **group[0]["checkpoint_metadata"],
                    "shared_prefix": prefix,
                },
                "model": group[0]["model"],
                "sampling_config": group[0]["sampling_config"],
                "remaining_budget": group[0]["budget_config"],
                "expected_continuations": len(group),
                "valid_continuations": len(valid),
                "successful_continuations": sum(reward > 0 for reward in rewards),
                "infrastructure_failures": infrastructure_failures,
                "infrastructure_failure_attempts": infrastructure_failure_attempts,
                "budget_truncated_continuations": sum(
                    bool(record.get("budget_truncated")) for record in valid
                ),
                "natural_terminal_successes": sum(
                    record.get("outcome") == "natural_terminal_success"
                    for record in valid
                ),
                "budget_truncated_patch_successes": sum(
                    record.get("outcome") == "budget_truncated_patch_success"
                    for record in valid
                ),
                "genuine_task_failures": sum(
                    record.get("outcome") == "task_failure" for record in valid
                ),
                "budget_truncated_task_failures": sum(
                    record.get("outcome") == "budget_truncated_task_failure"
                    for record in valid
                ),
                "value_target": {
                    "event": "pristine_regrade_reward == 1.0",
                    "conditioning": "fixed checkpoint, model, sampling, and remaining budget",
                },
                "empirical_continuation_value": (
                    statistics.fmean(rewards) if rewards else None
                ),
                "uncertainty": _confidence_interval(rewards) if rewards else None,
                "suffix_cost_usd": (
                    {
                        "min": min(costs),
                        "mean": statistics.fmean(costs),
                        "median": statistics.median(costs),
                        "max": max(costs),
                        "sum": sum(costs),
                    }
                    if costs
                    else None
                ),
                "cost_accounting": {
                    "shared_prefix_cost_usd": prefix["cost_usd"],
                    "incremental_continuation_cost_usd": sum(costs),
                    "checkpoint_restore_overhead_cost_usd": (
                        sum(known_overheads) if fully_accounted else None
                    ),
                    "measured_model_cost_usd": measured_model_cost,
                    "unaccounted_attempts": infrastructure_failure_attempts,
                    "total_checkpoint_experiment_cost_usd": (
                        measured_model_cost + sum(known_overheads)
                        if fully_accounted
                        else None
                    ),
                    "fully_accounted": fully_accounted,
                },
                "continuation_records": [
                    {
                        "branch_id": record["branch_id"],
                        "status": record["status"],
                        "outcome": record.get("outcome"),
                        "failure_stage": record.get("failure_stage"),
                        "recoverable": record.get("recoverable"),
                        "record_path": record.get("run_record_path"),
                    }
                    for record in group
                ],
            }
        )
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect counterfactual continuations from existing checkpoints."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.dry_run:
        print(
            json.dumps(
                validate_dataset_config(config, config_base=config_path.parent),
                indent=2,
            )
        )
        return
    output = collect_dataset(config, config_base=config_path.parent)
    print(f"Dataset created: {output}")


if __name__ == "__main__":
    main()
