from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptive_rollout.budget_estimator import (
    BudgetQuery,
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.controller import (
    AdaptiveAllocationController,
    ControllerCandidate,
    ControllerContext,
    FixedAllocationController,
    RemainingBudget,
)
from adaptive_rollout.dataset import checkpoint_fingerprint
from adaptive_rollout.features import extract_prefix_features
from adaptive_rollout.runner import (
    ContinuationFailure,
    _find_checkpoint,
    run_checkpoint_continuation,
    validate_sandbox_provider,
)


CONTROLLER_RUN_SCHEMA_VERSION = "are-controller-run-v0.1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _identity(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _budget(value: dict[str, Any]) -> RemainingBudget:
    return RemainingBudget(
        model_calls=int(value["model_calls"]),
        cost_usd=float(value["cost_usd"]),
        wall_seconds=float(value["wall_seconds"]),
        input_tokens=(
            int(value["input_tokens"]) if value.get("input_tokens") is not None else None
        ),
        output_tokens=(
            int(value["output_tokens"])
            if value.get("output_tokens") is not None
            else None
        ),
        max_output_tokens_per_call=(
            int(value["max_output_tokens_per_call"])
            if value.get("max_output_tokens_per_call") is not None
            else None
        ),
    )


def _remaining_after(
    budget: RemainingBudget, *, calls: int, cost: float, wall: float, tokens: dict[str, int]
) -> RemainingBudget:
    return RemainingBudget(
        model_calls=max(0, budget.model_calls - calls),
        cost_usd=max(0.0, budget.cost_usd - cost),
        wall_seconds=max(0.0, budget.wall_seconds - wall),
        input_tokens=(
            max(0, budget.input_tokens - tokens["input_tokens"])
            if budget.input_tokens is not None
            else None
        ),
        output_tokens=(
            max(0, budget.output_tokens - tokens["output_tokens"])
            if budget.output_tokens is not None
            else None
        ),
        max_output_tokens_per_call=budget.max_output_tokens_per_call,
    )


def _suffix_tokens(branch_record_path: Path, pre_calls: int) -> dict[str, int]:
    record = json.loads(branch_record_path.read_text(encoding="utf-8"))
    agent_steps = [step for step in record.get("steps", []) if step.get("source") == "agent"]
    usage = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}
    for step in agent_steps[pre_calls:]:
        step_usage = step.get("usage") or {}
        for key in usage:
            usage[key] += int(step_usage.get(key) or 0)
    return usage


@dataclass
class RuntimeCandidate:
    candidate_id: str
    task_id: str
    checkpoint_id: str
    original_path: Path
    original_manifest: dict[str, Any]
    original_fingerprint: str
    branch_count: int = 0
    continuation_count: int = 0
    rewards: list[float] = field(default_factory=list)
    latest_path: Path | None = None


@dataclass
class RuntimeAction:
    action_index: int
    candidate_id: str
    action: str
    checkpoint_path: Path
    manifest: dict[str, Any]
    fingerprint: str
    budget: RemainingBudget
    branch_id: str
    job_name: str
    experiment_identity: str
    decision_path: Path
    decision_record: dict[str, Any]
    attempts: int = 0
    retry_wall_seconds: float = 0.0


def _budget_sum(values: list[RemainingBudget]) -> RemainingBudget:
    def optional_sum(field: str) -> int | None:
        items = [getattr(value, field) for value in values]
        return sum(item for item in items if item is not None) if any(
            item is not None for item in items
        ) else None

    return RemainingBudget(
        model_calls=sum(value.model_calls for value in values),
        cost_usd=sum(value.cost_usd for value in values),
        wall_seconds=sum(value.wall_seconds for value in values),
        input_tokens=optional_sum("input_tokens"),
        output_tokens=optional_sum("output_tokens"),
        max_output_tokens_per_call=None,
    )


def _available_budget(
    remaining: RemainingBudget, reservations: list[RemainingBudget]
) -> RemainingBudget:
    reserved = _budget_sum(reservations)
    return _remaining_after(
        remaining,
        calls=reserved.model_calls,
        cost=reserved.cost_usd,
        wall=reserved.wall_seconds,
        tokens={
            "input_tokens": reserved.input_tokens or 0,
            "output_tokens": reserved.output_tokens or 0,
        },
    )


def _budget_overrun(
    reserved: RemainingBudget,
    *,
    calls: int,
    cost: float,
    wall: float,
    tokens: dict[str, int],
) -> dict[str, float | int]:
    overrun: dict[str, float | int] = {}
    for key, actual, limit in (
        ("model_calls", calls, reserved.model_calls),
        ("cost_usd", cost, reserved.cost_usd),
        ("wall_seconds", wall, reserved.wall_seconds),
        ("input_tokens", tokens["input_tokens"], reserved.input_tokens),
        ("output_tokens", tokens["output_tokens"], reserved.output_tokens),
    ):
        if limit is not None and actual > limit:
            overrun[key] = actual - limit
    return overrun


def _cleanup_alibaba_sandboxes(experiment_id: str, env: dict[str, str]) -> int:
    if not env.get("E2B_API_KEY"):
        return 0
    harbor = shutil.which("harbor")
    if harbor is None:
        return 0
    python = Path(harbor).resolve().parent / "python"
    if not python.exists():
        return 0
    script = """
from e2b import Sandbox
from e2b.sandbox.sandbox_api import SandboxQuery
import sys

paginator = Sandbox.list(query=SandboxQuery(metadata={"are_experiment_id": sys.argv[1]}))
count = 0
while True:
    rows = paginator.next_items()
    for row in rows:
        Sandbox.connect(row.sandbox_id).kill()
        count += 1
    if not paginator.has_next:
        break
print(count)
"""
    try:
        completed = subprocess.run(
            [str(python), "-c", script, experiment_id],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return -1
    return int(completed.stdout.strip() or 0)


def run_controller(config: dict[str, Any], *, config_base: Path) -> Path:
    experiment_id = str(config["experiment_id"])
    output_dir = Path(config["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (config_base / output_dir).resolve()
    final_path = output_dir / "controller_run.json"
    if final_path.exists():
        raise FileExistsError(f"Controller run already completed: {final_path}")
    swebench_root = Path(config["swebench_root"]).expanduser().resolve()
    model = str(config.get("model", "deepseek/deepseek-flash"))
    sampling = dict(config.get("sampling") or {})
    provider = str(config.get("sandbox_provider", "alibaba-e2b"))
    env = os.environ.copy()
    if not env.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not loaded")
    validate_sandbox_provider(provider, env)
    env["ARE_CONTROLLER_EXPERIMENT_ID"] = experiment_id
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )

    sources = []
    for raw in config.get("evidence_sources") or []:
        path = Path(raw["path"]).expanduser()
        if not path.is_absolute():
            path = config_base / path
        sources.append(EvidenceSource(path.resolve(), str(raw["role"])))
    estimator = SmoothedEmpiricalBudgetEstimator.from_sources(
        sources, prior_strength=float(config.get("prior_strength", 2.0))
    )
    total_budget = _budget(config["total_budget"])
    action_budget = _budget(config["action_budget"])
    output_cap = action_budget.max_output_tokens_per_call
    if output_cap is not None and (
        sampling.get("max_tokens") is None or int(sampling["max_tokens"]) > output_cap
    ):
        raise ValueError(
            "sampling.max_tokens must be set at or below max_output_tokens_per_call"
        )
    if action_budget.cost_usd > float(config.get("max_action_cost_usd", action_budget.cost_usd)):
        raise ValueError("action_budget exceeds max_action_cost_usd")
    if (
        action_budget.output_tokens is not None
        and action_budget.max_output_tokens_per_call is not None
        and action_budget.output_tokens
        < action_budget.model_calls * action_budget.max_output_tokens_per_call
    ):
        raise ValueError(
            "action_budget.output_tokens cannot safely reserve the configured per-call cap"
        )
    max_actions = int(config["max_actions"])
    if max_actions <= 0:
        raise ValueError("max_actions must be greater than zero")

    candidates: dict[str, RuntimeCandidate] = {}
    for raw in config.get("candidates") or []:
        path = Path(raw["checkpoint_path"]).expanduser()
        if not path.is_absolute():
            path = config_base / path
        path = path.resolve()
        manifest, _ = load_checkpoint(path)
        task_id = str(raw["task_id"])
        if manifest.get("task_id") != task_id:
            raise ValueError(f"Checkpoint task mismatch for {path}")
        expected_step = raw.get("expected_step")
        if expected_step is not None and manifest.get("step") != int(expected_step):
            raise ValueError(f"Checkpoint step mismatch for {path}")
        candidate_id = str(raw["candidate_id"])
        if candidate_id in candidates:
            raise ValueError(f"Duplicate candidate_id: {candidate_id}")
        candidates[candidate_id] = RuntimeCandidate(
            candidate_id=candidate_id,
            task_id=task_id,
            checkpoint_id=str(raw.get("checkpoint_id") or path.name),
            original_path=path,
            original_manifest=manifest,
            original_fingerprint=checkpoint_fingerprint(manifest),
        )
    if not candidates:
        raise ValueError("Controller requires at least one candidate")

    strategy_name = str(config.get("strategy", "adaptive"))
    strategy_config = dict(config.get("strategy_config") or {})
    if strategy_name == "adaptive":
        strategy = AdaptiveAllocationController(**strategy_config)
    elif strategy_name == "fixed":
        fixed_plan = list(config.get("fixed_plan") or [])
        for item in fixed_plan:
            if str(item.get("candidate_id")) not in candidates:
                raise ValueError(f"Unknown fixed-plan candidate: {item.get('candidate_id')}")
            if str(item.get("action", "branch")) not in {"branch", "continue"}:
                raise ValueError(f"Unsupported fixed action: {item.get('action')}")
        strategy = FixedAllocationController(plan=fixed_plan)
    else:
        raise ValueError("strategy must be 'fixed' or 'adaptive'")

    source_prefix_costs: dict[tuple[str, str], float] = {}
    for candidate in candidates.values():
        source = (candidate.task_id, str(candidate.original_manifest.get("run_id")))
        cost = float(candidate.original_manifest["agent"]["cost_usd"])
        source_prefix_costs[source] = max(source_prefix_costs.get(source, 0.0), cost)
    shared_prefix_cost = sum(source_prefix_costs.values())
    remaining = total_budget
    observations: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    failure_dir = output_dir / "failures"
    infrastructure_failures = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(failure_dir.glob("failure-*.json"))
    ]
    max_branches = int(config.get("max_branches_per_candidate", max_actions))
    max_continuations = int(config.get("max_continuations_per_candidate", max_actions))
    max_concurrent = int(config.get("max_concurrent_rollouts", 1))
    max_retries = int(config.get("max_action_retries", 1))
    if max_concurrent <= 0:
        raise ValueError("max_concurrent_rollouts must be greater than zero")
    if max_retries < 0:
        raise ValueError("max_action_retries cannot be negative")
    active: dict[concurrent.futures.Future, RuntimeAction] = {}
    reservations: dict[int, RemainingBudget] = {}
    resume_actions: list[RuntimeAction] = []
    run_started_at = _now()
    run_started = time.monotonic()
    stop_decision_record: dict[str, Any] | None = None
    cleanup = lambda: _cleanup_alibaba_sandboxes(experiment_id, env)
    cleanup_registered = provider == "alibaba-e2b" and bool(env.get("E2B_API_KEY"))
    if cleanup_registered:
        atexit.register(cleanup)

    existing_decision_paths = sorted((output_dir / "decisions").glob("decision-*.json"))
    for expected_index, decision_path in enumerate(existing_decision_paths):
        record = json.loads(decision_path.read_text(encoding="utf-8"))
        if int(record.get("decision_index", -1)) != expected_index:
            raise RuntimeError("Persisted Controller decisions are not contiguous")
        decisions.append(record)
        decision = record.get("decision") or {}
        if decision.get("action") == "stop":
            stop_decision_record = record
            continue
        if record.get("status") == "completed" and record.get("observation"):
            observations.append(record["observation"])
            continue
        if record.get("status") == "failed":
            usage = record.get("settled_usage") or {}
            remaining = _remaining_after(
                remaining,
                calls=int(usage.get("model_calls", 0)),
                cost=float(usage.get("cost_usd", 0.0)),
                wall=float(usage.get("wall_seconds", 0.0)),
                tokens={
                    "input_tokens": int(usage.get("input_tokens", 0)),
                    "output_tokens": int(usage.get("output_tokens", 0)),
                },
            )
            continue
        execution = record.get("execution")
        if not execution:
            raise RuntimeError(
                f"Cannot safely resume incomplete legacy decision: {decision_path}"
            )
        checkpoint_path = Path(execution["checkpoint_path"])
        manifest, _ = load_checkpoint(checkpoint_path)
        row = RuntimeAction(
            action_index=expected_index,
            candidate_id=str(decision["candidate_id"]),
            action=str(decision["action"]),
            checkpoint_path=checkpoint_path,
            manifest=manifest,
            fingerprint=str(execution["checkpoint_fingerprint"]),
            budget=_budget(record["reserved_budget"]),
            branch_id=str(execution["branch_id"]),
            job_name=str(execution["job_name"]),
            experiment_identity=str(execution["experiment_identity"]),
            decision_path=decision_path,
            decision_record=record,
            attempts=int(record.get("attempt", 0)),
            retry_wall_seconds=float(record.get("retry_wall_seconds", 0.0)),
        )
        if row.retry_wall_seconds:
            remaining = _remaining_after(
                remaining,
                calls=0,
                cost=0.0,
                wall=row.retry_wall_seconds,
                tokens={"input_tokens": 0, "output_tokens": 0},
            )
        reservations[expected_index] = row.budget
        resume_actions.append(row)

    for observation in sorted(
        observations,
        key=lambda row: (row.get("completed_at", ""), row["decision_index"]),
    ):
        remaining = _remaining_after(
            remaining,
            calls=int(observation["incremental_calls"]),
            cost=float(observation["incremental_cost_usd"]),
            wall=float(observation["timing"]["rollout_wall_seconds"])
            + float(observation["timing"]["regrade_wall_seconds"])
            + float(observation.get("retry_wall_seconds", 0.0)),
            tokens=observation["incremental_tokens"],
        )
        candidate = candidates[observation["candidate_id"]]
        candidate.rewards.append(float(observation["reward"]))
        if observation["action"] == "branch":
            candidate.branch_count += 1
        else:
            candidate.continuation_count += 1
        next_path = observation.get("next_checkpoint_path")
        candidate.latest_path = Path(next_path) if next_path and Path(next_path).exists() else None
    if strategy_name == "fixed":
        strategy.position = sum(
            (record.get("decision") or {}).get("action") in {"branch", "continue"}
            for record in decisions
        )

    def options() -> tuple[
        list[ControllerCandidate],
        dict[tuple[str, str], tuple[Path, dict[str, Any], str]],
    ]:
        controller_candidates: list[ControllerCandidate] = []
        option_paths: dict[tuple[str, str], tuple[Path, dict[str, Any], str]] = {}
        active_actions = list(active.values())
        for candidate in candidates.values():
            active_branches = sum(
                row.candidate_id == candidate.candidate_id and row.action == "branch"
                for row in active_actions
            )
            candidate_is_active = any(
                row.candidate_id == candidate.candidate_id for row in active_actions
            )
            option_specs: list[tuple[str, Path, dict[str, Any], str]] = []
            if candidate.branch_count + active_branches < max_branches:
                option_specs.append(
                    (
                        "branch",
                        candidate.original_path,
                        candidate.original_manifest,
                        candidate.original_fingerprint,
                    )
                )
            if (
                not candidate_is_active
                and candidate.latest_path is not None
                and candidate.continuation_count < max_continuations
                and (not candidate.rewards or candidate.rewards[-1] <= 0)
            ):
                latest_manifest, _ = load_checkpoint(candidate.latest_path)
                option_specs.append(
                    (
                        "continue",
                        candidate.latest_path,
                        latest_manifest,
                        checkpoint_fingerprint(latest_manifest),
                    )
                )
            for action, path, manifest, fingerprint in option_specs:
                budget_config = {
                    "remaining_api_calls": action_budget.model_calls,
                    "remaining_cost_usd": action_budget.cost_usd,
                    "remaining_wall_seconds": action_budget.wall_seconds,
                }
                features = extract_prefix_features(
                    path, remaining_budget=budget_config, sampling_config=sampling
                )
                estimate = estimator.estimate(
                    BudgetQuery(
                        task_id=candidate.task_id,
                        checkpoint_fingerprint=fingerprint,
                        model=model,
                        sampling_config=sampling,
                        budget=action_budget,
                    )
                )
                controller_candidates.append(
                    ControllerCandidate(
                        candidate_id=candidate.candidate_id,
                        task_id=candidate.task_id,
                        checkpoint_fingerprint=fingerprint,
                        checkpoint_features=features,
                        estimate=estimate,
                        branch_count=candidate.branch_count,
                        continuation_count=candidate.continuation_count,
                        observed_rewards=tuple(candidate.rewards),
                        action=action,  # type: ignore[arg-type]
                        shared_prefix_cost_usd=float(
                            candidate.original_manifest["agent"]["cost_usd"]
                        ),
                    )
                )
                option_paths[(candidate.candidate_id, action)] = (
                    path,
                    manifest,
                    fingerprint,
                )
        return controller_candidates, option_paths

    def execute(row: RuntimeAction) -> tuple[dict[str, Any], Path, Path, str, str]:
        started_at = _now()
        summary, rollout_job, regrade_job = run_checkpoint_continuation(
            task_id=candidates[row.candidate_id].task_id,
            model=model,
            job_name=(row.job_name if row.attempts == 1 else f"{row.job_name}-try-{row.attempts}"),
            branch_id=row.branch_id,
            checkpoint_path=row.checkpoint_path,
            checkpoint_step=int(row.manifest["step"]),
            checkpoint_manifest=row.manifest,
            swebench_root=swebench_root,
            out_root=output_dir / "runs",
            run_root=output_dir / "runs" / row.job_name,
            env=env,
            agent_env=["DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}"],
            sampling_config=sampling,
            budget_config={
                "remaining_api_calls": row.budget.model_calls,
                "remaining_cost_usd": row.budget.cost_usd,
                "remaining_wall_seconds": row.budget.wall_seconds,
            },
            continuation_state_path=output_dir / "states" / f"{row.branch_id}.json",
            experiment_identity=row.experiment_identity,
            checkpoint_fingerprint=row.fingerprint,
            sandbox_provider=provider,
        )
        return summary, rollout_job, regrade_job, started_at, _now()

    def submit(
        executor: concurrent.futures.ThreadPoolExecutor, row: RuntimeAction
    ) -> None:
        row.attempts += 1
        row.decision_record.update(
            {
                "status": "running",
                "attempt": row.attempts,
                "started_at": _now(),
            }
        )
        _write_json(row.decision_path, row.decision_record)
        active[executor.submit(execute, row)] = row

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        for row in resume_actions:
            submit(executor, row)
        while True:
            scheduled = False
            while (
                stop_decision_record is None
                and len(active) < max_concurrent
                and len(decisions) < max_actions
            ):
                available = _available_budget(remaining, list(reservations.values()))
                if (
                    action_budget.model_calls > available.model_calls
                    or action_budget.cost_usd > available.cost_usd
                    or action_budget.wall_seconds > available.wall_seconds
                    or (
                        action_budget.input_tokens is not None
                        and available.input_tokens is not None
                        and action_budget.input_tokens > available.input_tokens
                    )
                    or (
                        action_budget.output_tokens is not None
                        and available.output_tokens is not None
                        and action_budget.output_tokens > available.output_tokens
                    )
                ):
                    break
                controller_candidates, option_paths = options()
                # A Fixed CONTINUE may depend on an in-flight BRANCH. It must wait
                # for that checkpoint rather than observing or inventing future state.
                if strategy_name == "fixed" and active:
                    next_item = strategy.plan[strategy.position] if strategy.position < len(strategy.plan) else None
                    if next_item is not None and not any(
                        row.candidate_id == str(next_item["candidate_id"])
                        and row.action == str(next_item.get("action", "branch"))
                        for row in controller_candidates
                    ):
                        break
                context = ControllerContext(
                    candidates=tuple(controller_candidates),
                    remaining_budget=available,
                    action_budget=action_budget,
                    completed_actions=len(observations),
                    in_flight_actions=len(active),
                    max_actions=max_actions,
                    verified_rewards=tuple(
                        reward
                        for candidate in candidates.values()
                        for reward in candidate.rewards
                    ),
                )
                decision = strategy.decide(context)
                if decision.action == "stop" and active:
                    break
                action_index = len(decisions)
                decision_record = {
                    "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
                    "decision_index": action_index,
                    "decided_at": _now(),
                    "status": "completed" if decision.action == "stop" else "pending",
                    "decision": decision.to_dict(),
                    "remaining_budget_before": asdict(remaining),
                    "reserved_budget_before": asdict(
                        _budget_sum(list(reservations.values()))
                    ),
                    "available_budget_before": asdict(available),
                    "running_actions_before": sorted(
                        row.action_index for row in active.values()
                    ),
                    "observed_rewards_before": {
                        key: list(value.rewards) for key, value in candidates.items()
                    },
                }
                decision_path = output_dir / "decisions" / f"decision-{action_index:03d}.json"
                _write_json(decision_path, decision_record)
                decisions.append(decision_record)
                if decision.action == "stop":
                    stop_decision_record = decision_record
                    break
                assert decision.candidate_id is not None and decision.budget is not None
                checkpoint_path, manifest, fingerprint = option_paths[
                    (decision.candidate_id, decision.action)
                ]
                branch_id = f"action-{action_index:03d}"
                job_name = (
                    f"{_safe(experiment_id)}-{_safe(decision.candidate_id)}-{action_index:03d}"
                )
                row = RuntimeAction(
                    action_index=action_index,
                    candidate_id=decision.candidate_id,
                    action=decision.action,
                    checkpoint_path=checkpoint_path,
                    manifest=manifest,
                    fingerprint=fingerprint,
                    budget=decision.budget,
                    branch_id=branch_id,
                    job_name=job_name,
                    experiment_identity=_identity(
                        {
                            "experiment_id": experiment_id,
                            "decision_index": action_index,
                            "action": decision.action,
                            "checkpoint_fingerprint": fingerprint,
                            "model": model,
                            "sampling": sampling,
                            "budget": asdict(decision.budget),
                        }
                    ),
                    decision_path=decision_path,
                    decision_record=decision_record,
                )
                reservations[action_index] = decision.budget
                decision_record["reserved_budget"] = asdict(decision.budget)
                decision_record["execution"] = {
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_fingerprint": fingerprint,
                    "branch_id": branch_id,
                    "job_name": job_name,
                    "experiment_identity": row.experiment_identity,
                }
                submit(executor, row)
                scheduled = True
            if stop_decision_record is not None and not active:
                break
            if not active:
                if len(decisions) >= max_actions:
                    break
                if not scheduled:
                    # No in-flight dependency can change the legal options or budget.
                    controller_candidates, _ = options()
                    available = _available_budget(remaining, [])
                    context = ControllerContext(
                        candidates=tuple(controller_candidates),
                        remaining_budget=available,
                        action_budget=action_budget,
                        completed_actions=len(observations),
                        max_actions=max_actions,
                        verified_rewards=tuple(
                            reward
                            for candidate in candidates.values()
                            for reward in candidate.rewards
                        ),
                    )
                    decision = strategy.decide(context)
                    action_index = len(decisions)
                    decision_record = {
                        "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
                        "decision_index": action_index,
                        "decided_at": _now(),
                        "status": "completed",
                        "decision": decision.to_dict(),
                        "remaining_budget_before": asdict(remaining),
                        "reserved_budget_before": asdict(_budget_sum([])),
                        "available_budget_before": asdict(available),
                        "running_actions_before": [],
                        "observed_rewards_before": {
                            key: list(value.rewards) for key, value in candidates.items()
                        },
                    }
                    path = output_dir / "decisions" / f"decision-{action_index:03d}.json"
                    _write_json(path, decision_record)
                    decisions.append(decision_record)
                    if decision.action != "stop":
                        raise RuntimeError("scheduler could not launch a selected action")
                    stop_decision_record = decision_record
                    break
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in sorted(done, key=lambda item: active[item].action_index):
                row = active.pop(future)
                try:
                    summary, rollout_job, regrade_job, started_at, completed_at = future.result()
                except ContinuationFailure as exc:
                    failure = {
                        "decision_index": row.action_index,
                        "attempt": row.attempts,
                        "failed_at": _now(),
                        "stage": exc.stage,
                        "recoverable": exc.recoverable,
                        "message": str(exc),
                        "partial": exc.partial,
                    }
                    infrastructure_failures.append(failure)
                    _write_json(
                        failure_dir / f"failure-{len(infrastructure_failures) - 1:03d}.json",
                        failure,
                    )
                    row.decision_record.setdefault("failures", []).append(failure)
                    if exc.recoverable and row.attempts <= max_retries:
                        retry_wall = (
                            float(exc.partial.get("regrade_wall_seconds", 0.0))
                            if exc.partial.get("rollout_complete")
                            else float(exc.partial.get("rollout_wall_seconds", 0.0))
                            + float(exc.partial.get("regrade_wall_seconds", 0.0))
                        )
                        row.retry_wall_seconds += retry_wall
                        remaining = _remaining_after(
                            remaining,
                            calls=0,
                            cost=0.0,
                            wall=retry_wall,
                            tokens={"input_tokens": 0, "output_tokens": 0},
                        )
                        row.decision_record["status"] = "pending"
                        row.decision_record["retry_reason"] = exc.stage
                        row.decision_record["retry_wall_seconds"] = row.retry_wall_seconds
                        row.decision_record["remaining_budget_after_retry"] = asdict(
                            remaining
                        )
                        _write_json(row.decision_path, row.decision_record)
                        submit(executor, row)
                        continue
                    reservations.pop(row.action_index, None)
                    partial = exc.partial
                    consumed_model_budget = bool(
                        partial.get("rollout_complete")
                        or partial.get("incremental_calls")
                        or partial.get("incremental_cost")
                    )
                    partial_tokens = {
                        "input_tokens": (
                            row.budget.input_tokens
                            if consumed_model_budget and row.budget.input_tokens is not None
                            else 0
                        ),
                        "output_tokens": (
                            row.budget.output_tokens
                            if consumed_model_budget and row.budget.output_tokens is not None
                            else 0
                        ),
                    }
                    partial_wall = float(partial.get("rollout_wall_seconds", 0.0)) + float(
                        partial.get("regrade_wall_seconds", 0.0)
                    )
                    remaining = _remaining_after(
                        remaining,
                        calls=int(partial.get("incremental_calls", 0)),
                        cost=float(partial.get("incremental_cost", 0.0)),
                        wall=partial_wall,
                        tokens=partial_tokens,
                    )
                    row.decision_record.update(
                        {
                            "status": "failed",
                            "completed_at": _now(),
                            "settled_usage": {
                                "model_calls": int(partial.get("incremental_calls", 0)),
                                "cost_usd": float(partial.get("incremental_cost", 0.0)),
                                "wall_seconds": partial_wall + row.retry_wall_seconds,
                                "input_tokens": partial_tokens["input_tokens"],
                                "output_tokens": partial_tokens["output_tokens"],
                                "token_accounting": (
                                    "conservative_reservation"
                                    if consumed_model_budget
                                    else "no_model_usage_observed"
                                ),
                            },
                            "remaining_budget_after": asdict(remaining),
                        }
                    )
                    _write_json(row.decision_path, row.decision_record)
                    continue
                reservations.pop(row.action_index, None)
                tokens = _suffix_tokens(
                    Path(summary["branch_record_path"]),
                    int(row.manifest["agent"]["api_calls"]),
                )
                action_wall = float(summary["timing"]["rollout_wall_seconds"]) + float(
                    summary["timing"]["regrade_wall_seconds"]
                )
                remaining = _remaining_after(
                    remaining,
                    calls=int(summary["incremental_calls"]),
                    cost=float(summary["incremental_cost"]),
                    wall=action_wall,
                    tokens=tokens,
                )
                candidate = candidates[row.candidate_id]
                reward = float(summary["regrade_reward"])
                candidate.rewards.append(reward)
                if row.action == "branch":
                    candidate.branch_count += 1
                else:
                    candidate.continuation_count += 1
                try:
                    candidate.latest_path = _find_checkpoint(
                        rollout_job, int(summary["final_api_calls"])
                    )
                except RuntimeError:
                    candidate.latest_path = None
                observation = {
                    "decision_index": row.action_index,
                    "candidate_id": candidate.candidate_id,
                    "action": row.action,
                    "checkpoint_path": str(row.checkpoint_path),
                    "checkpoint_fingerprint": row.fingerprint,
                    "budget": asdict(row.budget),
                    "reservation_overrun": _budget_overrun(
                        row.budget,
                        calls=int(summary["incremental_calls"]),
                        cost=float(summary["incremental_cost"]),
                        wall=action_wall + row.retry_wall_seconds,
                        tokens=tokens,
                    ),
                    "reward": reward,
                    "incremental_calls": summary["incremental_calls"],
                    "incremental_tokens": tokens,
                    "incremental_cost_usd": summary["incremental_cost"],
                    "termination_reason": summary["termination_reason"],
                    "patch_sha256": summary["patch_sha256"],
                    "first_effective_modification": summary["first_effective_modification"],
                    "timing": summary["timing"],
                    "retry_wall_seconds": row.retry_wall_seconds,
                    "scheduled_at": row.decision_record["decided_at"],
                    "started_at": started_at,
                    "completed_at": completed_at,
                    "rollout_job": str(rollout_job),
                    "regrade_job": str(regrade_job),
                    "next_checkpoint_path": (
                        str(candidate.latest_path) if candidate.latest_path is not None else None
                    ),
                    "remaining_budget_after": asdict(remaining),
                }
                observations.append(observation)
                row.decision_record.update(
                    {"status": "completed", "completed_at": completed_at, "observation": observation}
                )
                _write_json(row.decision_path, row.decision_record)

    cleaned_sandboxes = cleanup() if cleanup_registered else 0
    if cleanup_registered:
        atexit.unregister(cleanup)
    result = {
        "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "strategy": strategy_name,
        "model": model,
        "sampling_config": sampling,
        "estimator": estimator.to_dict(),
        "initial_total_budget": asdict(total_budget),
        "remaining_budget": asdict(remaining),
        "reserved_budget": asdict(_budget_sum(list(reservations.values()))),
        "max_concurrent_rollouts": max_concurrent,
        "max_action_retries": max_retries,
        "cleanup": {
            "run_scoped_metadata": provider == "alibaba-e2b",
            "residual_sandboxes_terminated": cleaned_sandboxes,
        },
        "budget_reservation_policy": {
            "calls_cost_wall": "full action budget reserved before launch",
            "tokens": (
                "reserved when action_budget specifies token limits; otherwise measured "
                "and settled at completion with in-flight overshoot risk"
            ),
            "api_cost_risk": "provider request limits are soft and may overshoot by one request",
        },
        "shared_prefix_cost_usd": shared_prefix_cost,
        "incremental_model_cost_usd": sum(
            float(row["incremental_cost_usd"]) for row in observations
        )
        + sum(
            float((row.get("settled_usage") or {}).get("cost_usd", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "budget_matched_model_cost_usd": shared_prefix_cost
        + sum(float(row["incremental_cost_usd"]) for row in observations)
        + sum(
            float((row.get("settled_usage") or {}).get("cost_usd", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "observations": observations,
        "decisions": decisions,
        "infrastructure_failures": infrastructure_failures,
        "failed_attempt_wall_seconds": sum(
            float(row["partial"].get("regrade_wall_seconds", 0.0))
            + (
                0.0
                if row["partial"].get("rollout_complete")
                else float(row["partial"].get("rollout_wall_seconds", 0.0))
            )
            for row in infrastructure_failures
        ),
        "completed_actions": len(observations),
        "failed_actions": sum(row.get("status") == "failed" for row in decisions),
        "run_started_at": run_started_at,
        "run_completed_at": _now(),
        "wall_clock_seconds": time.monotonic() - run_started,
        "cumulative_action_wall_seconds": sum(
            float(row["timing"]["rollout_wall_seconds"])
            + float(row["timing"]["regrade_wall_seconds"])
            + float(row.get("retry_wall_seconds", 0.0))
            for row in observations
        )
        + sum(
            float((row.get("settled_usage") or {}).get("wall_seconds", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "created_at": _now(),
    }
    _write_json(final_path, result)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = run_controller(config, config_base=config_path.parent)
    print(f"Controller run completed: {output}")


if __name__ == "__main__":
    main()
