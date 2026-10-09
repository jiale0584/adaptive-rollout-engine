from __future__ import annotations

import argparse
import hashlib
import json
import os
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
        strategy = FixedAllocationController(plan=list(config.get("fixed_plan") or []))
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

    for action_index in range(max_actions + 1):
        controller_candidates = []
        option_paths: dict[tuple[str, str], tuple[Path, dict[str, Any], str]] = {}
        for candidate in candidates.values():
            option_specs = []
            if candidate.branch_count < max_branches:
                option_specs.append(("branch", candidate.original_path, candidate.original_manifest, candidate.original_fingerprint))
            if (
                candidate.latest_path is not None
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
                        action=action,
                        shared_prefix_cost_usd=float(
                            candidate.original_manifest["agent"]["cost_usd"]
                        ),
                    )
                )
                option_paths[(candidate.candidate_id, action)] = (path, manifest, fingerprint)

        context = ControllerContext(
            candidates=tuple(controller_candidates),
            remaining_budget=remaining,
            action_budget=action_budget,
            completed_actions=len(observations),
            max_actions=max_actions,
            verified_rewards=tuple(
                reward for candidate in candidates.values() for reward in candidate.rewards
            ),
        )
        decision = strategy.decide(context)
        decision_record = {
            "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
            "decision_index": action_index,
            "decided_at": _now(),
            "status": "selected" if decision.action != "stop" else "completed",
            "decision": decision.to_dict(),
            "remaining_budget_before": asdict(remaining),
            "observed_rewards_before": {
                key: list(value.rewards) for key, value in candidates.items()
            },
        }
        decision_path = output_dir / "decisions" / f"decision-{action_index:03d}.json"
        _write_json(decision_path, decision_record)
        decisions.append(decision_record)
        if decision.action == "stop":
            break
        assert decision.candidate_id is not None and decision.budget is not None
        candidate = candidates[decision.candidate_id]
        checkpoint_path, manifest, fingerprint = option_paths[
            (decision.candidate_id, decision.action)
        ]
        branch_id = f"action-{action_index:03d}"
        job_name = f"{_safe(experiment_id)}-{_safe(candidate.candidate_id)}-{action_index:03d}"
        experiment_identity = _identity(
            {
                "experiment_id": experiment_id,
                "decision_index": action_index,
                "action": decision.action,
                "checkpoint_fingerprint": fingerprint,
                "model": model,
                "sampling": sampling,
                "budget": asdict(decision.budget),
            }
        )
        try:
            summary, rollout_job, regrade_job = run_checkpoint_continuation(
                task_id=candidate.task_id,
                model=model,
                job_name=job_name,
                branch_id=branch_id,
                checkpoint_path=checkpoint_path,
                checkpoint_step=int(manifest["step"]),
                checkpoint_manifest=manifest,
                swebench_root=swebench_root,
                out_root=output_dir / "runs",
                run_root=output_dir / "runs" / job_name,
                env=env,
                agent_env=["DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}"],
                sampling_config=sampling,
                budget_config={
                    "remaining_api_calls": decision.budget.model_calls,
                    "remaining_cost_usd": decision.budget.cost_usd,
                    "remaining_wall_seconds": decision.budget.wall_seconds,
                },
                continuation_state_path=output_dir
                / "states"
                / f"action-{action_index:03d}.json",
                experiment_identity=experiment_identity,
                checkpoint_fingerprint=fingerprint,
                sandbox_provider=provider,
            )
        except ContinuationFailure as exc:
            failure = {
                "decision_index": action_index,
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
            decision_record.update(
                {
                    "status": "infrastructure_failure",
                    "failure": failure,
                }
            )
            _write_json(decision_path, decision_record)
            raise
        tokens = _suffix_tokens(
            Path(summary["branch_record_path"]), int(manifest["agent"]["api_calls"])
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
        reward = float(summary["regrade_reward"])
        candidate.rewards.append(reward)
        if decision.action == "branch":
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
            "decision_index": action_index,
            "candidate_id": candidate.candidate_id,
            "action": decision.action,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_fingerprint": fingerprint,
            "budget": asdict(decision.budget),
            "reward": reward,
            "incremental_calls": summary["incremental_calls"],
            "incremental_tokens": tokens,
            "incremental_cost_usd": summary["incremental_cost"],
            "termination_reason": summary["termination_reason"],
            "patch_sha256": summary["patch_sha256"],
            "first_effective_modification": summary["first_effective_modification"],
            "timing": summary["timing"],
            "rollout_job": str(rollout_job),
            "regrade_job": str(regrade_job),
            "next_checkpoint_path": str(candidate.latest_path)
            if candidate.latest_path is not None
            else None,
            "remaining_budget_after": asdict(remaining),
        }
        observations.append(observation)
        decision_record.update({"status": "completed", "observation": observation})
        _write_json(decision_path, decision_record)

    result = {
        "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "strategy": strategy_name,
        "model": model,
        "sampling_config": sampling,
        "estimator": estimator.to_dict(),
        "initial_total_budget": asdict(total_budget),
        "remaining_budget": asdict(remaining),
        "shared_prefix_cost_usd": shared_prefix_cost,
        "incremental_model_cost_usd": sum(
            float(row["incremental_cost_usd"]) for row in observations
        ),
        "budget_matched_model_cost_usd": shared_prefix_cost
        + sum(float(row["incremental_cost_usd"]) for row in observations),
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
