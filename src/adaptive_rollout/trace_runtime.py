from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from adaptive_rollout.budget_estimator import BudgetQuery, EvidenceSource, SmoothedEmpiricalBudgetEstimator
from adaptive_rollout.contrastive import (
    AllocationBudget,
    ContrastiveGroup,
    IncrementalActionCost,
    allocate_contrastive_budget,
    allocate_trace_two_stage,
)
from adaptive_rollout.controller import RemainingBudget
from adaptive_rollout.dataset import checkpoint_fingerprint
from adaptive_rollout.runner import extract_root_prefix_checkpoints
from adaptive_rollout.rl_metrics import compute_rl_oriented_metrics


StageRunner = Callable[[dict[str, Any], Path], Path]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _budget(value: dict[str, Any]) -> RemainingBudget:
    return RemainingBudget(
        model_calls=int(value["model_calls"]),
        cost_usd=float(value["cost_usd"]),
        wall_seconds=float(value["wall_seconds"]),
        input_tokens=int(value["input_tokens"]) if value.get("input_tokens") is not None else None,
        output_tokens=int(value["output_tokens"]) if value.get("output_tokens") is not None else None,
        max_output_tokens_per_call=(
            int(value["max_output_tokens_per_call"])
            if value.get("max_output_tokens_per_call") is not None
            else None
        ),
    )


def _scaled_budget(value: dict[str, Any], count: int) -> dict[str, Any]:
    result = {
        key: (raw * count if key != "max_output_tokens_per_call" else raw)
        for key, raw in value.items()
    }
    result["model_calls"] = int(result["model_calls"])
    for key in ("input_tokens", "output_tokens"):
        if result.get(key) is not None:
            result[key] = int(result[key])
    return result


def _action_cost(
    budget: RemainingBudget,
    expected_cost: float | None = None,
    *,
    cost_model: dict[str, Any] | None = None,
    restored_checkpoint: bool = False,
) -> IncrementalActionCost:
    if cost_model is None:
        return IncrementalActionCost(
            model_calls=budget.model_calls,
            model_cost_usd=budget.cost_usd if expected_cost is None else expected_cost,
            input_tokens=budget.input_tokens or 0,
            output_tokens=budget.output_tokens or 0,
            sandbox_seconds=budget.wall_seconds,
        )
    return IncrementalActionCost(
        model_calls=budget.model_calls,
        model_cost_usd=budget.cost_usd if expected_cost is None else expected_cost,
        input_tokens=budget.input_tokens or 0,
        output_tokens=budget.output_tokens or 0,
        checkpoint_creation_seconds=(
            float(cost_model.get("checkpoint_creation_seconds", 0.0))
            if restored_checkpoint
            else 0.0
        ),
        checkpoint_restore_seconds=(
            float(cost_model.get("checkpoint_restore_seconds", 0.0))
            if restored_checkpoint
            else 0.0
        ),
        sandbox_seconds=float(cost_model.get("sandbox_seconds", budget.wall_seconds)),
        verifier_regrade_seconds=float(
            cost_model.get("verifier_regrade_seconds", 0.0)
        ),
    )


def _stage_config(
    config: dict[str, Any],
    *,
    experiment_id: str,
    output_dir: Path,
    strategy: str,
    action_budget: dict[str, Any],
    action_count: int,
) -> dict[str, Any]:
    copied = {
        key: config[key]
        for key in (
            "swebench_root",
            "model",
            "sampling",
            "sandbox_provider",
            "max_concurrent_rollouts",
            "max_action_retries",
            "post_rollout_wall_reserve_seconds",
            "max_action_cost_usd",
            "sandbox_price_cny_per_hour",
            "experiment_seed",
            "replicate",
        )
        if key in config
    }
    return {
        **copied,
        "_trace_stage_child": True,
        "experiment_id": experiment_id,
        "output_dir": str(output_dir),
        "strategy": strategy,
        "action_budget": action_budget,
        "total_budget": _scaled_budget(action_budget, action_count),
        "max_actions": action_count,
    }


def _load_estimator(config: dict[str, Any], config_base: Path):
    sources = []
    for raw in config.get("evidence_sources") or []:
        path = Path(raw["path"]).expanduser()
        if not path.is_absolute():
            path = (config_base / path).resolve()
        sources.append(EvidenceSource(path, str(raw["role"]), raw.get("continuations_sha256")))
    if not sources:
        return None
    allowlist = config.get("estimator_task_allowlist")
    return SmoothedEmpiricalBudgetEstimator.from_sources(
        sources,
        prior_strength=float(config.get("prior_strength", 2.0)),
        allowed_task_ids=set(allowlist) if allowlist is not None else None,
    )


def run_trace_two_stage(
    config: dict[str, Any], *, config_base: Path, stage_runner: StageRunner
) -> Path:
    """Execute TRACE's Root barrier and root-local prefix expansion online."""
    run_started = time.monotonic()
    run_started_at = datetime.now(timezone.utc).isoformat()
    experiment_id = str(config["experiment_id"])
    output_dir = Path(config["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (config_base / output_dir).resolve()
    final_path = output_dir / "controller_run.json"
    if final_path.exists():
        raise FileExistsError(f"Controller run already completed: {final_path}")

    settings = dict(config.get("trace_two_stage") or {})
    root_budget_count = int(settings["root_budget"])
    expansion_factor = int(settings["expansion_factor"])
    if root_budget_count < 2 or expansion_factor < 0:
        raise ValueError("TRACE two-stage requires root_budget >= 2 and expansion_factor >= 0")
    raw_roots = list(config.get("root_tasks") or [])
    if not raw_roots:
        raise ValueError("TRACE two-stage requires root_tasks")
    root_action_budget_raw = dict(config.get("root_action_budget") or config["action_budget"])
    prefix_action_budget_raw = dict(config.get("prefix_action_budget") or config["action_budget"])
    root_action_budget = _budget(root_action_budget_raw)
    prefix_action_budget = _budget(prefix_action_budget_raw)
    planned_actions = root_budget_count * (expansion_factor + 1)
    if planned_actions > int(config["max_actions"]):
        raise ValueError("TRACE two-stage plan exceeds max_actions")
    total_budget = _budget(config["total_budget"])
    estimator = _load_estimator(config, config_base)
    if config.get("formal_protocol"):
        raw_sources = config.get("evidence_sources") or []
        if not config.get("estimator_task_allowlist"):
            raise ValueError("Formal TRACE runs require estimator_task_allowlist")
        if not raw_sources or any(not row.get("continuations_sha256") for row in raw_sources):
            raise ValueError("Formal TRACE runs require hash-pinned evidence sources")
        if estimator is None:
            raise ValueError("Formal TRACE runs require estimator evidence")
        expected_probability = float(estimator.constant.probability)
        if any(
            abs(float(row["success_probability"]) - expected_probability) > 1e-12
            for row in raw_roots
        ):
            raise ValueError(
                "Configured root probability differs from hash-pinned development evidence"
            )
    cost_model = (
        dict(config.get("contrastive_cost_model") or {})
        if config["strategy"] == "cost_aware_contrastive"
        else None
    )
    for field in ("model_calls", "cost_usd", "wall_seconds", "input_tokens", "output_tokens"):
        total_limit = getattr(total_budget, field)
        root_value = getattr(root_action_budget, field)
        prefix_value = getattr(prefix_action_budget, field)
        if total_limit is None or root_value is None or prefix_value is None:
            continue
        worst_stage_two = max(root_value, prefix_value)
        required = root_budget_count * root_value + root_budget_count * expansion_factor * worst_stage_two
        if required > total_limit + (1e-12 if field == "cost_usd" else 0):
            raise ValueError(f"TRACE two-stage worst-case {field} exceeds total_budget")

    def run_stage(stage_config: dict[str, Any]) -> Path:
        completed = Path(stage_config["output_dir"]) / "controller_run.json"
        return completed if completed.exists() else stage_runner(stage_config, config_base)

    root_groups = tuple(
        ContrastiveGroup(
            group_id=str(row["candidate_id"]),
            stage="root",
            success_probability=float(row["success_probability"]),
            observed_rewards=(),
            action_cost=_action_cost(root_action_budget, cost_model=cost_model),
            max_additional_rollouts=int(row.get("max_root_rollouts", root_budget_count)),
        )
        for row in raw_roots
    )
    initial = allocate_trace_two_stage(
        root_groups,
        root_budget=root_budget_count,
        expansion_factor=0,
        prefix_groups_by_root={},
        exact_enumeration_limit=int(settings.get("exact_enumeration_limit", 250_000)),
    )
    root_plan = [
        {"candidate_id": group_id, "action": "root"}
        for group_id, count in initial.root.counts.items()
        for _ in range(count)
    ]
    state: dict[str, Any] = {
        "schema_version": "are-trace-two-stage-state-v0.1",
        "phase": "root_planned",
        "strategy": config["strategy"],
        "root_allocation": asdict(initial.root),
        "root_plan": root_plan,
    }
    state_path = output_dir / "trace_two_stage_state.json"
    _write_json(state_path, state)

    root_config = _stage_config(
        config,
        experiment_id=f"{experiment_id}-root",
        output_dir=output_dir / "root-stage",
        strategy="root",
        action_budget=root_action_budget_raw,
        action_count=len(root_plan),
    )
    root_config.update(
        {
            "root_tasks": raw_roots,
            "root_plan": root_plan,
            "max_root_rollouts_per_task": root_budget_count,
            "root_checkpoint_every": int(settings.get("checkpoint_every", 1)),
        }
    )
    root_path = run_stage(root_config)
    root_result = json.loads(root_path.read_text())
    if root_result["completed_actions"] != len(root_plan) or root_result["failed_actions"]:
        raise RuntimeError("TRACE root stage did not complete its committed allocation")

    extracted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for observation in root_result["observations"]:
        root_action_id = f"root-action-{int(observation['decision_index']):03d}"
        legal, invalid = extract_root_prefix_checkpoints(
            Path(observation["rollout_job"]),
            task_id=str(observation["task_id"]),
            root_action_id=root_action_id,
            final_api_calls=int(observation["incremental_calls"]),
            destination_root=output_dir / "extracted-prefixes",
        )
        for row in legal:
            row.update(
                {
                    "root_candidate_id": observation["candidate_id"],
                    "task_id": observation["task_id"],
                    "source_root_decision_index": observation["decision_index"],
                    "factual_terminal_reward": float(observation["reward"]),
                    "factual_reward_provenance": "root_terminal_factual_suffix",
                }
            )
        extracted.extend(legal)
        rejected.extend({**row, "root_action_id": root_action_id} for row in invalid)

    default_probability = settings.get("prefix_success_probability")
    prefix_groups_by_root: dict[str, tuple[ContrastiveGroup, ...]] = {}
    prefix_estimates: dict[str, dict[str, Any]] = {}
    for root_id in initial.root.counts:
        groups = []
        for occurrence in (row for row in extracted if row["root_candidate_id"] == root_id):
            manifest = json.loads((Path(occurrence["path"]) / "manifest.json").read_text())
            fingerprint = checkpoint_fingerprint(manifest)
            if estimator is not None:
                estimate = estimator.estimate(
                    BudgetQuery(
                        task_id=occurrence["task_id"],
                        checkpoint_fingerprint=fingerprint,
                        model=str(config.get("model", "deepseek/deepseek-flash")),
                        sampling_config=dict(config.get("sampling") or {}),
                        budget=prefix_action_budget,
                    )
                )
                probability = estimate.success_probability
                expected_cost = estimate.expected_incremental_cost_usd
                source = estimate.source
            elif default_probability is not None:
                probability = float(default_probability)
                expected_cost = prefix_action_budget.cost_usd
                source = "configured_prefix_predictor"
            else:
                raise ValueError("TRACE dynamic prefixes require evidence_sources or prefix_success_probability")
            group_id = occurrence["prefix_occurrence_id"]
            prefix_estimates[group_id] = {
                "success_probability": probability,
                "expected_incremental_cost_usd": expected_cost,
                "source": source,
            }
            groups.append(
                ContrastiveGroup(
                    group_id=group_id,
                    stage="prefix",
                    success_probability=probability,
                    observed_rewards=(occurrence["factual_terminal_reward"],),
                    action_cost=_action_cost(
                        prefix_action_budget,
                        expected_cost,
                        cost_model=cost_model,
                        restored_checkpoint=True,
                    ),
                )
            )
        prefix_groups_by_root[root_id] = tuple(groups)

    allocation = allocate_trace_two_stage(
        root_groups,
        root_budget=root_budget_count,
        expansion_factor=expansion_factor,
        prefix_groups_by_root=prefix_groups_by_root,
        exact_enumeration_limit=int(settings.get("exact_enumeration_limit", 250_000)),
    )
    if config["strategy"] == "cost_aware_contrastive":
        for root_id, groups in prefix_groups_by_root.items():
            local_actions = allocation.root.counts.get(root_id, 0) * expansion_factor
            if not groups or not local_actions:
                continue
            allocation.prefixes_by_root[root_id] = allocate_contrastive_budget(
                groups,
                AllocationBudget(
                    actions=local_actions,
                    model_calls=local_actions * prefix_action_budget.model_calls,
                    model_cost_usd=local_actions * prefix_action_budget.cost_usd,
                    input_tokens=(
                        local_actions * prefix_action_budget.input_tokens
                        if prefix_action_budget.input_tokens is not None
                        else None
                    ),
                    output_tokens=(
                        local_actions * prefix_action_budget.output_tokens
                        if prefix_action_budget.output_tokens is not None
                        else None
                    ),
                    wall_seconds=local_actions * prefix_action_budget.wall_seconds,
                ),
                cost_aware=True,
                exact_enumeration_limit=int(settings.get("exact_enumeration_limit", 250_000)),
                require_full_budget=True,
            )

    by_occurrence = {row["prefix_occurrence_id"]: row for row in extracted}
    prefix_plan = []
    prefix_candidates = []
    for root_id, local in allocation.prefixes_by_root.items():
        for occurrence_id, count in local.counts.items():
            occurrence = by_occurrence[occurrence_id]
            prefix_candidates.append(
                {
                    "candidate_id": occurrence_id,
                    "task_id": occurrence["task_id"],
                    "checkpoint_path": occurrence["path"],
                    "expected_step": occurrence["step"],
                    "factual_reward": occurrence["factual_terminal_reward"],
                    "factual_reward_provenance": "root_terminal_factual_suffix",
                }
            )
            prefix_plan.extend(
                {"candidate_id": occurrence_id, "action": "branch"} for _ in range(count)
            )

    state.update(
        {
            "phase": "prefix_planned",
            "root_result_path": str(root_path),
            "extracted_prefixes": extracted,
            "rejected_prefixes": rejected,
            "allocation": asdict(allocation),
            "prefix_plan": prefix_plan,
        }
    )
    _write_json(state_path, state)

    stage_results = [("root", root_result)]
    if prefix_plan:
        prefix_config = _stage_config(
            config,
            experiment_id=f"{experiment_id}-prefix",
            output_dir=output_dir / "prefix-stage",
            strategy="fixed",
            action_budget=prefix_action_budget_raw,
            action_count=len(prefix_plan),
        )
        prefix_config.update(
            {
                "candidates": prefix_candidates,
                "fixed_plan": prefix_plan,
                "max_branches_per_candidate": len(prefix_plan),
                "max_continuations_per_candidate": 0,
                "shared_prefix_accounting": "externally_charged",
            }
        )
        prefix_path = run_stage(prefix_config)
        stage_results.append(("prefix", json.loads(prefix_path.read_text())))

    fallback_plan = [
        {"candidate_id": root_id, "action": "root"}
        for root_id, count in allocation.fallback_root_rollouts.items()
        for _ in range(count)
    ]
    if fallback_plan:
        fallback_config = _stage_config(
            config,
            experiment_id=f"{experiment_id}-fallback",
            output_dir=output_dir / "fallback-stage",
            strategy="root",
            action_budget=root_action_budget_raw,
            action_count=len(fallback_plan),
        )
        fallback_config.update(
            {
                "root_tasks": raw_roots,
                "root_plan": fallback_plan,
                "max_root_rollouts_per_task": root_budget_count * (expansion_factor + 1),
            }
        )
        fallback_path = run_stage(fallback_config)
        stage_results.append(("fallback_root", json.loads(fallback_path.read_text())))

    observations = []
    decisions = []
    tree_nodes: dict[str, dict[str, Any]] = {}
    tree_edges: list[dict[str, Any]] = []
    for row in raw_roots:
        node_id = f"root-group:{row['candidate_id']}"
        tree_nodes[node_id] = {
            "node_id": node_id,
            "kind": "root",
            "candidate_id": row["candidate_id"],
            "task_id": row["task_id"],
            "parent_node_id": None,
        }
    for occurrence in extracted:
        node_id = f"prefix:{occurrence['prefix_occurrence_id']}"
        parent_id = occurrence["root_action_id"]
        tree_nodes[node_id] = {
            "node_id": node_id,
            "kind": "checkpoint",
            "candidate_id": occurrence["prefix_occurrence_id"],
            "task_id": occurrence["task_id"],
            "parent_node_id": parent_id,
            "source_root_action_id": parent_id,
            "checkpoint_path": occurrence["path"],
            "checkpoint_fingerprint": occurrence["checkpoint_fingerprint"],
            "prefix_depth": occurrence["step"],
            "matched_terminal_factual_reward": occurrence["factual_terminal_reward"],
            "verified_endpoint_reward": None,
            "factual_reward_provenance": "root_terminal_factual_suffix",
            "consumed_model_calls": occurrence["consumed_model_calls"],
            "consumed_model_cost_usd": occurrence["consumed_model_cost_usd"],
        }
        tree_edges.append(
            {
                "parent_node_id": parent_id,
                "child_node_id": node_id,
                "action": "extract_prefix",
                "decision_index": occurrence["source_root_decision_index"],
                "contrast_group_id": node_id,
            }
        )
    for stage, result in stage_results:
        for row in result["observations"]:
            copied = {**row, "stage_decision_index": row["decision_index"], "trace_stage": stage}
            copied["decision_index"] = len(observations)
            if stage in {"root", "fallback_root"}:
                copied["contrast_group_id"] = f"root-group:{row['candidate_id']}"
                copied["contrast_reference_kind"] = "terminal_reward"
                copied["parent_node_id"] = copied["contrast_group_id"]
                copied["child_node_id"] = (
                    f"root-action-{int(row['decision_index']):03d}"
                    if stage == "root"
                    else f"fallback-root-action-{int(row['decision_index']):03d}"
                )
            else:
                copied["contrast_group_id"] = f"prefix:{row['candidate_id']}"
                copied["contrast_reference_kind"] = "root_terminal_factual_suffix"
                copied["parent_node_id"] = copied["contrast_group_id"]
                copied["child_node_id"] = f"prefix-branch-action-{copied['decision_index']:03d}"
            observations.append(copied)
            tree_nodes[copied["child_node_id"]] = {
                "node_id": copied["child_node_id"],
                "kind": "terminal",
                "candidate_id": copied["candidate_id"],
                "task_id": copied["task_id"],
                "parent_node_id": copied["parent_node_id"],
                "matched_terminal_factual_reward": None,
                "verified_endpoint_reward": copied["reward"],
                "terminal_reward": copied["reward"],
                "factual_reward_provenance": "verified_endpoint_reward",
                "created_by_decision_index": copied["decision_index"],
            }
            tree_edges.append(
                {
                    "parent_node_id": copied["parent_node_id"],
                    "child_node_id": copied["child_node_id"],
                    "decision_index": copied["decision_index"],
                    "action": copied["action"],
                    "reward": copied["reward"],
                    "contrast_group_id": copied["contrast_group_id"],
                }
            )
        for row in result["decisions"]:
            decisions.append({**row, "trace_stage": stage})

    calls = sum(int(row["incremental_calls"]) for row in observations)
    cost = sum(float(row["incremental_cost_usd"]) for row in observations)
    wall = sum(
        float(row["timing"]["rollout_wall_seconds"])
        + float(row["timing"]["regrade_wall_seconds"])
        + float(row.get("retry_wall_seconds", 0.0))
        for row in observations
    )
    input_tokens = sum(int(row["incremental_tokens"]["input_tokens"]) for row in observations)
    output_tokens = sum(int(row["incremental_tokens"]["output_tokens"]) for row in observations)
    remaining = {
        **asdict(total_budget),
        "model_calls": max(0, total_budget.model_calls - calls),
        "cost_usd": max(0.0, total_budget.cost_usd - cost),
        "wall_seconds": max(0.0, total_budget.wall_seconds - wall),
        "input_tokens": (
            max(0, total_budget.input_tokens - input_tokens)
            if total_budget.input_tokens is not None
            else None
        ),
        "output_tokens": (
            max(0, total_budget.output_tokens - output_tokens)
            if total_budget.output_tokens is not None
            else None
        ),
    }
    if calls > total_budget.model_calls or cost > total_budget.cost_usd + 1e-12 or wall > total_budget.wall_seconds:
        raise RuntimeError("TRACE two-stage actual usage exceeded the global budget")

    initial_rewards = {
        f"prefix:{row['prefix_occurrence_id']}": [row["factual_terminal_reward"]]
        for row in extracted
    }
    initial_tasks = {
        f"prefix:{row['prefix_occurrence_id']}": row["task_id"] for row in extracted
    }
    initial_tasks.update({f"root-group:{row['candidate_id']}": row["task_id"] for row in raw_roots})
    stages = {group_id: "prefix" for group_id in initial_rewards}
    stages.update({f"root-group:{row['candidate_id']}": "root" for row in raw_roots})
    result = {
        "schema_version": "are-controller-run-v0.4",
        "experiment_id": experiment_id,
        "experiment_seed": config.get("experiment_seed"),
        "replicate": config.get("replicate"),
        "suite_unit_id": config.get("suite_unit_id"),
        "unit_spec_sha256": config.get("unit_spec_sha256"),
        "suite_sha256": config.get("suite_sha256"),
        "strategy": config["strategy"],
        "execution_mode": "trace_two_stage_online",
        "model": config.get("model", "deepseek/deepseek-flash"),
        "sampling_config": config.get("sampling") or {},
        "initial_total_budget": asdict(total_budget),
        "remaining_budget": remaining,
        "incremental_model_cost_usd": cost,
        "budget_matched_model_cost_usd": cost,
        "shared_prefix_cost_usd": 0.0,
        "shared_prefix_accounting": "root_trajectory_charged_once_prefix_restore_incremental_only",
        "observations": observations,
        "decisions": decisions,
        "trajectory_tree": {
            "nodes": sorted(tree_nodes.values(), key=lambda row: row["node_id"]),
            "edges": sorted(
                tree_edges,
                key=lambda row: (int(row["decision_index"]), row["action"]),
            ),
        },
        "completed_actions": len(observations),
        "failed_actions": sum(int(row[1].get("failed_actions", 0)) for row in stage_results),
        "infrastructure_failures": [
            {**failure, "trace_stage": stage}
            for stage, child in stage_results
            for failure in child.get("infrastructure_failures", [])
        ],
        "trace_two_stage": {
            "root_allocation": asdict(allocation.root),
            "prefix_allocations_by_root": {
                key: asdict(value) for key, value in allocation.prefixes_by_root.items()
            },
            "fallback_root_rollouts": allocation.fallback_root_rollouts,
            "extracted_prefixes": extracted,
            "rejected_prefixes": rejected,
            "prefix_estimates": prefix_estimates,
            "factual_reward_kind": "matched_terminal_factual_suffix",
            "generated_endpoint_reward_kind": "verified_endpoint_reward",
        },
        "stage_results": {stage: child for stage, child in stage_results},
        "cleanup": {
            "residual_sandboxes_terminated": sum(
                int(child.get("cleanup", {}).get("residual_sandboxes_terminated", 0))
                for _, child in stage_results
            )
        },
        "run_started_at": run_started_at,
        "run_completed_at": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": time.monotonic() - run_started,
        "cumulative_action_wall_seconds": wall,
    }
    result["rl_oriented_metrics"] = compute_rl_oriented_metrics(
        observations,
        task_ids={str(row["task_id"]) for row in raw_roots},
        initial_group_rewards=initial_rewards,
        initial_group_tasks=initial_tasks,
        declared_group_stages=stages,
        incremental_model_cost_usd=cost,
        total_model_cost_usd=cost,
        rollout_wall_clock_seconds=wall,
        sandbox_estimated_cost_cny=0.0,
    )
    state["phase"] = "completed"
    _write_json(state_path, state)
    _write_json(final_path, result)
    return final_path
