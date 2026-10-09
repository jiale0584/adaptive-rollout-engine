from __future__ import annotations

from collections import defaultdict
from typing import Any


def compute_rl_oriented_metrics(
    observations: list[dict[str, Any]],
    *,
    task_ids: set[str],
    initial_group_rewards: dict[str, list[float]] | None = None,
    initial_group_tasks: dict[str, str] | None = None,
    declared_group_stages: dict[str, str] | None = None,
    incremental_model_cost_usd: float,
    total_model_cost_usd: float,
    rollout_wall_clock_seconds: float,
    sandbox_estimated_cost_cny: float | None = None,
) -> dict[str, Any]:
    """Compute reward-contrast proxies; these are not policy-training outcomes."""
    grouped: dict[str, list[float]] = defaultdict(list)
    group_stage: dict[str, str] = {}
    group_task: dict[str, str] = {}
    for group_id, rewards in (initial_group_rewards or {}).items():
        grouped[group_id].extend(float(reward) for reward in rewards)
    for group_id, task_id in (initial_group_tasks or {}).items():
        group_task[group_id] = task_id
    for group_id, stage in (declared_group_stages or {}).items():
        group_stage[group_id] = stage
        grouped.setdefault(group_id, [])
    for row in observations:
        group_id = str(
            row.get("contrast_group_id")
            or row.get("parent_node_id")
            or row.get("origin_fingerprint")
            or f"legacy-{row.get('candidate_id', 'unknown')}"
        )
        grouped[group_id].append(float(row["reward"]))
        group_stage[group_id] = "root" if row["action"] == "root" else "prefix"
        if row.get("task_id") is not None:
            group_task[group_id] = str(row["task_id"])

    details = []
    informative_root = 0
    informative_prefix = 0
    pair_count = 0
    eligible_groups = 0
    mixed_groups = 0
    sampled_descendants = 0
    informative_descendants = 0
    for group_id in sorted(grouped):
        rewards = grouped[group_id]
        successes = sum(reward == 1.0 for reward in rewards)
        failures = sum(reward == 0.0 for reward in rewards)
        mixed = successes > 0 and failures > 0
        eligible = len(rewards) >= 2
        stage = group_stage.get(group_id, "prefix")
        if eligible:
            eligible_groups += 1
            mixed_groups += int(mixed)
        sampled_descendants += len(rewards)
        if mixed:
            informative_descendants += len(rewards)
        if mixed and stage == "root":
            informative_root += 1
        if mixed and stage == "prefix":
            informative_prefix += 1
        pairs = successes * failures
        pair_count += pairs
        details.append(
            {
                "contrast_group_id": group_id,
                "task_id": group_task.get(group_id),
                "stage": stage,
                "reward_count": len(rewards),
                "successes": successes,
                "failures": failures,
                "mixed": mixed,
                "success_failure_pairs": pairs,
            }
        )

    successful_tasks = {
        str(row["task_id"])
        for row in observations
        if row.get("task_id") is not None and float(row["reward"]) == 1.0
    }
    successful_tasks.update(
        group_task[group_id]
        for group_id, rewards in (initial_group_rewards or {}).items()
        if any(float(reward) == 1.0 for reward in rewards)
        and group_id in group_task
    )
    root_groups = [
        group_id for group_id, stage in group_stage.items() if stage == "root"
    ]
    mixed_root_groups = sum(
        0.0 in grouped[group_id] and 1.0 in grouped[group_id]
        for group_id in root_groups
    )
    return {
        "status": "training_signal_proxy_not_measured_rl_improvement",
        "mixed_reward_group_rate": (
            mixed_groups / eligible_groups if eligible_groups else None
        ),
        "mixed_reward_groups": mixed_groups,
        "eligible_reward_groups": eligible_groups,
        "informative_root_groups": informative_root,
        "informative_prefix_groups": informative_prefix,
        "trace_effective_descendant_ratio": (
            informative_descendants / sampled_descendants
            if sampled_descendants
            else None
        ),
        "trace_effective_root_group_ratio": (
            mixed_root_groups / len(root_groups) if root_groups else None
        ),
        "success_failure_pair_count": pair_count,
        "pairs_per_incremental_model_usd": (
            pair_count / incremental_model_cost_usd
            if incremental_model_cost_usd > 0
            else None
        ),
        "pairs_per_total_model_usd": (
            pair_count / total_model_cost_usd if total_model_cost_usd > 0 else None
        ),
        "pairs_per_sandbox_cny": (
            pair_count / sandbox_estimated_cost_cny
            if sandbox_estimated_cost_cny is not None
            and sandbox_estimated_cost_cny > 0
            else None
        ),
        "total_execution_cost": {
            "model_usd": total_model_cost_usd,
            "sandbox_estimate_cny": sandbox_estimated_cost_cny,
            "combined_scalar": None,
            "combined_scalar_status": "not_combined_across_currencies",
        },
        "controller_best_of_budget_task_success_rate": (
            len(successful_tasks) / len(task_ids) if task_ids else None
        ),
        "task_success_rate": (
            len(successful_tasks) / len(task_ids) if task_ids else None
        ),
        "successful_tasks": len(successful_tasks),
        "task_count": len(task_ids),
        "rollout_wall_clock_seconds": rollout_wall_clock_seconds,
        "groups": details,
    }
