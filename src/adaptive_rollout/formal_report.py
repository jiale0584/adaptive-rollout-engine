from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from adaptive_rollout.comparison_suite import validate_completion


STRATEGY_LABELS = {
    "root_uniform": "Root Uniform Sampling",
    "fixed_branching": "Fixed Branching",
    "success_oriented_adaptive": "Success-oriented Adaptive",
    "trace_contrastive": "TRACE-style Contrastive",
    "cost_aware_contrastive": "Cost-aware Contrastive",
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _short_task(task_id: str) -> str:
    if "ansible__ansible" in task_id:
        return "Ansible"
    if "qutebrowser__qutebrowser" in task_id:
        return "qutebrowser"
    if "future-architect__vuls" in task_id:
        return "Vuls"
    return task_id


def _usage(result: dict[str, Any]) -> dict[str, float]:
    initial = result["initial_total_budget"]
    remaining = result["remaining_budget"]
    return {
        key: float(initial[key]) - float(remaining[key])
        for key in ("model_calls", "cost_usd", "wall_seconds", "input_tokens", "output_tokens")
    }


def _task_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in result.get("observations") or []:
        grouped[str(row["task_id"])].append(row)
    output = []
    for task_id, rows in grouped.items():
        output.append(
            {
                "task_id": task_id,
                "task": _short_task(task_id),
                "actions": len(rows),
                "reward_sum": sum(float(row.get("reward") or 0.0) for row in rows),
                "successful_actions": sum(float(row.get("reward") or 0.0) > 0 for row in rows),
                "model_calls": sum(int(row.get("incremental_calls") or 0) for row in rows),
                "input_tokens": sum(int((row.get("incremental_tokens") or {}).get("input_tokens") or 0) for row in rows),
                "output_tokens": sum(int((row.get("incremental_tokens") or {}).get("output_tokens") or 0) for row in rows),
                "incremental_model_cost_usd": sum(float(row.get("incremental_cost_usd") or 0.0) for row in rows),
                "rollout_seconds": sum(float((row.get("timing") or {}).get("rollout_wall_seconds") or 0.0) for row in rows),
                "verifier_seconds": sum(float((row.get("timing") or {}).get("regrade_wall_seconds") or 0.0) for row in rows),
                "reservation_overruns": sum(bool(row.get("reservation_overrun")) for row in rows),
            }
        )
    return sorted(output, key=lambda row: row["task"])


def build_analysis(manifest_path: Path, metadata_path: Path) -> dict[str, Any]:
    manifest = _read(manifest_path)
    metadata = _read(metadata_path)
    ledger_path = manifest_path.parent / "execution_ledger.json"
    ledger = _read(ledger_path)
    units = []
    aggregate = defaultdict(float)
    started_at: list[datetime] = []
    completed_at: list[datetime] = []

    for unit in manifest["units"]:
        config_path = Path(unit["config_path"])
        config = _read(config_path)
        result_path = Path(unit["output_dir"]) / "controller_run.json"
        entry = ledger["units"].get(unit["suite_unit_id"], {"status": "pending"})
        row: dict[str, Any] = {
            "suite_unit_id": unit["suite_unit_id"],
            "strategy": unit["strategy_name"],
            "strategy_label": STRATEGY_LABELS[unit["strategy_name"]],
            "seed": unit["seed"],
            "ledger_status": entry.get("status", "pending"),
                "result_path": str(result_path) if result_path.exists() else None,
        }
        if not result_path.exists():
            row["analysis_status"] = "not_started"
            units.append(row)
            continue

        result = _read(result_path)
        try:
            validate_completion(result_path, config)
        except (KeyError, TypeError, ValueError) as error:
            row["analysis_status"] = "executed_invalid"
            row["validation_error"] = str(error)
        else:
            row["analysis_status"] = "completed_valid"
        usage = _usage(result)
        metrics = result.get("rl_oriented_metrics") or {}
        overruns = [
            {
                "decision_index": observation.get("decision_index"),
                "task_id": observation.get("task_id"),
                "candidate_id": observation.get("candidate_id"),
                "reservation_overrun": observation.get("reservation_overrun"),
            }
            for observation in result.get("observations") or []
            if observation.get("reservation_overrun")
        ]
        row.update(
            {
                "usage": usage,
                "result_sha256": _file_hash(result_path),
                "model_api_actual_usd": float((result.get("cost_accounting") or {}).get("model_api_actual_usd") or 0.0),
                "sandbox_estimate_cny": float(((result.get("cost_accounting") or {}).get("sandbox_estimate") or {}).get("estimated_cost") or 0.0),
                "sandbox_metered_seconds_proxy": float(((result.get("cost_accounting") or {}).get("sandbox_estimate") or {}).get("metered_seconds_proxy") or 0.0),
                "wall_clock_seconds": float(result.get("wall_clock_seconds") or 0.0),
                "cumulative_action_wall_seconds": float(result.get("cumulative_action_wall_seconds") or 0.0),
                "verifier_seconds": sum(float((observation.get("timing") or {}).get("regrade_wall_seconds") or 0.0) for observation in result.get("observations") or []),
                "reward_sum": sum(float(observation.get("reward") or 0.0) for observation in result.get("observations") or []),
                "successful_actions": sum(float(observation.get("reward") or 0.0) > 0 for observation in result.get("observations") or []),
                "failed_actions": int(result.get("failed_actions") or 0),
                "infrastructure_failure_count": len(result.get("infrastructure_failures") or []),
                "retry_count": sum(max(0, int(decision.get("attempt") or 1) - 1) for decision in result.get("decisions") or []),
                "reservation_overruns": overruns,
                "cleanup": result.get("cleanup"),
                "metrics": {key: metrics.get(key) for key in (
                    "eligible_reward_groups",
                    "informative_root_groups",
                    "informative_prefix_groups",
                    "mixed_reward_groups",
                    "mixed_reward_group_rate",
                    "trace_effective_descendant_ratio",
                    "trace_effective_root_group_ratio",
                    "success_failure_pair_count",
                    "pairs_per_incremental_model_usd",
                    "pairs_per_total_model_usd",
                    "pairs_per_sandbox_cny",
                    "controller_best_of_budget_task_success_rate",
                )},
                "tasks": _task_rows(result),
                "trajectory_tree": result.get("trajectory_tree"),
                "key_decisions": [
                    {
                        "decision_index": decision.get("decision_index"),
                        "attempt": decision.get("attempt"),
                        "status": decision.get("status"),
                        "action": (decision.get("decision") or {}).get("action"),
                        "candidate_id": (decision.get("decision") or {}).get("candidate_id"),
                        "reason": (decision.get("decision") or {}).get("reason"),
                        "score": (decision.get("decision") or {}).get("score"),
                        "reward": (decision.get("observation") or {}).get("reward"),
                        "contrast_group_id": (decision.get("observation") or {}).get("contrast_group_id"),
                    }
                    for decision in result.get("decisions") or []
                ],
            }
        )
        for key, value in usage.items():
            aggregate[key] += value
        aggregate["model_api_actual_usd"] += row["model_api_actual_usd"]
        aggregate["sandbox_estimate_cny"] += row["sandbox_estimate_cny"]
        aggregate["sandbox_metered_seconds_proxy"] += row["sandbox_metered_seconds_proxy"]
        aggregate["wall_clock_seconds_sum"] += row["wall_clock_seconds"]
        aggregate["cumulative_action_wall_seconds"] += row["cumulative_action_wall_seconds"]
        aggregate["verifier_seconds"] += row["verifier_seconds"]
        aggregate["reward_sum"] += row["reward_sum"]
        if result.get("run_started_at"):
            started_at.append(datetime.fromisoformat(result["run_started_at"]))
        if result.get("run_completed_at"):
            completed_at.append(datetime.fromisoformat(result["run_completed_at"]))
        units.append(row)

    valid = [row for row in units if row["analysis_status"] == "completed_valid"]
    invalid = [row for row in units if row["analysis_status"] == "executed_invalid"]
    not_started = [row for row in units if row["analysis_status"] == "not_started"]
    elapsed = (max(completed_at) - min(started_at)).total_seconds() if started_at and completed_at else 0.0
    strategy_summary = []
    for strategy, label in STRATEGY_LABELS.items():
        rows = [row for row in valid if row["strategy"] == strategy]
        model_cost = sum(row["model_api_actual_usd"] for row in rows)
        sandbox_cost = sum(row["sandbox_estimate_cny"] for row in rows)
        rewards = sum(row["reward_sum"] for row in rows)
        pairs = sum(float(row["metrics"]["success_failure_pair_count"] or 0.0) for row in rows)
        eligible = sum(float(row["metrics"]["eligible_reward_groups"] or 0.0) for row in rows)
        mixed = sum(float(row["metrics"]["mixed_reward_groups"] or 0.0) for row in rows)
        strategy_summary.append(
            {
                "strategy": strategy,
                "strategy_label": label,
                "valid_units": len(rows),
                "planned_units": 3,
                "reward_sum": rewards,
                "success_failure_pair_count": pairs,
                "informative_root_groups": sum(float(row["metrics"]["informative_root_groups"] or 0.0) for row in rows),
                "informative_prefix_groups": sum(float(row["metrics"]["informative_prefix_groups"] or 0.0) for row in rows),
                "mixed_reward_groups": mixed,
                "mixed_reward_group_rate": mixed / eligible if eligible else 0.0,
                "trace_effective_descendant_root_group_ratio": (
                    sum(float(row["metrics"]["informative_prefix_groups"] or 0.0) for row in rows)
                    / sum(float(row["metrics"]["informative_root_groups"] or 0.0) for row in rows)
                    if sum(float(row["metrics"]["informative_root_groups"] or 0.0) for row in rows)
                    else None
                ),
                "controller_best_of_budget_task_success_rate": (
                    sum(float(row["metrics"]["controller_best_of_budget_task_success_rate"] or 0.0) * 3 for row in rows)
                    / (len(rows) * 3)
                    if rows else None
                ),
                "model_api_actual_usd": model_cost,
                "sandbox_estimate_cny": sandbox_cost,
                "reward_per_model_usd": rewards / model_cost if model_cost else None,
                "reward_per_sandbox_cny": rewards / sandbox_cost if sandbox_cost else None,
                "pairs_per_model_usd": pairs / model_cost if model_cost else None,
                "model_calls": sum(row["usage"]["model_calls"] for row in rows),
                "input_tokens": sum(row["usage"]["input_tokens"] for row in rows),
                "output_tokens": sum(row["usage"]["output_tokens"] for row in rows),
                "sandbox_seconds": sum(row["sandbox_metered_seconds_proxy"] for row in rows),
                "verifier_seconds": sum(row["verifier_seconds"] for row in rows),
                "wall_clock_seconds": sum(row["wall_clock_seconds"] for row in rows),
            }
        )
    global_limits = {
        "model_calls": float(manifest["global_budget"]["model_calls"]),
        "cost_usd": float(manifest["global_budget"]["cost_usd"]),
        "wall_seconds": float(manifest["global_budget"]["wall_seconds"]),
        "input_tokens": float(sum(_read(Path(unit["config_path"]))["total_budget"]["input_tokens"] for unit in manifest["units"])),
        "output_tokens": float(sum(_read(Path(unit["config_path"]))["total_budget"]["output_tokens"] for unit in manifest["units"])),
    }
    return {
        "schema_version": "are-formal-comparison-stopped-analysis-v0.1",
        "status": "stopped_on_data_integrity_error",
        "stop_reason": "fixed_branching-seed-20261010 contains an action reservation_overrun",
        "suite_sha256": manifest["suite_sha256"],
        "checkpoint_inventory_sha256": manifest["checkpoint_inventory_sha256"],
        "formal_admission_git_commit": metadata["formal_admission_git_commit"],
        "counts": {
            "planned_units": len(units),
            "planned_task_level_units": len(units) * 3,
            "completed_valid_units": len(valid),
            "completed_valid_task_level_units": len(valid) * 3,
            "executed_invalid_units": len(invalid),
            "executed_invalid_task_level_units": len(invalid) * 3,
            "not_started_units": len(not_started),
            "not_started_task_level_units": len(not_started) * 3,
        },
        "actual_attempted_usage": dict(aggregate),
        "global_limits": global_limits,
        "arithmetic_remaining_envelope": {
            key: global_limits[key] - aggregate[key]
            for key in ("model_calls", "cost_usd", "wall_seconds", "input_tokens", "output_tokens")
        },
        "elapsed_wall_clock_seconds": elapsed,
        "parallel_efficiency_action_time_over_elapsed": (
            aggregate["cumulative_action_wall_seconds"] / elapsed if elapsed else None
        ),
        "strategy_summary_valid_only": strategy_summary,
        "statistical_analysis": {
            "performed": False,
            "reason": "The stopped run has no valid observations for three strategies and only one valid Fixed Branching seed; a five-strategy paired comparison is undefined.",
            "independent_evaluation_clusters": 3,
            "task_level_units_are_not_independent": True,
        },
        "units": units,
    }


def render_markdown(analysis: dict[str, Any]) -> str:
    counts = analysis["counts"]
    usage = analysis["actual_attempted_usage"]
    lines = [
        "# TRACE v0.5 Formal Comparison: Stopped Run Report",
        "",
        f"Status: `{analysis['status']}`",
        "",
        "## Executive Result",
        "",
        "The frozen comparison stopped automatically on a data-integrity gate. The run did not complete, so it cannot support a five-strategy superiority claim. No TRACE-style or Cost-aware unit was started, and no result below is presented as RL training-performance improvement.",
        "",
        f"- Suite SHA-256: `{analysis['suite_sha256']}`",
        f"- Checkpoint inventory SHA-256: `{analysis['checkpoint_inventory_sha256']}`",
        f"- Formal admission commit: `{analysis['formal_admission_git_commit']}`",
        f"- Valid completed units: {counts['completed_valid_units']}/15 ({counts['completed_valid_task_level_units']}/45 task-level units)",
        f"- Executed but invalid units: {counts['executed_invalid_units']} ({counts['executed_invalid_task_level_units']} task-level units)",
        f"- Not started: {counts['not_started_units']} units ({counts['not_started_task_level_units']} task-level units)",
        "",
        "## Stop Event",
        "",
        "`fixed_branching-seed-20261010` completed 18 actions, but qutebrowser checkpoint Step 12 exceeded its USD 0.025 action reservation by USD 0.000302486. The validator rejected the unit before the next unit launched. Re-running the whole unit would consume another frozen unit allocation, so execution remained stopped rather than silently expanding or reallocating the budget.",
        "",
        "## Attempted Cost",
        "",
        f"- Accounted model calls: {usage.get('model_calls', 0):.0f}/3,240",
        f"- Actual model API cost, including charged shared prefixes: USD {usage.get('model_api_actual_usd', 0):.6f}/8.10",
        f"- Input tokens: {usage.get('input_tokens', 0):,.0f}",
        f"- Output tokens: {usage.get('output_tokens', 0):,.0f}",
        f"- Sandbox/action metered-seconds proxy: {usage.get('sandbox_metered_seconds_proxy', 0):,.2f}",
        f"- Sandbox estimate: CNY {usage.get('sandbox_estimate_cny', 0):.6f}",
        f"- Verifier time: {usage.get('verifier_seconds', 0):,.2f} seconds",
        f"- End-to-end elapsed wall-clock: {analysis['elapsed_wall_clock_seconds']:,.2f} seconds",
        f"- Sum of unit wall-clock: {usage.get('wall_clock_seconds_sum', 0):,.2f} seconds",
        f"- Parallel efficiency proxy (cumulative action time / elapsed): {analysis['parallel_efficiency_action_time_over_elapsed']:.3f}",
        "- Image build, template build, and other cloud costs are unavailable; sandbox cost is a reference-rate estimate rather than an invoice. USD and CNY are not combined into one scalar.",
        "",
        "## Unit Inventory",
        "",
        "| Strategy | Seed | Status | Reward | Pairs | Model USD | Sandbox CNY |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in analysis["units"]:
        lines.append(
            f"| {row['strategy_label']} | {row['seed']} | {row['analysis_status']} | "
            f"{row.get('reward_sum', 0):.0f} | {float((row.get('metrics') or {}).get('success_failure_pair_count') or 0):.0f} | "
            f"{row.get('model_api_actual_usd', 0):.6f} | {row.get('sandbox_estimate_cny', 0):.6f} |"
        )
    lines.extend([
        "",
        "## Valid Metrics",
        "",
        "Only the four validator-accepted units are included here. The invalid Fixed Branching seed is retained in the machine-readable appendix but excluded from aggregate inference.",
        "",
        "| Strategy | Valid Seeds | Reward | Informative Root | Informative Prefix | Mixed Groups | Success-Failure Pairs | Model USD | Sandbox CNY |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in analysis["strategy_summary_valid_only"]:
        lines.append(
            f"| {row['strategy_label']} | {row['valid_units']}/3 | {row['reward_sum']:.0f} | "
            f"{row['informative_root_groups']:.0f} | {row['informative_prefix_groups']:.0f} | "
            f"{row['mixed_reward_groups']:.0f} | {row['success_failure_pair_count']:.0f} | "
            f"{row['model_api_actual_usd']:.6f} | {row['sandbox_estimate_cny']:.6f} |"
        )
    lines.extend([
        "",
        "| Strategy | Reward/USD | Pairs/USD | Best-of-Budget Task Success | Model Calls | Input Tokens | Output Tokens | Verifier s | Unit Wall s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in analysis["strategy_summary_valid_only"]:
        reward_per_usd = "NA" if row["reward_per_model_usd"] is None else f"{row['reward_per_model_usd']:.3f}"
        pairs_per_usd = "NA" if row["pairs_per_model_usd"] is None else f"{row['pairs_per_model_usd']:.3f}"
        success_rate = "NA" if row["controller_best_of_budget_task_success_rate"] is None else f"{row['controller_best_of_budget_task_success_rate']:.3f}"
        lines.append(
            f"| {row['strategy_label']} | {reward_per_usd} | {pairs_per_usd} | {success_rate} | "
            f"{row['model_calls']:.0f} | {row['input_tokens']:.0f} | {row['output_tokens']:.0f} | "
            f"{row['verifier_seconds']:.2f} | {row['wall_clock_seconds']:.2f} |"
        )
    lines.extend([
        "",
        "The three valid Root Uniform seeds produced no positive rewards, informative root groups, mixed groups, or success-failure pairs. The one valid Fixed Branching seed also produced no positive rewards or pairs. The invalid Fixed Branching seed observed one Ansible success and one root-local/checkpoint-local success-failure pair, but those observations are not admitted to the valid comparison because the same unit violated its action reservation.",
        "",
        "## Per-Task Observations",
        "",
        "| Unit | Task | Actions | Reward | Calls | Input Tokens | Output Tokens | Model USD | Verifier s | Overruns |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in analysis["units"]:
        for task in row.get("tasks") or []:
            lines.append(
                f"| {row['suite_unit_id']} | {task['task']} | {task['actions']} | {task['reward_sum']:.0f} | "
                f"{task['model_calls']} | {task['input_tokens']} | {task['output_tokens']} | "
                f"{task['incremental_model_cost_usd']:.6f} | {task['verifier_seconds']:.2f} | {task['reservation_overruns']} |"
            )
    lines.extend([
        "",
        "Shared prefix creation is charged at unit level and is therefore included in unit/global model and sandbox totals, not arbitrarily allocated among task rows.",
        "",
        "## Statistical Interpretation",
        "",
        "No paired five-strategy estimate or confidence interval is reported. Three evaluation tasks are the independent task clusters; the 45 planned task-level units are repeated strategy/seed measurements, not 45 independent tasks. With three strategies entirely unobserved and Fixed Branching incomplete, bootstrap or significance calculations would be misleading.",
        "",
        "## Trees, Decisions, Failures, and Recovery",
        "",
        "Each attempted unit's `controller_run.json` contains its complete `trajectory_tree`, ordered decisions, root/prefix locality identifiers, factual reward provenance, action timing, and immutable branch-record paths. `analysis.json` carries those trees plus compact task summaries. There were no infrastructure failures and no action retries in the attempted units. Cleanup rechecked all five started experiment IDs and found zero live Sandbox instances.",
        "",
        "## Conclusion",
        "",
        "This stopped run does not support or refute TRACE-style or Cost-aware superiority because neither strategy was reached. It also does not provide a complete Root-versus-Fixed comparison. The valid negative Root and Fixed results are preserved. Before a new formally admitted batch, use a protocol-approved action cost ceiling that safely covers provider soft-limit overshoot or make hard provider-side cost termination enforceable; do not reinterpret this run as complete or merge a replacement unit into this suite.",
        "",
        "## Artifacts",
        "",
        "- Machine-readable stopped-run analysis: `runs/formal-comparison-trace-v0.5/analysis.json`",
        "- Atomic execution ledger: `runs/formal-comparison-trace-v0.5/execution_ledger.json`",
        "- Raw immutable results: `runs/formal-comparison-trace-v0.5/results/`",
        "- Materialization manifest: `runs/formal-comparison-trace-v0.5/materialization_manifest.json`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a stopped TRACE formal comparison without mutating raw results.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    analysis = build_analysis(args.manifest.resolve(), args.metadata.resolve())
    _write(args.json_out.resolve(), json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    _write(args.markdown_out.resolve(), render_markdown(analysis))


if __name__ == "__main__":
    main()
