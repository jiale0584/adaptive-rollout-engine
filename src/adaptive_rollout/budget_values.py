from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def load_continuations(dataset_dirs: Iterable[Path]) -> list[dict[str, Any]]:
    records = []
    for dataset_dir in dataset_dirs:
        path = dataset_dir / "continuations.jsonl"
        records.extend(
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        )
    return records


def aggregate_budget_values(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        budget = record.get("budget_config") or {}
        key = (
            record["task_id"],
            record["checkpoint_fingerprint"],
            record["model"],
            budget.get("remaining_api_calls"),
            budget.get("remaining_cost_usd"),
            budget.get("remaining_wall_seconds"),
            json.dumps(record.get("sampling_config") or {}, sort_keys=True),
        )
        groups[key].append(record)

    values = []
    for key, group in groups.items():
        valid = [
            record
            for record in group
            if record.get("status") == "completed"
            and isinstance(record.get("value_reward"), (int, float))
        ]
        rewards = [float(record["value_reward"]) for record in valid]
        costs = [float(record["incremental"]["cost_usd"]) for record in valid]
        calls = [int(record["incremental"]["api_calls"]) for record in valid]
        input_tokens = [int(record["incremental"]["input_tokens"]) for record in valid]
        cached_tokens = [int(record["incremental"]["cached_tokens"]) for record in valid]
        output_tokens = [int(record["incremental"]["output_tokens"]) for record in valid]
        wall_seconds = [
            float((record.get("timing") or {}).get("rollout_wall_seconds") or 0.0)
            for record in valid
        ]
        budget = group[0].get("budget_config") or {}
        values.append(
            {
                "schema_version": "are-budget-value-v0.1",
                "estimand": "V(s,b) = P(pristine_regrade_reward == 1 | checkpoint state s, remaining budget b)",
                "task_id": group[0]["task_id"],
                "checkpoint_id": group[0]["checkpoint_id"],
                "checkpoint_fingerprint": group[0]["checkpoint_fingerprint"],
                "checkpoint_position": group[0]["checkpoint_position"],
                "model": group[0]["model"],
                "sampling_config": group[0].get("sampling_config") or {},
                "remaining_budget": {
                    "suffix_model_call_limit": budget.get("remaining_api_calls"),
                    "suffix_cost_limit_usd": budget.get("remaining_cost_usd"),
                    "suffix_wall_limit_seconds": budget.get("remaining_wall_seconds"),
                },
                "observations": len(valid),
                "successes": sum(reward > 0 for reward in rewards),
                "empirical_success_rate": statistics.fmean(rewards) if rewards else None,
                "mean_actual_usage": {
                    "model_calls": statistics.fmean(calls) if calls else None,
                    "input_tokens": statistics.fmean(input_tokens) if input_tokens else None,
                    "cached_tokens": statistics.fmean(cached_tokens) if cached_tokens else None,
                    "output_tokens": statistics.fmean(output_tokens) if output_tokens else None,
                    "model_cost_usd": statistics.fmean(costs) if costs else None,
                    "rollout_wall_seconds": (
                        statistics.fmean(wall_seconds) if wall_seconds else None
                    ),
                },
                "termination_reasons": [
                    record.get("termination_reason") for record in valid
                ],
                "outcomes": [record.get("outcome") for record in valid],
                "experiment_ids": sorted({record["experiment_id"] for record in group}),
            }
        )
    return sorted(
        values,
        key=lambda value: (
            value["task_id"],
            value["checkpoint_position"],
            value["remaining_budget"]["suffix_model_call_limit"] or 0,
        ),
    )


def write_budget_values(records: Iterable[dict[str, Any]], output_path: Path) -> None:
    values = aggregate_budget_values(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(value, sort_keys=True) + "\n" for value in values),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_budget_values(load_continuations(args.dataset), args.output)
    print(f"Budget-conditioned values written: {args.output.resolve()}")


if __name__ == "__main__":
    main()
