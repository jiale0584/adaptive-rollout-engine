from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from adaptive_rollout.checkpoint import load_checkpoint


FEATURE_SCHEMA_VERSION = "are-prefix-features-v0.1"
TEST_COMMAND_PATTERN = re.compile(
    r"(^|[;&|\s])(pytest|tox|nosetests|go test|cargo test|npm test|npm run test|"
    r"yarn test|pnpm test|make test|gradle test|mvn test)([;&|\s]|$)",
    re.IGNORECASE,
)

PREFIX_FEATURE_NAMES = (
    "prefix_api_calls",
    "prefix_input_tokens",
    "prefix_output_tokens",
    "prefix_cached_tokens",
    "prefix_cost_usd",
    "checkpoint_position",
    "conversation_message_count",
    "system_message_count",
    "user_message_count",
    "assistant_message_count",
    "tool_message_count",
    "conversation_content_chars",
    "assistant_content_chars",
    "tool_output_chars",
    "tool_call_count",
    "tool_result_count",
    "tool_error_count",
    "test_command_count",
    "test_success_count",
    "test_failure_count",
    "staged_patch_bytes",
    "unstaged_patch_bytes",
    "git_status_line_count",
    "untracked_file_count",
    "task_description_chars",
    "remaining_api_calls",
    "remaining_api_calls_missing",
    "remaining_cost_usd",
    "remaining_cost_usd_missing",
    "remaining_wall_seconds",
    "remaining_wall_seconds_missing",
    "sampling_temperature",
    "sampling_temperature_missing",
    "api_budget_progress",
    "api_budget_progress_missing",
)


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _usage(messages: list[dict[str, Any]]) -> tuple[float, float, float]:
    input_tokens = output_tokens = cached_tokens = 0.0
    for message in messages:
        response = (message.get("extra") or {}).get("response") or {}
        usage = response.get("usage") or {}
        input_tokens += _number(usage.get("prompt_tokens"))
        output_tokens += _number(usage.get("completion_tokens"))
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens += _number(
            details.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))
        )
    return input_tokens, output_tokens, cached_tokens


def _optional_feature(
    features: dict[str, float], name: str, value: Any
) -> float | None:
    present = isinstance(value, (int, float)) and not isinstance(value, bool)
    features[name] = float(value) if present else 0.0
    features[f"{name}_missing"] = 0.0 if present else 1.0
    return float(value) if present else None


def extract_prefix_features(
    checkpoint_dir: Path,
    *,
    remaining_budget: dict[str, Any] | None = None,
    sampling_config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract inference-time numeric features from checkpoint-visible state only."""
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    manifest, agent_state = load_checkpoint(checkpoint_dir)
    messages = agent_state.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Checkpoint agent state is missing messages")

    roles = {role: 0 for role in ("system", "user", "assistant", "tool")}
    content_chars = assistant_chars = tool_output_chars = 0
    tool_calls = tool_results = tool_errors = 0
    test_call_ids: set[str] = set()
    test_commands = test_successes = test_failures = 0
    task_description_chars = 0

    for message in messages:
        role = str(message.get("role") or "")
        if role in roles:
            roles[role] += 1
        content = message.get("content")
        if not isinstance(content, str):
            content = ""
        content_chars += len(content)
        if role == "assistant":
            assistant_chars += len(content)
            actions = (message.get("extra") or {}).get("actions") or []
            tool_calls += len(actions)
            for action in actions:
                command = action.get("command")
                if isinstance(command, str) and TEST_COMMAND_PATTERN.search(command):
                    test_commands += 1
                    call_id = action.get("tool_call_id")
                    if isinstance(call_id, str):
                        test_call_ids.add(call_id)
        elif role == "tool":
            tool_results += 1
            extra = message.get("extra") or {}
            raw_output = extra.get("raw_output")
            tool_output_chars += len(raw_output) if isinstance(raw_output, str) else 0
            returncode = extra.get("returncode")
            has_error = bool(extra.get("exception_info")) or (
                isinstance(returncode, int) and returncode != 0
            )
            tool_errors += int(has_error)
            if message.get("tool_call_id") in test_call_ids:
                if returncode == 0 and not extra.get("exception_info"):
                    test_successes += 1
                elif returncode is not None or extra.get("exception_info"):
                    test_failures += 1
        elif role == "user" and task_description_chars == 0:
            task_description_chars = len(content)

    input_tokens, output_tokens, cached_tokens = _usage(messages)
    agent = manifest.get("agent") or {}
    repo = manifest.get("repo") or {}
    features: dict[str, float] = {
        "prefix_api_calls": _number(agent.get("api_calls")),
        "prefix_input_tokens": input_tokens,
        "prefix_output_tokens": output_tokens,
        "prefix_cached_tokens": cached_tokens,
        "prefix_cost_usd": _number(agent.get("cost_usd")),
        "checkpoint_position": _number(manifest.get("step")),
        "conversation_message_count": float(len(messages)),
        "system_message_count": float(roles["system"]),
        "user_message_count": float(roles["user"]),
        "assistant_message_count": float(roles["assistant"]),
        "tool_message_count": float(roles["tool"]),
        "conversation_content_chars": float(content_chars),
        "assistant_content_chars": float(assistant_chars),
        "tool_output_chars": float(tool_output_chars),
        "tool_call_count": float(tool_calls),
        "tool_result_count": float(tool_results),
        "tool_error_count": float(tool_errors),
        "test_command_count": float(test_commands),
        "test_success_count": float(test_successes),
        "test_failure_count": float(test_failures),
        "staged_patch_bytes": float((checkpoint_dir / "staged.patch").stat().st_size),
        "unstaged_patch_bytes": float(
            (checkpoint_dir / "unstaged.patch").stat().st_size
        ),
        "git_status_line_count": float(
            len((checkpoint_dir / "git_status.txt").read_text().splitlines())
        ),
        "untracked_file_count": float(len(repo.get("untracked_files") or [])),
        "task_description_chars": float(task_description_chars),
    }

    budget = remaining_budget or {}
    sampling = sampling_config or {}
    remaining_calls = _optional_feature(
        features, "remaining_api_calls", budget.get("remaining_api_calls")
    )
    _optional_feature(
        features, "remaining_cost_usd", budget.get("remaining_cost_usd")
    )
    _optional_feature(
        features, "remaining_wall_seconds", budget.get("remaining_wall_seconds")
    )
    _optional_feature(features, "sampling_temperature", sampling.get("temperature"))
    if remaining_calls is None:
        features["api_budget_progress"] = 0.0
        features["api_budget_progress_missing"] = 1.0
    else:
        total_calls = features["prefix_api_calls"] + remaining_calls
        features["api_budget_progress"] = (
            features["prefix_api_calls"] / total_calls if total_calls > 0 else 0.0
        )
        features["api_budget_progress_missing"] = 0.0

    if set(features) != set(PREFIX_FEATURE_NAMES):
        raise RuntimeError("Prefix feature schema implementation is inconsistent")
    return {name: features[name] for name in PREFIX_FEATURE_NAMES}


def export_prefix_features(dataset_dir: Path, output: Path | None = None) -> Path:
    dataset_dir = dataset_dir.expanduser().resolve()
    values_path = dataset_dir / "checkpoint_values.jsonl"
    rows = [json.loads(line) for line in values_path.read_text().splitlines() if line]
    output = output or (dataset_dir / "prefix_features.jsonl")
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            checkpoint_path = Path(row["checkpoint_metadata"]["path"])
            record = {
                "schema_version": FEATURE_SCHEMA_VERSION,
                "task_id": row["task_id"],
                "task_group": row.get("task_group", row["task_id"]),
                "checkpoint_id": row["checkpoint_id"],
                "checkpoint_fingerprint": row["checkpoint_fingerprint"],
                "experiment_identity": row.get("experiment_identity"),
                "checkpoint_path": str(checkpoint_path),
                "features": extract_prefix_features(
                    checkpoint_path,
                    remaining_budget=row.get("remaining_budget"),
                    sampling_config=row.get("sampling_config"),
                ),
                "label_reference": {
                    "file": "checkpoint_values.jsonl",
                    "task_id": row["task_id"],
                    "checkpoint_id": row["checkpoint_id"],
                    "checkpoint_fingerprint": row["checkpoint_fingerprint"],
                    "experiment_identity": row.get("experiment_identity"),
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Export prefix-only estimator features.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(f"Created: {export_prefix_features(args.dataset, args.out)}")


if __name__ == "__main__":
    main()
