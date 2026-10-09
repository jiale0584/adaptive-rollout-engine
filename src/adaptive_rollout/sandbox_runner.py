from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge

from adaptive_rollout.checkpoint import find_repo_root, load_checkpoint
from adaptive_rollout.checkpoint_agent import CheckpointAgent
from adaptive_rollout.restore import restore_repository


def _startup_untracked(repo_root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    return [path for path in result.stdout.decode().split("\0") if path]


def _exclude_startup_untracked(repo_root: Path, paths: list[str]) -> None:
    if not paths:
        return
    git_path = subprocess.run(
        ["git", "rev-parse", "--git-path", "info/exclude"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    exclude_path = Path(git_path)
    if not exclude_path.is_absolute():
        exclude_path = repo_root / exclude_path
    existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    patterns = []
    for path in paths:
        escaped = path.replace("\\", "\\\\")
        for character in "*?[":
            escaped = escaped.replace(character, f"\\{character}")
        pattern = f"/{escaped}"
        if pattern not in existing.splitlines():
            patterns.append(pattern)
    if patterns:
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = "" if not existing or existing.endswith("\n") else "\n"
        with exclude_path.open("a", encoding="utf-8") as stream:
            stream.write(prefix + "\n".join(patterns) + "\n")


def _build_agent(
    *,
    config_path: Path | None,
    model_name: str,
    output_path: Path,
    repo_root: Path,
    sampling_config: dict[str, Any] | None = None,
) -> CheckpointAgent:
    configs = [get_config_from_spec("mini")]
    if config_path is not None:
        configs.append(get_config_from_spec(config_path))
    configs.append(
        {
            "agent": {
                "mode": "yolo",
                "confirm_exit": False,
                "output_path": output_path,
            },
            "environment": {"cwd": str(repo_root)},
            "model": {
                "model_name": model_name,
                "model_kwargs": {
                    "timeout": 3600,
                    **(sampling_config or {}),
                },
            },
        }
    )
    config = recursive_merge(*configs)
    model = get_model(config=config.get("model", {}))
    environment = get_environment(
        config.get("environment", {}),
        default_type="local",
    )
    agent_config: dict[str, Any] = dict(config.get("agent", {}))
    agent_config.pop("agent_class", None)
    return CheckpointAgent(model, environment, **agent_config)


def _write_result(
    path: Path,
    agent: CheckpointAgent | None,
    result: dict,
    *,
    restore_seconds: float | None = None,
    agent_seconds: float | None = None,
    failure_stage: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "exit_status": result.get("exit_status", ""),
                "api_calls": agent.n_calls if agent is not None else None,
                "cost_usd": agent.cost if agent is not None else None,
                "message_count": len(agent.messages) if agent is not None else None,
                "restore_seconds": restore_seconds,
                "agent_seconds": agent_seconds,
                "model_seconds": agent.model_seconds if agent is not None else None,
                "tool_seconds": agent.tool_seconds if agent is not None else None,
                "failure_stage": failure_stage,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("start", "resume", "root"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--sampling-config", default="{}")
    parser.add_argument("--remaining-api-calls", type=int)
    parser.add_argument("--remaining-cost-usd", type=float)
    parser.add_argument("--remaining-wall-seconds", type=float)
    args = parser.parse_args()

    sampling_config = json.loads(args.sampling_config)
    if not isinstance(sampling_config, dict):
        parser.error("--sampling-config must be a JSON object")

    repo_root = find_repo_root()
    startup_untracked = _startup_untracked(repo_root)
    agent: CheckpointAgent | None = None
    restore_seconds = None
    agent_seconds = None
    failure_stage = None
    try:
        if args.phase == "resume":
            if args.checkpoint is None:
                parser.error("--checkpoint is required for resume")
            restore_started = time.monotonic()
            try:
                restore_repository(args.checkpoint, repo_root, clean_target=True)
            except Exception:
                failure_stage = "restore"
                raise
            finally:
                restore_seconds = time.monotonic() - restore_started

        # Restore must see startup artifacts before they are hidden from patch export.
        _exclude_startup_untracked(repo_root, startup_untracked)

        agent = _build_agent(
            config_path=args.config,
            model_name=args.model,
            output_path=args.output,
            repo_root=repo_root,
            sampling_config=sampling_config,
        )

        agent_started = time.monotonic()
        try:
            if args.phase in {"start", "root"}:
                if args.task_file is None:
                    parser.error(f"--task-file is required for {args.phase}")
                if args.remaining_api_calls is not None:
                    agent.config.step_limit = args.remaining_api_calls
                if args.remaining_cost_usd is not None:
                    agent.config.cost_limit = args.remaining_cost_usd
                if args.remaining_wall_seconds is not None:
                    agent.config.wall_time_limit_seconds = math.ceil(
                        args.remaining_wall_seconds
                    )
                    agent._start_time = time.time()
                result = agent.run(args.task_file.read_text(encoding="utf-8"))
                if args.phase == "start" and result.get("exit_status") != "CheckpointPause":
                    raise RuntimeError(
                        "Initial rollout ended before the requested checkpoint pause"
                    )
            else:
                _, agent_state = load_checkpoint(args.checkpoint)
                agent.restore_state(agent_state)
                if args.remaining_api_calls is not None:
                    agent.config.step_limit = agent.n_calls + args.remaining_api_calls
                if args.remaining_cost_usd is not None:
                    agent.config.cost_limit = agent.cost + args.remaining_cost_usd
                if args.remaining_wall_seconds is not None:
                    agent.config.wall_time_limit_seconds = math.ceil(
                        args.remaining_wall_seconds
                    )
                    agent._start_time = time.time()
                result = agent.resume()
        except Exception:
            failure_stage = agent.failure_stage or "agent"
            raise
        finally:
            agent_seconds = time.monotonic() - agent_started
    except Exception as exc:
        _write_result(
            args.result,
            agent,
            {"exit_status": type(exc).__name__},
            restore_seconds=restore_seconds,
            agent_seconds=agent_seconds,
            failure_stage=failure_stage,
        )
        raise

    _write_result(
        args.result,
        agent,
        result,
        restore_seconds=restore_seconds,
        agent_seconds=agent_seconds,
    )


if __name__ == "__main__":
    main()
