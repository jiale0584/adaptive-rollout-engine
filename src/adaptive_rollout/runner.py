from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.ingest import ingest


DEFAULT_SWEBENCH_ROOT = Path("~/Projects/SWE-bench_Pro-os").expanduser()


def make_job_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"are-{timestamp}"


def _run_harbor(
    *,
    swebench_root: Path,
    env: dict[str, str],
    task_id: str,
    model: str,
    job_name: str,
    agent: str,
    agent_kwargs: list[str],
    agent_env: list[str] | None = None,
) -> Path:
    command = [
        "harbor",
        "run",
        "-p",
        "v2/tasks",
        "-i",
        task_id,
        "-e",
        "modal",
        "-n",
        "1",
        "-a",
        agent,
        "-m",
        model,
    ]
    for value in agent_kwargs:
        command.extend(("--ak", value))
    for value in agent_env or []:
        command.extend(("--ae", value))
    command.extend(("--allow-agent-host", "api.deepseek.com", "--job-name", job_name))

    subprocess.run(
        command,
        cwd=swebench_root,
        env=env,
        check=True,
    )

    job_dir = swebench_root / "jobs" / job_name
    if not job_dir.exists():
        raise RuntimeError(
            f"Harbor finished but job directory was not found: {job_dir}"
        )
    return job_dir


def _find_checkpoint(job_dir: Path, step: int) -> Path:
    name = f"step-{step:04d}"
    candidates = list(job_dir.glob(f"*/agent/checkpoints/{name}"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one persisted {name} checkpoint in {job_dir}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _find_phase_result(job_dir: Path) -> dict:
    candidates = list(job_dir.glob("*/agent/checkpoint-phase.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one checkpoint phase result in {job_dir}, "
            f"found {len(candidates)}"
        )
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _validate_regrade_replay(job_dir: Path) -> None:
    candidates = list(job_dir.glob("*/agent/replay.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one patch replay result in {job_dir}, found {len(candidates)}"
        )
    replay = json.loads(candidates[0].read_text(encoding="utf-8"))
    if replay.get("apply_rc") != 0:
        raise RuntimeError(
            f"Pristine regrade patch application failed: {replay.get('apply_out', '')}"
        )


def run_checkpoint_continuation(
    *,
    task_id: str,
    model: str,
    job_name: str,
    branch_id: str,
    checkpoint_path: Path,
    checkpoint_step: int,
    checkpoint_manifest: dict[str, Any],
    swebench_root: Path,
    out_root: Path,
    run_root: Path,
    env: dict[str, str],
    agent_env: list[str],
    sampling_config: dict[str, Any] | None = None,
    budget_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run one independently restored continuation and its pristine regrade."""
    pre_calls = checkpoint_manifest.get("agent", {}).get("api_calls")
    pre_cost = checkpoint_manifest.get("agent", {}).get("cost_usd")
    if not isinstance(pre_calls, int) or not isinstance(pre_cost, (int, float)):
        raise RuntimeError("Checkpoint manifest is missing budget state")

    branch_job_name = f"{job_name}-{branch_id}"
    kwargs = [
        "config_file=v2/tooling/configs/mini_toolcall.yaml",
        "phase=resume",
        f"checkpoint_path={checkpoint_path}",
        f"sampling_config={json.dumps(sampling_config or {}, separators=(',', ':'))}",
    ]
    budget = budget_config or {}
    for field in ("remaining_api_calls", "remaining_cost_usd", "remaining_wall_seconds"):
        if budget.get(field) is not None:
            kwargs.append(f"{field}={budget[field]}")

    branch_job_dir = _run_harbor(
        swebench_root=swebench_root,
        env=env,
        task_id=task_id,
        model=model,
        job_name=branch_job_name,
        agent="adaptive_rollout.harbor_agent:CheckpointHarborAgent",
        agent_kwargs=kwargs,
        agent_env=agent_env + [f"ARE_TASK_ID={task_id}", f"ARE_RUN_ID={job_name}"],
    )
    phase_result = _find_phase_result(branch_job_dir)
    regrade_job_name = f"{branch_job_name}-regrade"
    regrade_job_dir = _run_harbor(
        swebench_root=swebench_root,
        env=env,
        task_id=task_id,
        model="replay",
        job_name=regrade_job_name,
        agent="patch_replay:PatchReplayAgent",
        agent_kwargs=[f"source_job=jobs/{branch_job_name}"],
    )
    _validate_regrade_replay(regrade_job_dir)
    checkpoint_restore = {
        "enabled": True,
        "checkpoint_step": checkpoint_step,
        "checkpoint_path": str(checkpoint_path),
        "pre_checkpoint_calls": pre_calls,
        "resumed": True,
        "final_calls": phase_result.get("api_calls"),
    }
    branch_output = ingest(
        branch_job_dir,
        out_root,
        regrade_job_dir=regrade_job_dir,
        checkpoint_restore=checkpoint_restore,
        record_dir=run_root / "branches" / branch_id,
        record_filename="branch.json",
        run_id=branch_id,
    )
    branch_record = json.loads(branch_output.read_text(encoding="utf-8"))
    final_calls = phase_result.get("api_calls")
    final_cost = phase_result.get("cost_usd")
    if not isinstance(final_calls, int) or not isinstance(final_cost, (int, float)):
        raise RuntimeError("Continuation phase result is missing budget state")
    summary = {
        "branch_id": branch_id,
        "harbor_job": branch_job_name,
        "trial_id": branch_record.get("task_id"),
        "first_resumed_api_call": pre_calls + 1,
        "final_api_calls": final_calls,
        "incremental_calls": final_calls - pre_calls,
        "final_cost": final_cost,
        "incremental_cost": final_cost - pre_cost,
        "rollout_reward": branch_record["result"]["rollout_reward"],
        "regrade_reward": branch_record["result"]["regrade_reward"],
        "resolved": branch_record["result"]["resolved"],
        "patch_sha256": branch_record["patch"]["sha256"],
        "termination_reason": phase_result.get("exit_status"),
        "restore_seconds": phase_result.get("restore_seconds"),
        "branch_record_path": str(branch_output),
    }
    return summary, branch_job_dir, regrade_job_dir


def run_rollout(
    *,
    task_id: str,
    model: str,
    job_name: str,
    swebench_root: Path,
    out_root: Path,
    checkpoint_step: int | None = None,
    branches: int = 1,
) -> Path:
    swebench_root = swebench_root.expanduser().resolve()
    out_root = out_root.resolve()

    if not swebench_root.exists():
        raise RuntimeError(
            f"SWE-bench repository not found: {swebench_root}"
        )

    if branches <= 0:
        raise ValueError("branches must be greater than zero")
    if checkpoint_step is None and branches != 1:
        raise ValueError("branches requires checkpoint_step")

    api_key = os.environ.get("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not loaded. "
            "Run: source ~/secrets/adaptive-rollout-engine.env"
        )

    env = os.environ.copy()
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )

    print()
    print(f"Starting rollout: {job_name}")
    print(f"Task:  {task_id}")
    print(f"Model: {model}")
    print()

    checkpoint_metadata = None
    agent_env = ["DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}"]

    if checkpoint_step is None:
        harbor_job_dir = _run_harbor(
            swebench_root=swebench_root,
            env=env,
            task_id=task_id,
            model=model,
            job_name=job_name,
            agent="locked_mini_swe:LockedMiniSwe",
            agent_kwargs=["config_file=v2/tooling/configs/mini_toolcall.yaml"],
            agent_env=agent_env,
        )
    else:
        if checkpoint_step <= 0:
            raise ValueError("checkpoint_step must be greater than zero")

        checkpoint_job_name = f"{job_name}-checkpoint"
        checkpoint_job_dir = _run_harbor(
            swebench_root=swebench_root,
            env=env,
            task_id=task_id,
            model=model,
            job_name=checkpoint_job_name,
            agent="adaptive_rollout.harbor_agent:CheckpointHarborAgent",
            agent_kwargs=[
                "config_file=v2/tooling/configs/mini_toolcall.yaml",
                "phase=start",
                f"checkpoint_step={checkpoint_step}",
            ],
            agent_env=agent_env
            + [f"ARE_TASK_ID={task_id}", f"ARE_RUN_ID={job_name}"],
        )
        persisted_checkpoint = _find_checkpoint(
            checkpoint_job_dir,
            checkpoint_step,
        )
        checkpoint_manifest, _ = load_checkpoint(persisted_checkpoint)
        checkpoint_artifact = (
            out_root
            / job_name
            / "checkpoints"
            / f"step-{checkpoint_step:04d}"
        )
        checkpoint_artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(persisted_checkpoint, checkpoint_artifact)

        if branches > 1:
            pre_calls = checkpoint_manifest.get("agent", {}).get("api_calls")
            pre_cost = checkpoint_manifest.get("agent", {}).get("cost_usd")
            if not isinstance(pre_calls, int) or not isinstance(
                pre_cost, (int, float)
            ):
                raise RuntimeError("Checkpoint manifest is missing budget state")

            run_root = out_root / job_name
            branch_runs: list[tuple[Path, Path]] = []
            branch_summaries = []

            for index in range(branches):
                branch_id = f"branch-{index:03d}"
                summary, branch_job_dir, regrade_job_dir = (
                    run_checkpoint_continuation(
                        task_id=task_id,
                        model=model,
                        job_name=job_name,
                        branch_id=branch_id,
                        checkpoint_path=checkpoint_artifact,
                        checkpoint_step=checkpoint_step,
                        checkpoint_manifest=checkpoint_manifest,
                        swebench_root=swebench_root,
                        out_root=out_root,
                        run_root=run_root,
                        env=env,
                        agent_env=agent_env,
                    )
                )
                branch_summaries.append(summary)
                branch_runs.append((branch_job_dir, regrade_job_dir))

            checkpoint_metadata = {
                "enabled": True,
                "checkpoint_step": checkpoint_step,
                "checkpoint_path": str(
                    Path("checkpoints") / f"step-{checkpoint_step:04d}"
                ),
                "pre_checkpoint_calls": pre_calls,
                "resumed": True,
                "final_calls": branch_summaries[0]["final_api_calls"],
            }
            branching = {
                "enabled": True,
                "checkpoint_step": checkpoint_step,
                "num_branches": branches,
                "sampling": {
                    "temperature": None,
                    "source": "DeepSeek provider default",
                },
                "branches": branch_summaries,
            }
            output = ingest(
                branch_runs[0][0],
                out_root,
                regrade_job_dir=branch_runs[0][1],
                checkpoint_restore=checkpoint_metadata,
                branching=branching,
                record_dir=run_root,
                run_id=job_name,
            )

            print()
            print("Branched rollout captured successfully.")
            print(f"Run record: {output}")
            return output

        harbor_job_dir = _run_harbor(
            swebench_root=swebench_root,
            env=env,
            task_id=task_id,
            model=model,
            job_name=job_name,
            agent="adaptive_rollout.harbor_agent:CheckpointHarborAgent",
            agent_kwargs=[
                "config_file=v2/tooling/configs/mini_toolcall.yaml",
                "phase=resume",
                f"checkpoint_path={checkpoint_artifact}",
            ],
            agent_env=agent_env
            + [f"ARE_TASK_ID={task_id}", f"ARE_RUN_ID={job_name}"],
        )
        phase_result = _find_phase_result(harbor_job_dir)
        checkpoint_metadata = {
            "enabled": True,
            "checkpoint_step": checkpoint_step,
            "checkpoint_path": str(
                Path("checkpoints") / f"step-{checkpoint_step:04d}"
            ),
            "pre_checkpoint_calls": checkpoint_manifest.get("agent", {}).get(
                "api_calls"
            ),
            "resumed": True,
            "final_calls": phase_result.get("api_calls"),
        }

    regrade_job_name = f"{job_name}-regrade"

    print()
    print("Starting pristine regrade...")
    print()

    regrade_job_dir = _run_harbor(
        swebench_root=swebench_root,
        env=env,
        task_id=task_id,
        model="replay",
        job_name=regrade_job_name,
        agent="patch_replay:PatchReplayAgent",
        agent_kwargs=[f"source_job=jobs/{job_name}"],
    )

    output = ingest(
        harbor_job_dir,
        out_root,
        regrade_job_dir=regrade_job_dir,
        checkpoint_restore=checkpoint_metadata,
    )

    print()
    print("Rollout captured successfully.")
    print(f"Run record: {output}")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and capture a coding-agent rollout."
    )

    parser.add_argument(
        "--task",
        required=True,
        help="SWE-bench Pro V2 task instance id",
    )

    parser.add_argument(
        "--model",
        default="deepseek/deepseek-flash",
        help="Model backend",
    )

    parser.add_argument(
        "--job-name",
        default=None,
        help="Optional Harbor job name",
    )

    parser.add_argument(
        "--swebench-root",
        type=Path,
        default=DEFAULT_SWEBENCH_ROOT,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs"),
    )

    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Pause at this API call, then restore and resume in a fresh sandbox",
    )

    parser.add_argument(
        "--branches",
        type=int,
        default=1,
        help="Number of independent continuations from the checkpoint",
    )

    args = parser.parse_args()

    run_rollout(
        task_id=args.task,
        model=args.model,
        job_name=args.job_name or make_job_name(),
        swebench_root=args.swebench_root,
        out_root=args.out,
        checkpoint_step=args.checkpoint_step,
        branches=args.branches,
    )


if __name__ == "__main__":
    main()
