from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_trial(job_dir: Path) -> Path:
    """
    Find a normal agent rollout trial.

    A normal rollout must contain agent/trajectory.json.
    """
    candidates = [
        p
        for p in job_dir.iterdir()
        if p.is_dir() and (p / "agent" / "trajectory.json").exists()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one completed trial in {job_dir}, "
            f"found {len(candidates)}"
        )

    return candidates[0]


def find_scored_trial(job_dir: Path) -> Path:
    """
    Find a trial that has been scored by the verifier.

    Regrade jobs do not necessarily contain an agent trajectory,
    so we identify them by verifier/reward.txt instead.
    """
    candidates = [
        p
        for p in job_dir.iterdir()
        if p.is_dir() and (p / "verifier" / "reward.txt").exists()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one scored trial in {job_dir}, "
            f"found {len(candidates)}"
        )

    return candidates[0]


def read_reward(trial_dir: Path) -> float | None:
    path = trial_dir / "verifier" / "reward.txt"

    if not path.exists():
        return None

    text = path.read_text(encoding="utf-8").strip()

    try:
        return float(text)
    except ValueError:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def normalize_step(step: dict[str, Any]) -> dict[str, Any]:
    actions = []

    for call in step.get("tool_calls") or []:
        actions.append(
            {
                "tool_call_id": call.get("tool_call_id"),
                "tool": call.get("function_name"),
                "arguments": call.get("arguments"),
            }
        )

    observations = []

    observation = step.get("observation") or {}

    for result in observation.get("results") or []:
        observations.append(
            {
                "tool_call_id": result.get("source_call_id"),
                "content": result.get("content"),
            }
        )

    metrics = step.get("metrics") or {}

    return {
        "step_id": step.get("step_id"),
        "timestamp": step.get("timestamp"),
        "source": step.get("source"),
        "message": step.get("message"),
        "reasoning": step.get("reasoning_content"),
        "actions": actions,
        "observations": observations,
        "usage": {
            "input_tokens": metrics.get("prompt_tokens", 0),
            "output_tokens": metrics.get("completion_tokens", 0),
            "cached_tokens": metrics.get("cached_tokens", 0),
            "cost_usd": metrics.get("cost_usd"),
        },
    }


def ingest(
    job_dir: Path,
    out_root: Path,
    regrade_job_dir: Path | None = None,
    checkpoint_restore: dict[str, Any] | None = None,
    branching: dict[str, Any] | None = None,
    record_dir: Path | None = None,
    record_filename: str = "run.json",
    run_id: str | None = None,
) -> Path:
    job_dir = job_dir.resolve()
    trial_dir = find_trial(job_dir)

    trajectory_path = trial_dir / "agent" / "trajectory.json"
    patch_path = trial_dir / "agent" / "model.patch"

    trajectory = load_json(trajectory_path)

    rollout_reward = read_reward(trial_dir)

    regrade_reward = None

    if regrade_job_dir is not None:
        regrade_job_dir = regrade_job_dir.resolve()
        regrade_trial_dir = find_scored_trial(regrade_job_dir)
        regrade_reward = read_reward(regrade_trial_dir)

    out_dir = record_dir or (out_root / job_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        trajectory_path,
        out_dir / "trajectory.atif.json",
    )

    if patch_path.exists():
        shutil.copy2(
            patch_path,
            out_dir / "model.patch",
        )

    agent = trajectory.get("agent") or {}
    final_metrics = trajectory.get("final_metrics") or {}

    steps = [
        normalize_step(step)
        for step in trajectory.get("steps") or []
    ]

    run_record = {
        "schema_version": "are-run-v0.1",
        "run_id": run_id or job_dir.name,
        "task_id": trial_dir.name,
        "source": {
            "type": "harbor",
            "job_dir": str(job_dir),
        },
        "agent": {
            "name": agent.get("name"),
            "version": agent.get("version"),
            "model": agent.get("model_name"),
        },
        "result": {
            "rollout_reward": rollout_reward,
            "regrade_reward": regrade_reward,
            "resolved": (
                regrade_reward == 1.0
                if regrade_reward is not None
                else None
            ),
        },
        "metrics": {
            "input_tokens": final_metrics.get("total_prompt_tokens", 0),
            "output_tokens": final_metrics.get("total_completion_tokens", 0),
            "cached_tokens": final_metrics.get("total_cached_tokens", 0),
            "cost_usd": final_metrics.get("total_cost_usd"),
            "total_steps": final_metrics.get("total_steps"),
        },
        "patch": {
            "path": "model.patch" if patch_path.exists() else None,
            "bytes": patch_path.stat().st_size if patch_path.exists() else 0,
            "sha256": sha256_file(patch_path) if patch_path.exists() else None,
        },
        "steps": steps,
    }

    if checkpoint_restore is not None:
        run_record["checkpoint_restore"] = checkpoint_restore

    if branching is not None:
        run_record["branching"] = branching

    output = out_dir / record_filename

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            run_record,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return output


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "job_dir",
        type=Path,
        help="Path to a completed Harbor job",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs"),
        help="Output directory",
    )

    args = parser.parse_args()

    output = ingest(
        args.job_dir,
        args.out,
    )

    print(f"Created: {output}")


if __name__ == "__main__":
    main()
