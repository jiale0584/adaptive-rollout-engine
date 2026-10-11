from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.ingest import (
    find_scored_trial,
    find_trial,
    ingest,
    read_reward,
    sha256_file,
)


DEFAULT_SWEBENCH_ROOT = Path("~/Projects/SWE-bench_Pro-os").expanduser()
DEFAULT_SANDBOX_PROVIDER = "modal"
SUPPORTED_SANDBOX_PROVIDERS = {"modal", "e2b", "alibaba-e2b"}
HARBOR_ENVIRONMENTS = {
    "modal": "modal",
    "e2b": "e2b",
    "alibaba-e2b": "adaptive_rollout.alibaba_e2b:AlibabaE2BEnvironment",
}


class ContinuationFailure(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        stage: str,
        recoverable: bool,
        partial: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.recoverable = recoverable
        self.partial = partial or {}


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
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
    timeout_seconds: float | None = None,
) -> Path:
    command = [
        "harbor",
        "run",
        "-p",
        "v2/tasks",
        "-i",
        task_id,
        "-e",
        HARBOR_ENVIRONMENTS[sandbox_provider],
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
        timeout=(max(1, math.ceil(timeout_seconds)) if timeout_seconds is not None else None),
    )

    job_dir = swebench_root / "jobs" / job_name
    if not job_dir.exists():
        raise RuntimeError(
            f"Harbor finished but job directory was not found: {job_dir}"
        )
    return job_dir


def validate_sandbox_provider(provider: str, env: dict[str, str]) -> None:
    if provider not in SUPPORTED_SANDBOX_PROVIDERS:
        raise ValueError(
            f"Unsupported sandbox provider {provider!r}; expected one of "
            f"{sorted(SUPPORTED_SANDBOX_PROVIDERS)}"
        )
    if provider in {"e2b", "alibaba-e2b"}:
        missing = [
            name
            for name in ("E2B_API_KEY", "E2B_API_URL", "E2B_DOMAIN")
            if not env.get(name)
        ]
        if missing:
            raise RuntimeError(
                "Alibaba Agent Sandbox via E2B requires: " + ", ".join(missing)
            )


def _find_checkpoint(job_dir: Path, step: int) -> Path:
    name = f"step-{step:04d}"
    candidates = list(job_dir.glob(f"*/agent/checkpoints/{name}"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one persisted {name} checkpoint in {job_dir}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def extract_root_prefix_checkpoints(
    job_dir: Path,
    *,
    task_id: str,
    root_action_id: str,
    final_api_calls: int,
    destination_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Persist valid internal agent-step states from one completed Root trajectory."""
    legal: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    candidates = sorted(job_dir.glob("*/agent/checkpoints/step-*"))
    for source in candidates:
        reason = None
        try:
            step = int(source.name.removeprefix("step-"))
        except ValueError:
            step = -1
            reason = "invalid_step_directory"
        manifest: dict[str, Any] | None = None
        state: dict[str, Any] | None = None
        if reason is None:
            try:
                manifest, state = load_checkpoint(source)
            except Exception as exc:
                reason = f"invalid_checkpoint:{type(exc).__name__}"
        if reason is None and manifest is not None:
            if manifest.get("task_id") != task_id:
                reason = "task_mismatch"
            elif int(manifest.get("step", -1)) != step:
                reason = "manifest_step_mismatch"
            elif int((manifest.get("agent") or {}).get("api_calls", -1)) != step:
                reason = "agent_call_count_mismatch"
            elif step <= 0 or step >= final_api_calls:
                reason = "not_internal_prefix"
        if reason is None and state is not None:
            messages = state.get("messages") or []
            if messages and str(messages[-1].get("role", "")).lower() == "exit":
                reason = "terminal_agent_state"
        if reason is not None:
            rejected.append({"source_path": str(source), "step": step, "reason": reason})
            continue

        assert manifest is not None
        destination = destination_root / root_action_id / source.name
        if destination.exists():
            existing, _ = load_checkpoint(destination)
            if existing != manifest:
                raise RuntimeError(f"Extracted checkpoint destination differs: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        from adaptive_rollout.dataset import checkpoint_fingerprint

        legal.append(
            {
                "prefix_occurrence_id": f"{root_action_id}:{source.name}",
                "root_action_id": root_action_id,
                "step": step,
                "path": str(destination),
                "checkpoint_fingerprint": checkpoint_fingerprint(manifest),
                "run_id": manifest.get("run_id"),
                "consumed_model_calls": int(manifest["agent"]["api_calls"]),
                "consumed_model_cost_usd": float(manifest["agent"]["cost_usd"]),
            }
        )
    return legal, rejected


def _find_phase_result(job_dir: Path) -> dict:
    candidates = list(job_dir.glob("*/agent/checkpoint-phase.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one checkpoint phase result in {job_dir}, "
            f"found {len(candidates)}"
        )
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _first_effective_modification(job_dir: Path, pre_calls: int) -> dict[str, Any] | None:
    checkpoints = list(job_dir.glob("*/agent/checkpoints/step-*"))
    for checkpoint in sorted(checkpoints, key=lambda path: path.name):
        try:
            absolute_call = int(checkpoint.name.removeprefix("step-"))
        except ValueError:
            continue
        if absolute_call <= pre_calls:
            continue
        status_path = checkpoint / "git_status.txt"
        status = (
            status_path.read_text(encoding="utf-8", errors="replace").strip()
            if status_path.exists()
            else ""
        )
        staged = checkpoint / "staged.patch"
        unstaged = checkpoint / "unstaged.patch"
        if status or (staged.exists() and staged.stat().st_size) or (
            unstaged.exists() and unstaged.stat().st_size
        ):
            return {
                "absolute_api_call": absolute_call,
                "suffix_api_call": absolute_call - pre_calls,
                "git_status": status.splitlines(),
            }
    return None


def _validate_regrade_replay(job_dir: Path) -> float:
    candidates = list(job_dir.glob("*/agent/replay.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one patch replay result in {job_dir}, found {len(candidates)}"
        )
    replay = json.loads(candidates[0].read_text(encoding="utf-8"))
    empty_patch = "patch" in replay and replay["patch"] is None
    if not empty_patch and replay.get("normalize_rc", 0) != 0:
        raise RuntimeError(
            "Pristine regrade repository normalization failed: "
            f"{replay.get('normalize_out', '')}"
        )
    if not empty_patch and replay.get("apply_rc") != 0:
        raise RuntimeError(
            f"Pristine regrade patch application failed: {replay.get('apply_out', '')}"
        )
    verifier_stderr = list(job_dir.glob("*/verifier/run-script-stderr.txt"))
    if len(verifier_stderr) == 1:
        stderr = verifier_stderr[0].read_text(encoding="utf-8", errors="replace")
        if "command not found" in stderr:
            raise RuntimeError(
                "Pristine regrade verifier could not start a required command: "
                + stderr.strip()
            )
    reward = read_reward(find_scored_trial(job_dir))
    if not isinstance(reward, (int, float)):
        raise RuntimeError("Pristine regrade completed without a numeric reward")
    return float(reward)


def _validate_rollout_artifacts(job_dir: Path) -> dict[str, Any]:
    try:
        trial_dir = find_trial(job_dir)
        trajectory_path = trial_dir / "agent" / "trajectory.json"
        patch_path = trial_dir / "agent" / "model.patch"
        if not patch_path.exists():
            raise RuntimeError(f"Canonical model patch was not found: {patch_path}")
        json.loads(trajectory_path.read_text(encoding="utf-8"))
        phase_result = _find_phase_result(job_dir)
        final_calls = phase_result.get("api_calls")
        final_cost = phase_result.get("cost_usd")
        if not isinstance(final_calls, int) or not isinstance(final_cost, (int, float)):
            raise RuntimeError("Continuation phase result is missing budget state")
    except ContinuationFailure:
        raise
    except Exception as exc:
        raise ContinuationFailure(
            str(exc),
            stage="artifact_retrieval_failure",
            recoverable=False,
        ) from exc
    return {
        "patch_sha256": sha256_file(patch_path),
        "phase_result": phase_result,
    }


def _restore_failed_before_model_usage(job_dir: Path) -> bool:
    phase_paths = list(job_dir.glob("*/agent/checkpoint-phase.json"))
    if len(phase_paths) != 1:
        return False
    try:
        phase = json.loads(phase_paths[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return phase.get("failure_stage") == "restore" and phase.get("api_calls") is None


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_rollout_state(
    path: Path,
    *,
    task_id: str,
    branch_id: str,
    experiment_identity: str | None,
    checkpoint_fingerprint: str | None,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContinuationFailure(
            f"Invalid rollout state file {path}: {exc}",
            stage="artifact_retrieval_failure",
            recoverable=False,
        ) from exc
    for field, expected in (
        ("task_id", task_id),
        ("branch_id", branch_id),
        ("experiment_identity", experiment_identity),
        ("checkpoint_fingerprint", checkpoint_fingerprint),
    ):
        if expected is not None and state.get(field) != expected:
            raise ContinuationFailure(
                f"Rollout state {field} does not match the requested continuation",
                stage="artifact_retrieval_failure",
                recoverable=False,
            )
    artifacts = _validate_rollout_artifacts(Path(state.get("job_dir", "")))
    if artifacts["patch_sha256"] != state.get("patch_sha256"):
        raise ContinuationFailure(
            "Persisted rollout patch hash no longer matches its state file",
            stage="artifact_retrieval_failure",
            recoverable=False,
        )
    state["artifacts"] = artifacts
    return state


def plan_checkpoint_preparation(
    *,
    task_id: str,
    checkpoint_steps: list[int],
    swebench_root: Path,
    out_root: Path,
    model: str,
    sampling_config: dict[str, Any],
    prefix_cost_usd: float | None = None,
    prefix_wall_seconds: float | None = None,
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
) -> dict[str, Any]:
    steps = sorted(set(checkpoint_steps))
    if not steps or any(step <= 0 for step in steps):
        raise ValueError("checkpoint_steps must contain positive integers")
    if prefix_cost_usd is not None and prefix_cost_usd <= 0:
        raise ValueError("prefix_cost_usd must be greater than zero")
    if prefix_wall_seconds is not None and prefix_wall_seconds <= 0:
        raise ValueError("prefix_wall_seconds must be greater than zero")
    swebench_root = swebench_root.expanduser().resolve()
    task_dir = swebench_root / "v2" / "tasks" / task_id
    if not task_dir.is_dir():
        raise RuntimeError(f"SWE-bench task not found: {task_dir}")
    checkpoint_root = out_root.expanduser().resolve() / task_id
    return {
        "task_id": task_id,
        "model": model,
        "sampling_config": sampling_config,
        "checkpoint_steps": steps,
        "stop_after_step": steps[-1],
        "maximum_prefix_api_calls": steps[-1],
        "maximum_prefix_cost_usd": prefix_cost_usd,
        "maximum_prefix_wall_seconds": prefix_wall_seconds,
        "sandbox_provider": sandbox_provider,
        "sandbox_jobs": 1,
        "checkpoint_root": str(checkpoint_root),
        "checkpoints": [
            str(checkpoint_root / f"step-{step:04d}") for step in steps
        ],
    }


def prepare_checkpoints(
    *,
    task_id: str,
    checkpoint_steps: list[int],
    model: str,
    job_name: str,
    swebench_root: Path,
    out_root: Path,
    sampling_config: dict[str, Any],
    prefix_cost_usd: float | None = None,
    prefix_wall_seconds: float | None = None,
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
) -> Path:
    plan = plan_checkpoint_preparation(
        task_id=task_id,
        checkpoint_steps=checkpoint_steps,
        swebench_root=swebench_root,
        out_root=out_root,
        model=model,
        sampling_config=sampling_config,
        prefix_cost_usd=prefix_cost_usd,
        prefix_wall_seconds=prefix_wall_seconds,
        sandbox_provider=sandbox_provider,
    )
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not loaded. "
            "Run: set -a; source ~/secrets.env; set +a"
        )
    swebench_root = swebench_root.expanduser().resolve()
    checkpoint_root = Path(plan["checkpoint_root"])
    env = os.environ.copy()
    validate_sandbox_provider(sandbox_provider, env)
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )
    checkpoint_job_name = f"{job_name}-checkpoint"
    preparation_started = time.monotonic()
    try:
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
                f"checkpoint_step={plan['stop_after_step']}",
                "checkpoint_every=1",
                f"sampling_config={json.dumps(sampling_config, separators=(',', ':'))}",
                f"remaining_api_calls={plan['maximum_prefix_api_calls']}",
                *(
                    [f"remaining_cost_usd={prefix_cost_usd}"]
                    if prefix_cost_usd is not None
                    else []
                ),
                *(
                    [f"remaining_wall_seconds={prefix_wall_seconds}"]
                    if prefix_wall_seconds is not None
                    else []
                ),
            ],
            agent_env=[
                "DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}",
                f"ARE_TASK_ID={task_id}",
                f"ARE_RUN_ID={job_name}",
            ],
            sandbox_provider=sandbox_provider,
        )
    except Exception:
        checkpoint_job_dir = swebench_root / "jobs" / checkpoint_job_name
        for step in plan["checkpoint_steps"]:
            _find_checkpoint(checkpoint_job_dir, step)

    persisted_checkpoints = []
    for step in plan["checkpoint_steps"]:
        persisted = _find_checkpoint(checkpoint_job_dir, step)
        manifest, _ = load_checkpoint(persisted)
        if manifest.get("task_id") != task_id or int(manifest.get("step", -1)) != step:
            raise RuntimeError(f"Checkpoint identity mismatch at step {step}")
        persisted_checkpoints.append((step, persisted, manifest))

    if checkpoint_root.exists() and not (checkpoint_root / "preparation.json").exists():
        archive = checkpoint_root.with_name(
            f"{checkpoint_root.name}.incomplete-{hashlib.sha256(job_name.encode()).hexdigest()[:10]}"
        )
        if archive.exists():
            raise RuntimeError(f"Incomplete checkpoint archive already exists: {archive}")
        checkpoint_root.replace(archive)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    prepared = []
    for step, persisted, manifest in persisted_checkpoints:
        destination = checkpoint_root / f"step-{step:04d}"
        if destination.exists():
            existing, _ = load_checkpoint(destination)
            if existing != manifest:
                raise RuntimeError(f"Checkpoint destination already differs: {destination}")
        else:
            shutil.copytree(persisted, destination)
        prepared.append({"step": step, "path": str(destination)})

    end_to_end_wall_seconds = time.monotonic() - preparation_started
    final_manifest, _ = load_checkpoint(Path(prepared[-1]["path"]))
    observed_cost = float((final_manifest.get("agent") or {}).get("cost_usd", 0.0))
    if prefix_cost_usd is not None and observed_cost > prefix_cost_usd:
        raise RuntimeError("Checkpoint prefix exceeded its model-cost protocol budget")
    if prefix_wall_seconds is not None and end_to_end_wall_seconds > prefix_wall_seconds:
        raise RuntimeError("Checkpoint prefix exceeded its end-to-end wall protocol budget")

    manifest_path = checkpoint_root / "preparation.json"
    _write_json_atomic(
        manifest_path,
        {
            **plan,
            "status": "completed",
            "harbor_job": checkpoint_job_name,
            "end_to_end_wall_seconds": end_to_end_wall_seconds,
            "observed_model_cost_usd": observed_cost,
            "checkpoints": prepared,
        },
    )
    return manifest_path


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
    continuation_state_path: Path | None = None,
    experiment_identity: str | None = None,
    checkpoint_fingerprint: str | None = None,
    regrade_exclude_paths: list[str] | None = None,
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
) -> tuple[dict[str, Any], Path, Path]:
    """Run one independently restored continuation and its pristine regrade."""
    pre_calls = checkpoint_manifest.get("agent", {}).get("api_calls")
    pre_cost = checkpoint_manifest.get("agent", {}).get("cost_usd")
    if not isinstance(pre_calls, int) or not isinstance(pre_cost, (int, float)):
        raise RuntimeError("Checkpoint manifest is missing budget state")

    state = (
        _load_rollout_state(
            continuation_state_path,
            task_id=task_id,
            branch_id=branch_id,
            experiment_identity=experiment_identity,
            checkpoint_fingerprint=checkpoint_fingerprint,
        )
        if continuation_state_path is not None
        else None
    )
    branch_job_name = f"{job_name}-{branch_id}"
    regrade_only_retry = state is not None
    kwargs = [
        "config_file=v2/tooling/configs/mini_toolcall.yaml",
        "phase=resume",
        f"checkpoint_path={checkpoint_path}",
        f"sampling_config={json.dumps(sampling_config or {}, separators=(',', ':'))}",
    ]
    budget = budget_config or {}
    total_wall_seconds = float(
        budget.get("total_wall_seconds")
        or budget.get("remaining_wall_seconds")
        or 0.0
    )
    action_deadline = (
        time.monotonic()
        + max(
            0.0,
            total_wall_seconds
            - float((state or {}).get("rollout_wall_seconds", 0.0))
            - float(budget.get("prior_retry_wall_seconds") or 0.0),
        )
        if total_wall_seconds > 0
        else None
    )

    def harbor_timeout() -> float | None:
        if action_deadline is None:
            return None
        remaining_wall = action_deadline - time.monotonic()
        if remaining_wall <= 0:
            raise ContinuationFailure(
                "Action wall budget was exhausted before Harbor launch",
                stage="wall_budget_exhausted",
                recoverable=False,
            )
        return remaining_wall

    for field in ("remaining_api_calls", "remaining_cost_usd", "remaining_wall_seconds"):
        if budget.get(field) is not None:
            kwargs.append(f"{field}={budget[field]}")

    if state is None:
        rollout_started = time.monotonic()
        artifacts = None
        reused_existing_rollout = False
        existing_job_dir = swebench_root / "jobs" / branch_job_name
        try:
            artifacts = _validate_rollout_artifacts(existing_job_dir)
        except ContinuationFailure:
            pass
        else:
            branch_job_dir = existing_job_dir
            reused_existing_rollout = True
        try:
            if artifacts is None:
                branch_job_dir = _run_harbor(
                    swebench_root=swebench_root,
                    env=env,
                    task_id=task_id,
                    model=model,
                    job_name=branch_job_name,
                    agent="adaptive_rollout.harbor_agent:CheckpointHarborAgent",
                    agent_kwargs=kwargs,
                    agent_env=agent_env
                    + [f"ARE_TASK_ID={task_id}", f"ARE_RUN_ID={job_name}"],
                    sandbox_provider=sandbox_provider,
                    timeout_seconds=harbor_timeout(),
                )
        except Exception as exc:
            failed_job_dir = swebench_root / "jobs" / branch_job_name
            try:
                artifacts = _validate_rollout_artifacts(failed_job_dir)
            except ContinuationFailure:
                restore_failed = _restore_failed_before_model_usage(failed_job_dir)
                has_trajectory = failed_job_dir.exists() and any(
                    failed_job_dir.glob("*/agent/trajectory.json")
                )
                stage = (
                    "artifact_retrieval_failure"
                    if has_trajectory and not restore_failed
                    else "rollout_execution_failure"
                )
                raise ContinuationFailure(
                    str(exc),
                    stage=stage,
                    recoverable=restore_failed or not has_trajectory,
                    partial={
                        "rollout_wall_seconds": time.monotonic() - rollout_started
                    },
                ) from exc
            branch_job_dir = failed_job_dir
        if reused_existing_rollout:
            job_result = json.loads(
                (branch_job_dir / "result.json").read_text(encoding="utf-8")
            )
            started = datetime.fromisoformat(
                str(job_result["started_at"]).replace("Z", "+00:00")
            )
            finished = datetime.fromisoformat(
                str(job_result.get("finished_at") or job_result["updated_at"]).replace(
                    "Z", "+00:00"
                )
            )
            if started.tzinfo is None:
                started = started.astimezone()
            if finished.tzinfo is None:
                finished = finished.astimezone()
            rollout_seconds = max(0.0, (finished - started).total_seconds())
        else:
            rollout_seconds = time.monotonic() - rollout_started
        if artifacts is None:
            try:
                artifacts = _validate_rollout_artifacts(branch_job_dir)
            except ContinuationFailure as exc:
                if _restore_failed_before_model_usage(branch_job_dir):
                    raise ContinuationFailure(
                        str(exc),
                        stage="rollout_execution_failure",
                        recoverable=True,
                        partial={"rollout_wall_seconds": rollout_seconds},
                    ) from exc
                raise
        state = {
            "schema_version": "are-rollout-state-v0.1",
            "status": "rollout_complete",
            "experiment_identity": experiment_identity,
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "task_id": task_id,
            "branch_id": branch_id,
            "harbor_job": branch_job_name,
            "job_dir": str(branch_job_dir),
            "patch_sha256": artifacts["patch_sha256"],
            "rollout_wall_seconds": rollout_seconds,
        }
        if continuation_state_path is not None:
            _write_json_atomic(continuation_state_path, state)
    else:
        branch_job_name = state["harbor_job"]
        branch_job_dir = Path(state["job_dir"])
        artifacts = state.get("artifacts") or _validate_rollout_artifacts(branch_job_dir)

    phase_result = artifacts["phase_result"]
    regrade_job_name = f"{job_name}-{branch_id}-regrade"
    regrade_started = time.monotonic()
    regrade_agent = "patch_replay:PatchReplayAgent"
    regrade_kwargs = [f"source_job=jobs/{branch_job_name}"]
    if regrade_exclude_paths:
        regrade_agent = "adaptive_rollout.patch_replay_agent:FilteredPatchReplayAgent"
        regrade_kwargs.append(
            "exclude_paths="
            + json.dumps(regrade_exclude_paths, separators=(",", ":"))
        )
    try:
        existing_regrade_dir = swebench_root / "jobs" / regrade_job_name
        try:
            _validate_regrade_replay(existing_regrade_dir)
        except Exception:
            regrade_job_dir = _run_harbor(
                swebench_root=swebench_root,
                env=env,
                task_id=task_id,
                model="replay",
                job_name=regrade_job_name,
                agent=regrade_agent,
                agent_kwargs=regrade_kwargs,
                sandbox_provider=sandbox_provider,
                timeout_seconds=harbor_timeout(),
            )
            _validate_regrade_replay(regrade_job_dir)
        else:
            regrade_job_dir = existing_regrade_dir
    except Exception as exc:
        raise ContinuationFailure(
            str(exc),
            stage="regrade_failure",
            recoverable=True,
            partial={
                "rollout_complete": True,
                "harbor_job": branch_job_name,
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": state["rollout_wall_seconds"],
                "regrade_wall_seconds": time.monotonic() - regrade_started,
                "incremental_calls": phase_result["api_calls"] - pre_calls,
                "incremental_cost": phase_result["cost_usd"] - pre_cost,
            },
        ) from exc
    regrade_seconds = time.monotonic() - regrade_started
    checkpoint_restore = {
        "enabled": True,
        "checkpoint_step": checkpoint_step,
        "checkpoint_path": str(checkpoint_path),
        "pre_checkpoint_calls": pre_calls,
        "resumed": True,
        "final_calls": phase_result.get("api_calls"),
    }
    try:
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
        if not isinstance(final_calls, int) or not isinstance(
            final_cost, (int, float)
        ):
            raise RuntimeError("Continuation phase result is missing budget state")
    except Exception as exc:
        raise ContinuationFailure(
            str(exc),
            stage="artifact_retrieval_failure",
            recoverable=True,
            partial={
                "rollout_complete": True,
                "regrade_complete": True,
                "harbor_job": branch_job_name,
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": state["rollout_wall_seconds"],
                "regrade_wall_seconds": regrade_seconds,
            },
        ) from exc
    summary = {
        "branch_id": branch_id,
        "harbor_job": branch_job_name,
        "sandbox_provider": sandbox_provider,
        "trial_id": branch_record.get("task_id"),
        "first_resumed_api_call": pre_calls + 1,
        "final_api_calls": final_calls,
        "incremental_calls": final_calls - pre_calls,
        "final_cost": final_cost,
        "incremental_cost": final_cost - pre_cost,
        "first_effective_modification": _first_effective_modification(
            branch_job_dir, pre_calls
        ),
        "rollout_reward": branch_record["result"]["rollout_reward"],
        "regrade_reward": branch_record["result"]["regrade_reward"],
        "resolved": branch_record["result"]["resolved"],
        "patch_sha256": branch_record["patch"]["sha256"],
        "termination_reason": phase_result.get("exit_status"),
        "restore_seconds": phase_result.get("restore_seconds"),
        "timing": {
            "rollout_wall_seconds": state["rollout_wall_seconds"],
            "restore_seconds": phase_result.get("restore_seconds"),
            "agent_seconds": phase_result.get("agent_seconds"),
            "model_seconds": phase_result.get("model_seconds"),
            "tool_seconds": phase_result.get("tool_seconds"),
            "patch_export_seconds": phase_result.get("patch_export_seconds"),
            "sandbox_and_harbor_overhead_seconds": max(
                0.0,
                float(state["rollout_wall_seconds"])
                - float(phase_result.get("restore_seconds") or 0.0)
                - float(phase_result.get("agent_seconds") or 0.0)
                - float(phase_result.get("patch_export_seconds") or 0.0),
            ),
            "regrade_wall_seconds": regrade_seconds,
        },
        "regrade_only_retry": regrade_only_retry,
        "branch_record_path": str(branch_output),
    }
    return summary, branch_job_dir, regrade_job_dir


def run_root_rollout(
    *,
    task_id: str,
    model: str,
    job_name: str,
    run_id: str,
    swebench_root: Path,
    out_root: Path,
    run_root: Path,
    env: dict[str, str],
    agent_env: list[str],
    sampling_config: dict[str, Any] | None = None,
    budget_config: dict[str, Any] | None = None,
    rollout_state_path: Path | None = None,
    experiment_identity: str | None = None,
    checkpoint_every: int = 0,
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
) -> tuple[dict[str, Any], Path, Path]:
    """Run one budgeted rollout from the pristine task root and regrade it."""
    root_identity = f"root:{task_id}"
    state = (
        _load_rollout_state(
            rollout_state_path,
            task_id=task_id,
            branch_id=run_id,
            experiment_identity=experiment_identity,
            checkpoint_fingerprint=root_identity,
        )
        if rollout_state_path is not None
        else None
    )
    rollout_job_name = f"{job_name}-{run_id}"
    regrade_only_retry = state is not None
    launch_state_path = (
        rollout_state_path.with_suffix(".launch.json")
        if rollout_state_path is not None
        else None
    )
    kwargs = [
        "config_file=v2/tooling/configs/mini_toolcall.yaml",
        "phase=root",
        f"sampling_config={json.dumps(sampling_config or {}, separators=(',', ':'))}",
    ]
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every cannot be negative")
    if checkpoint_every:
        kwargs.append(f"checkpoint_every={checkpoint_every}")
    budget = budget_config or {}
    total_wall_seconds = float(
        budget.get("total_wall_seconds")
        or budget.get("remaining_wall_seconds")
        or 0.0
    )
    action_deadline = (
        time.monotonic()
        + max(
            0.0,
            total_wall_seconds
            - float((state or {}).get("rollout_wall_seconds", 0.0))
            - float(budget.get("prior_retry_wall_seconds") or 0.0),
        )
        if total_wall_seconds > 0
        else None
    )

    def harbor_timeout() -> float | None:
        if action_deadline is None:
            return None
        remaining_wall = action_deadline - time.monotonic()
        if remaining_wall <= 0:
            raise ContinuationFailure(
                "Action wall budget was exhausted before Harbor launch",
                stage="wall_budget_exhausted",
                recoverable=False,
            )
        return remaining_wall

    for field in ("remaining_api_calls", "remaining_cost_usd", "remaining_wall_seconds"):
        if budget.get(field) is not None:
            kwargs.append(f"{field}={budget[field]}")

    if state is None:
        if launch_state_path is not None and launch_state_path.exists():
            launch = json.loads(launch_state_path.read_text(encoding="utf-8"))
            for field, expected in (
                ("task_id", task_id),
                ("branch_id", run_id),
                ("experiment_identity", experiment_identity),
            ):
                if launch.get(field) != expected:
                    raise ContinuationFailure(
                        f"Root launch journal {field} does not match the requested action",
                        stage="artifact_retrieval_failure",
                        recoverable=False,
                    )
            rollout_job_name = str(launch["harbor_job"])
            rollout_job_dir = Path(launch["job_dir"])
            try:
                artifacts = _validate_rollout_artifacts(rollout_job_dir)
            except ContinuationFailure as exc:
                elapsed = max(0.0, time.time() - float(launch["started_at_epoch"]))
                raise ContinuationFailure(
                    "An interrupted Root launch has no complete reusable artifacts; "
                    "refusing to risk a duplicate paid rollout",
                    stage="ambiguous_rollout_failure",
                    recoverable=False,
                    partial={
                        "rollout_wall_seconds": elapsed,
                        "incremental_calls": int(budget.get("remaining_api_calls") or 0),
                        "incremental_cost": float(budget.get("remaining_cost_usd") or 0.0),
                        "usage_accounting": "conservative_reservation",
                    },
                ) from exc
            rollout_seconds = max(
                0.0, time.time() - float(launch["started_at_epoch"])
            )
            state = {
                "schema_version": "are-rollout-state-v0.1",
                "status": "rollout_complete",
                "experiment_identity": experiment_identity,
                "checkpoint_fingerprint": root_identity,
                "task_id": task_id,
                "branch_id": run_id,
                "harbor_job": rollout_job_name,
                "job_dir": str(rollout_job_dir),
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": rollout_seconds,
            }
            if rollout_state_path is not None:
                _write_json_atomic(rollout_state_path, state)
            launch_state_path.unlink(missing_ok=True)

        if state is not None:
            regrade_only_retry = True
        else:
            rollout_job_dir = swebench_root / "jobs" / rollout_job_name
            if launch_state_path is not None:
                _write_json_atomic(
                    launch_state_path,
                    {
                        "schema_version": "are-root-launch-v0.1",
                        "experiment_identity": experiment_identity,
                        "task_id": task_id,
                        "branch_id": run_id,
                        "harbor_job": rollout_job_name,
                        "job_dir": str(rollout_job_dir),
                        "started_at": datetime.now(timezone.utc).isoformat(),
                        "started_at_epoch": time.time(),
                    },
                )

        if state is None:
            rollout_started = time.monotonic()
            artifacts = None
            try:
                rollout_job_dir = _run_harbor(
                    swebench_root=swebench_root,
                    env=env,
                    task_id=task_id,
                    model=model,
                    job_name=rollout_job_name,
                    agent="adaptive_rollout.harbor_agent:CheckpointHarborAgent",
                    agent_kwargs=kwargs,
                    agent_env=agent_env
                    + [f"ARE_TASK_ID={task_id}", f"ARE_RUN_ID={job_name}"],
                    sandbox_provider=sandbox_provider,
                    timeout_seconds=harbor_timeout(),
                )
            except Exception as exc:
                failed_job_dir = swebench_root / "jobs" / rollout_job_name
                try:
                    artifacts = _validate_rollout_artifacts(failed_job_dir)
                except ContinuationFailure:
                    raise ContinuationFailure(
                        "Root launch failed without complete artifacts; refusing to risk "
                        f"a duplicate paid rollout: {exc}",
                        stage="ambiguous_rollout_failure",
                        recoverable=False,
                        partial={
                            "rollout_wall_seconds": time.monotonic() - rollout_started,
                            "incremental_calls": int(
                                budget.get("remaining_api_calls") or 0
                            ),
                            "incremental_cost": float(
                                budget.get("remaining_cost_usd") or 0.0
                            ),
                            "usage_accounting": "conservative_reservation",
                        },
                    ) from exc
                rollout_job_dir = failed_job_dir
            rollout_seconds = time.monotonic() - rollout_started
            if artifacts is None:
                artifacts = _validate_rollout_artifacts(rollout_job_dir)
            state = {
                "schema_version": "are-rollout-state-v0.1",
                "status": "rollout_complete",
                "experiment_identity": experiment_identity,
                "checkpoint_fingerprint": root_identity,
                "task_id": task_id,
                "branch_id": run_id,
                "harbor_job": rollout_job_name,
                "job_dir": str(rollout_job_dir),
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": rollout_seconds,
            }
            if rollout_state_path is not None:
                _write_json_atomic(rollout_state_path, state)
            if launch_state_path is not None:
                launch_state_path.unlink(missing_ok=True)

        assert state is not None and artifacts is not None
    else:
        rollout_job_name = state["harbor_job"]
        rollout_job_dir = Path(state["job_dir"])
        artifacts = state["artifacts"]

    phase_result = artifacts["phase_result"]
    regrade_job_name = f"{job_name}-{run_id}-regrade"
    regrade_started = time.monotonic()
    try:
        regrade_job_dir = _run_harbor(
            swebench_root=swebench_root,
            env=env,
            task_id=task_id,
            model="replay",
            job_name=regrade_job_name,
            agent="patch_replay:PatchReplayAgent",
            agent_kwargs=[f"source_job=jobs/{rollout_job_name}"],
            sandbox_provider=sandbox_provider,
            timeout_seconds=harbor_timeout(),
        )
        _validate_regrade_replay(regrade_job_dir)
    except Exception as exc:
        raise ContinuationFailure(
            str(exc),
            stage="regrade_failure",
            recoverable=True,
            partial={
                "rollout_complete": True,
                "harbor_job": rollout_job_name,
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": state["rollout_wall_seconds"],
                "regrade_wall_seconds": time.monotonic() - regrade_started,
                "incremental_calls": phase_result["api_calls"],
                "incremental_cost": phase_result["cost_usd"],
            },
        ) from exc
    regrade_seconds = time.monotonic() - regrade_started
    try:
        branch_output = ingest(
            rollout_job_dir,
            out_root,
            regrade_job_dir=regrade_job_dir,
            checkpoint_restore={"enabled": False, "origin": "root"},
            record_dir=run_root / "roots" / run_id,
            record_filename="root.json",
            run_id=run_id,
        )
        branch_record = json.loads(branch_output.read_text(encoding="utf-8"))
        final_calls = phase_result.get("api_calls")
        final_cost = phase_result.get("cost_usd")
        if not isinstance(final_calls, int) or not isinstance(final_cost, (int, float)):
            raise RuntimeError("Root phase result is missing budget state")
    except Exception as exc:
        raise ContinuationFailure(
            str(exc),
            stage="artifact_retrieval_failure",
            recoverable=True,
            partial={
                "rollout_complete": True,
                "regrade_complete": True,
                "harbor_job": rollout_job_name,
                "patch_sha256": artifacts["patch_sha256"],
                "rollout_wall_seconds": state["rollout_wall_seconds"],
                "regrade_wall_seconds": regrade_seconds,
                "incremental_calls": phase_result.get("api_calls", 0),
                "incremental_cost": phase_result.get("cost_usd", 0.0),
            },
        ) from exc
    patch_seconds = float(phase_result.get("patch_export_seconds") or 0.0)
    agent_seconds = float(phase_result.get("agent_seconds") or 0.0)
    summary = {
        "branch_id": run_id,
        "harbor_job": rollout_job_name,
        "sandbox_provider": sandbox_provider,
        "trial_id": branch_record.get("task_id"),
        "first_resumed_api_call": 1,
        "final_api_calls": final_calls,
        "incremental_calls": final_calls,
        "final_cost": final_cost,
        "incremental_cost": final_cost,
        "first_effective_modification": _first_effective_modification(
            rollout_job_dir, 0
        ),
        "rollout_reward": branch_record["result"]["rollout_reward"],
        "regrade_reward": branch_record["result"]["regrade_reward"],
        "resolved": branch_record["result"]["resolved"],
        "patch_sha256": branch_record["patch"]["sha256"],
        "termination_reason": phase_result.get("exit_status"),
        "restore_seconds": None,
        "timing": {
            "rollout_wall_seconds": state["rollout_wall_seconds"],
            "restore_seconds": None,
            "agent_seconds": phase_result.get("agent_seconds"),
            "model_seconds": phase_result.get("model_seconds"),
            "tool_seconds": phase_result.get("tool_seconds"),
            "patch_export_seconds": phase_result.get("patch_export_seconds"),
            "sandbox_and_harbor_overhead_seconds": max(
                0.0,
                float(state["rollout_wall_seconds"]) - agent_seconds - patch_seconds,
            ),
            "regrade_wall_seconds": regrade_seconds,
        },
        "regrade_only_retry": regrade_only_retry,
        "branch_record_path": str(branch_output),
    }
    return summary, rollout_job_dir, regrade_job_dir


def run_rollout(
    *,
    task_id: str,
    model: str,
    job_name: str,
    swebench_root: Path,
    out_root: Path,
    checkpoint_step: int | None = None,
    branches: int = 1,
    sandbox_provider: str = DEFAULT_SANDBOX_PROVIDER,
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
            "Run: set -a; source ~/secrets.env; set +a"
        )

    env = os.environ.copy()
    validate_sandbox_provider(sandbox_provider, env)
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )

    print()
    print(f"Starting rollout: {job_name}")
    print(f"Task:  {task_id}")
    print(f"Model: {model}")
    print(f"Sandbox: {sandbox_provider}")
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
            sandbox_provider=sandbox_provider,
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
            sandbox_provider=sandbox_provider,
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
                        sandbox_provider=sandbox_provider,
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
            sandbox_provider=sandbox_provider,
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
        sandbox_provider=sandbox_provider,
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
        "--sandbox-provider",
        choices=sorted(SUPPORTED_SANDBOX_PROVIDERS),
        default=os.environ.get("ARE_SANDBOX_PROVIDER", DEFAULT_SANDBOX_PROVIDER),
        help="Harbor sandbox backend (default: modal)",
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
    parser.add_argument(
        "--prepare-checkpoint-steps",
        help="Comma-separated steps to capture from one prefix; does not continue or regrade",
    )
    parser.add_argument(
        "--sampling-config",
        default="{}",
        help="JSON model sampling kwargs used for checkpoint preparation",
    )
    parser.add_argument("--prefix-cost-usd", type=float)
    parser.add_argument("--prefix-wall-seconds", type=float)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print a checkpoint preparation plan without running Harbor",
    )

    args = parser.parse_args()

    if args.prepare_checkpoint_steps is not None:
        if args.checkpoint_step is not None or args.branches != 1:
            parser.error(
                "--prepare-checkpoint-steps cannot be combined with "
                "--checkpoint-step or --branches"
            )
        try:
            steps = [
                int(value.strip())
                for value in args.prepare_checkpoint_steps.split(",")
                if value.strip()
            ]
            sampling_config = json.loads(args.sampling_config)
        except (ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        if not isinstance(sampling_config, dict):
            parser.error("--sampling-config must be a JSON object")
        preparation_root = args.out / "checkpoints"
        plan = plan_checkpoint_preparation(
            task_id=args.task,
            checkpoint_steps=steps,
            swebench_root=args.swebench_root,
            out_root=preparation_root,
            model=args.model,
            sampling_config=sampling_config,
            prefix_cost_usd=args.prefix_cost_usd,
            prefix_wall_seconds=args.prefix_wall_seconds,
            sandbox_provider=args.sandbox_provider,
        )
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        output = prepare_checkpoints(
            task_id=args.task,
            checkpoint_steps=steps,
            model=args.model,
            job_name=args.job_name or make_job_name(),
            swebench_root=args.swebench_root,
            out_root=preparation_root,
            sampling_config=sampling_config,
            prefix_cost_usd=args.prefix_cost_usd,
            prefix_wall_seconds=args.prefix_wall_seconds,
            sandbox_provider=args.sandbox_provider,
        )
        print(f"Checkpoint preparation created: {output}")
        return

    if args.dry_run:
        parser.error("--dry-run requires --prepare-checkpoint-steps")

    run_rollout(
        task_id=args.task,
        model=args.model,
        job_name=args.job_name or make_job_name(),
        swebench_root=args.swebench_root,
        out_root=args.out,
        checkpoint_step=args.checkpoint_step,
        branches=args.branches,
        sandbox_provider=args.sandbox_provider,
    )


if __name__ == "__main__":
    main()
