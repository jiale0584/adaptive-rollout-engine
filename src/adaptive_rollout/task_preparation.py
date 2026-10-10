from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import hashlib
import json
import os
import time
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptive_rollout.controller_runtime import _cleanup_alibaba_sandboxes
from adaptive_rollout.image_refs import alibaba_image_reference
from adaptive_rollout.ingest import find_scored_trial
from adaptive_rollout.runner import (
    _run_harbor,
    _validate_regrade_replay,
    validate_sandbox_provider,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def prepare_task_environments(
    config: dict[str, Any],
    *,
    swebench_root: Path,
    output_path: Path,
    max_concurrent: int = 2,
    max_attempts: int = 2,
) -> Path:
    if max_concurrent <= 0 or max_attempts <= 0:
        raise ValueError("max_concurrent and max_attempts must be positive")
    env = os.environ.copy()
    provider = str(config.get("sandbox_provider", "alibaba-e2b"))
    validate_sandbox_provider(provider, env)
    image_registry = env.get("ARE_ALIBABA_IMAGE_REGISTRY", "").rstrip("/")
    if provider == "alibaba-e2b" and not image_registry:
        raise RuntimeError(
            "ARE_ALIBABA_IMAGE_REGISTRY is required to verify Alibaba image readiness"
        )
    experiment_id = f"heterogeneous-environment-prep-{uuid.uuid4().hex[:12]}"
    env["ARE_CONTROLLER_EXPERIMENT_ID"] = experiment_id
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )

    def prepare(task: dict[str, Any]) -> dict[str, Any]:
        task_id = str(task["task_id"])
        task_dir = swebench_root / "v2" / "tasks" / task_id
        task_config_path = task_dir / "task.toml"
        task_config = tomllib.loads(task_config_path.read_text(encoding="utf-8"))
        configured_image = str(task_config.get("environment", {}).get("docker_image", ""))
        source_image = str(task["source_image"])
        if configured_image != source_image:
            raise RuntimeError(
                f"Configured source image does not match task.toml for {task_id}"
            )
        effective_image = (
            alibaba_image_reference(
                configured_image,
                image_registry,
                env.get("ARE_ALIBABA_AGENT_VERSION", "2.4.6"),
            )
            if image_registry
            else configured_image
        )
        slug = task_id.removeprefix("instance_").split("__", 1)[0].lower()
        task_hash = hashlib.sha256(task_id.encode()).hexdigest()[:8]
        provenance = hashlib.sha256()
        provenance.update(provider.encode())
        provenance.update(effective_image.encode())
        for adapter_path in (
            project_root / "src" / "adaptive_rollout" / "alibaba_e2b.py",
            project_root / "src" / "adaptive_rollout" / "image_refs.py",
        ):
            provenance.update(adapter_path.read_bytes())
        for path in sorted(item for item in task_dir.rglob("*") if item.is_file()):
            provenance.update(str(path.relative_to(task_dir)).encode())
            provenance.update(path.read_bytes())
        smoke_revision = provenance.hexdigest()[:10]
        run_suffix = experiment_id.rsplit("-", 1)[-1][:8]
        base_name = (
            f"heterogeneous-smoke-{slug}-{task_hash}-{smoke_revision}-{run_suffix}"
        )
        started = time.monotonic()
        failures = []
        for attempt in range(1, max_attempts + 1):
            job_name = base_name if attempt == 1 else f"{base_name}-try-{attempt}"
            try:
                job_dir = _run_harbor(
                    swebench_root=swebench_root,
                    env=env,
                    task_id=task_id,
                    model="replay",
                    job_name=job_name,
                    agent="patch_replay:PatchReplayAgent",
                    agent_kwargs=["source_job=jobs/are-empty-patch-source"],
                    sandbox_provider=provider,
                )
                reward = _validate_regrade_replay(job_dir)
                trial = find_scored_trial(job_dir)
                trial_result = json.loads(
                    (trial / "result.json").read_text(encoding="utf-8")
                )
                if trial_result.get("task_name") != f"swebench-pro/{task_id}":
                    raise RuntimeError("Smoke job task identity mismatch")
                return {
                    "task_id": task_id,
                    "source_image": source_image,
                    "effective_image": effective_image,
                    "smoke_revision": smoke_revision,
                    "acr_image_status": "ready",
                    "template_status": "ready",
                    "sandbox_start_status": "ready",
                    "empty_patch_verifier_status": "completed",
                    "empty_patch_reward": reward,
                    "job_name": job_name,
                    "job_dir": str(job_dir),
                    "attempt": attempt,
                    "reused": False,
                    "wall_seconds": time.monotonic() - started,
                    "completed_at": _now(),
                    "failures": failures,
                }
            except Exception as exc:
                failures.append(
                    {
                        "attempt": attempt,
                        "job_name": job_name,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
        return {
            "task_id": task_id,
            "source_image": source_image,
            "effective_image": effective_image,
            "smoke_revision": smoke_revision,
            "acr_image_status": "failed_or_unverified",
            "template_status": "failed_or_unverified",
            "sandbox_start_status": "failed",
            "empty_patch_verifier_status": "not_completed",
            "wall_seconds": time.monotonic() - started,
            "completed_at": _now(),
            "failures": failures,
        }

    started_at = _now()
    rows: list[dict[str, Any]] = []
    cleanup = lambda: _cleanup_alibaba_sandboxes(experiment_id, env)
    cleanup_registered = provider == "alibaba-e2b" and bool(env.get("E2B_API_KEY"))
    if cleanup_registered:
        atexit.register(cleanup)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
            rows = list(executor.map(prepare, config.get("tasks") or []))
    finally:
        cleaned = cleanup()
        if cleanup_registered:
            atexit.unregister(cleanup)
    _write_json(
        output_path,
        {
            "schema_version": "are-task-environment-preparation-v0.1",
            "experiment_id": experiment_id,
            "started_at": started_at,
            "completed_at": _now(),
            "sandbox_provider": provider,
            "max_concurrent": max_concurrent,
            "max_attempts": max_attempts,
            "residual_sandboxes_terminated": cleaned,
            "tasks": rows,
        },
    )
    return output_path


def admit_completed_smoke_results(
    source_path: Path, *, swebench_root: Path, output_path: Path
) -> Path:
    """Admit completed smoke jobs rejected only by Harbor's randomized trial name."""
    source_path = source_path.expanduser().resolve()
    swebench_root = swebench_root.expanduser().resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    rows = []
    for original in source.get("tasks") or []:
        row = dict(original)
        if row.get("empty_patch_verifier_status") == "completed":
            rows.append(row)
            continue
        failures = row.get("failures") or []
        if not failures or any(
            failure.get("message") != "Smoke job task identity mismatch"
            for failure in failures
        ):
            raise RuntimeError(
                f"Smoke result has a non-identity failure: {row.get('task_id')}"
            )
        job_name = str(failures[-1]["job_name"])
        job_dir = swebench_root / "jobs" / job_name
        reward = _validate_regrade_replay(job_dir)
        trial = find_scored_trial(job_dir)
        trial_result = json.loads(
            (trial / "result.json").read_text(encoding="utf-8")
        )
        task_id = str(row["task_id"])
        if trial_result.get("task_name") != f"swebench-pro/{task_id}":
            raise RuntimeError(f"Smoke result task identity mismatch: {task_id}")
        row.update(
            {
                "acr_image_status": "ready",
                "template_status": "ready",
                "sandbox_start_status": "ready",
                "empty_patch_verifier_status": "completed",
                "empty_patch_reward": reward,
                "job_name": job_name,
                "job_dir": str(job_dir),
                "attempt": failures[-1]["attempt"],
                "admitted_from_existing_job": True,
                "admission_correction": "validate task_name from trial result instead of randomized trial directory name",
                "original_failures": failures,
                "failures": [],
            }
        )
        rows.append(row)
    admitted = {
        **source,
        "schema_version": "are-task-environment-preparation-v0.2",
        "source_result": str(source_path),
        "source_result_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "tasks": rows,
    }
    output_path = output_path.expanduser().resolve()
    _write_json(output_path, admitted)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--swebench-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    output = prepare_task_environments(
        json.loads(config_path.read_text(encoding="utf-8")),
        swebench_root=args.swebench_root.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        max_concurrent=args.max_concurrent,
        max_attempts=args.max_attempts,
    )
    print(f"Task environment preparation completed: {output}")


if __name__ == "__main__":
    main()
