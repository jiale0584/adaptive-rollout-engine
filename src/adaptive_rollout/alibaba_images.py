from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

from adaptive_rollout.runner import DEFAULT_SWEBENCH_ROOT


def mirror_task_image(task_id: str, swebench_root: Path, target_prefix: str) -> str:
    task_file = swebench_root / "v2" / "tasks" / task_id / "task.toml"
    with task_file.open("rb") as handle:
        task = tomllib.load(handle)
    source = task["environment"]["docker_image"]
    target = f"{target_prefix.rstrip('/')}/{source.rsplit('/', 1)[-1]}"
    subprocess.run(
        ["docker", "buildx", "imagetools", "create", "--tag", target, source],
        check=True,
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mirror SWE-bench task images to a writable Alibaba registry."
    )
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--swebench-root", type=Path, default=DEFAULT_SWEBENCH_ROOT)
    args = parser.parse_args()

    target_prefix = os.environ.get("ARE_ALIBABA_IMAGE_REGISTRY", "").rstrip("/")
    username = os.environ.get("ARE_TEMPLATE_REGISTRY_USERNAME")
    password = os.environ.get("ARE_TEMPLATE_REGISTRY_PASSWORD")
    if not target_prefix or not username or not password:
        raise RuntimeError(
            "ARE_ALIBABA_IMAGE_REGISTRY, ARE_TEMPLATE_REGISTRY_USERNAME, and "
            "ARE_TEMPLATE_REGISTRY_PASSWORD are required"
        )

    registry_host = target_prefix.split("/", 1)[0]
    with tempfile.TemporaryDirectory(prefix="are-docker-config-") as docker_config:
        env = {**os.environ, "DOCKER_CONFIG": docker_config}
        subprocess.run(
            ["docker", "login", registry_host, "--username", username, "--password-stdin"],
            input=password,
            text=True,
            env=env,
            check=True,
        )
        previous = os.environ.get("DOCKER_CONFIG")
        os.environ["DOCKER_CONFIG"] = docker_config
        try:
            for task_id in args.task:
                target = mirror_task_image(
                    task_id,
                    args.swebench_root.expanduser().resolve(),
                    target_prefix,
                )
                print(f"Mirrored {task_id}: {target}")
        finally:
            if previous is None:
                os.environ.pop("DOCKER_CONFIG", None)
            else:
                os.environ["DOCKER_CONFIG"] = previous
