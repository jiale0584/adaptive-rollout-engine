from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

from adaptive_rollout.runner import DEFAULT_SWEBENCH_ROOT


def mirror_task_image(
    task_id: str,
    swebench_root: Path,
    target_prefix: str,
    *,
    docker_env: dict[str, str],
    buildx: str,
    local_copy: bool = False,
) -> str:
    task_file = swebench_root / "v2" / "tasks" / task_id / "task.toml"
    with task_file.open("rb") as handle:
        task = tomllib.load(handle)
    source = task["environment"]["docker_image"]
    target = f"{target_prefix.rstrip('/')}/{source.rsplit('/', 1)[-1]}"
    if local_copy:
        subprocess.run(
            ["docker", "pull", "--platform", "linux/amd64", source],
            env=docker_env,
            check=True,
        )
        subprocess.run(["docker", "tag", source, target], env=docker_env, check=True)
        subprocess.run(["docker", "push", target], env=docker_env, check=True)
    else:
        subprocess.run(
            [buildx, "imagetools", "create", "--tag", target, source],
            env=docker_env,
            check=True,
        )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mirror SWE-bench task images to a writable Alibaba registry."
    )
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--swebench-root", type=Path, default=DEFAULT_SWEBENCH_ROOT)
    parser.add_argument(
        "--local-copy",
        action="store_true",
        help="Pull linux/amd64 locally before pushing instead of a registry copy",
    )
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
    buildx = os.environ.get("DOCKER_BUILDX") or shutil.which("docker-buildx")
    if not buildx:
        plugin = Path.home() / ".docker" / "cli-plugins" / "docker-buildx"
        if plugin.is_file():
            buildx = str(plugin)
    if not buildx:
        raise RuntimeError("docker-buildx executable was not found")
    docker_host = subprocess.run(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="are-docker-config-") as docker_config:
        env = {
            **os.environ,
            "DOCKER_CONFIG": docker_config,
            "DOCKER_HOST": docker_host,
        }
        subprocess.run(
            ["docker", "login", registry_host, "--username", username, "--password-stdin"],
            input=password,
            text=True,
            env=env,
            check=True,
        )
        for task_id in args.task:
            target = mirror_task_image(
                task_id,
                args.swebench_root.expanduser().resolve(),
                target_prefix,
                docker_env=env,
                buildx=buildx,
                local_copy=args.local_copy,
            )
            print(f"Mirrored {task_id}: {target}")
