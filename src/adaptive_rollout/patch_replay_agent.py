from __future__ import annotations

import json
import shlex

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from patch_replay import PatchReplayAgent


class FilteredPatchReplayAgent(PatchReplayAgent):
    """Replay a patch while excluding declared task-runtime artifacts."""

    def __init__(self, *args, exclude_paths: list[str] | str, **kwargs):
        super().__init__(*args, **kwargs)
        parsed = json.loads(exclude_paths) if isinstance(exclude_paths, str) else exclude_paths
        if not isinstance(parsed, list) or not all(
            isinstance(path, str) and path for path in parsed
        ):
            raise ValueError("exclude_paths must be a non-empty JSON string list")
        self._exclude_paths = parsed

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        try:
            task_name = json.loads(
                (self.logs_dir.parent / "config.json").read_text(encoding="utf-8")
            )["task"]["path"]
            task_name = task_name.rsplit("/", 1)[-1]
        except Exception:
            task_name = self.logs_dir.parent.name
        patch = self._find_patch(task_name)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if patch is None or patch.stat().st_size == 0:
            self.logger.warning(f"no source patch for {task_name}; applying nothing")
            (self.logs_dir / "replay.json").write_text(
                json.dumps({"task": task_name, "patch": None}), encoding="utf-8"
            )
            return

        await environment.upload_file(source_path=patch, target_path="/tmp/replay.patch")
        excludes = " ".join(
            f"--exclude={shlex.quote(path)}" for path in self._exclude_paths
        )
        apply = f"git apply {excludes}"
        result = await environment.exec(
            command=(
                "cd /app 2>/dev/null || cd /testbed; "
                f"{apply} --verbose /tmp/replay.patch || "
                f"{apply} --3way /tmp/replay.patch"
            ),
            timeout_sec=300,
        )
        status = await environment.exec(
            command=(
                "cd /app 2>/dev/null || cd /testbed; "
                "git --no-pager diff --stat | tail -n 40; echo ---; "
                "git status --short | wc -l"
            ),
            timeout_sec=120,
        )
        (self.logs_dir / "replay.json").write_text(
            json.dumps(
                {
                    "task": task_name,
                    "patch": str(patch),
                    "excluded_paths": self._exclude_paths,
                    "apply_rc": result.return_code,
                    "apply_out": ((result.stdout or "") + (result.stderr or ""))[-6000:],
                    "post_apply_diffstat": (status.stdout or "")[-3000:],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
