from __future__ import annotations

import json
import shlex
import time
from pathlib import Path
from typing import Any, Literal

from harbor.agents.installed.mini_swe_agent import MiniSweAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from locked_mini_swe import LockedMiniSwe
from pydantic import Field


_REMOTE_ROOT = "/tmp/adaptive-rollout"
_REMOTE_CHECKPOINT = f"{_REMOTE_ROOT}/checkpoint"
_REMOTE_CONFIG = f"{_REMOTE_ROOT}/config.yaml"
_REMOTE_TASK = f"{_REMOTE_ROOT}/task.txt"
_TRAJECTORY = "/logs/agent/mini-swe-agent.trajectory.json"
_PHASE_RESULT = "/logs/agent/checkpoint-phase.json"
_AGENT_PYTHON = "$HOME/.local/share/uv/tools/mini-swe-agent/bin/python"


class CheckpointHarborAgentOptions(MiniSweAgentOptions):
    phase: Literal["start", "resume", "root"] = "start"
    checkpoint_step: int = 0
    checkpoint_every: int | None = None
    checkpoint_path: str = ""
    sampling_config: dict[str, Any] = Field(default_factory=dict)
    remaining_api_calls: int | None = None
    remaining_cost_usd: float | None = None
    remaining_wall_seconds: float | None = None


class CheckpointHarborAgent(LockedMiniSwe):
    """Thin Harbor adapter for an in-sandbox CheckpointAgent."""

    options_model = CheckpointHarborAgentOptions

    def __init__(
        self,
        *args,
        phase: str = "start",
        checkpoint_step: int | str = 0,
        checkpoint_every: int | str | None = None,
        checkpoint_path: str = "",
        sampling_config: dict[str, Any] | str = "{}",
        remaining_api_calls: int | str | None = None,
        remaining_cost_usd: float | str | None = None,
        remaining_wall_seconds: float | str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if phase not in {"start", "resume", "root"}:
            raise ValueError("phase must be 'start', 'resume', or 'root'")
        self._phase = phase
        self._checkpoint_step = int(checkpoint_step)
        self._checkpoint_every = (
            int(checkpoint_every)
            if checkpoint_every is not None
            else self._checkpoint_step
        )
        if self._phase == "start" and self._checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be greater than zero")
        self._checkpoint_path = Path(checkpoint_path).resolve() if checkpoint_path else None
        parsed_sampling = (
            json.loads(sampling_config)
            if isinstance(sampling_config, str)
            else sampling_config
        )
        if not isinstance(parsed_sampling, dict):
            raise ValueError("sampling_config must be a JSON object")
        self._sampling_config = json.dumps(parsed_sampling, separators=(",", ":"))
        self._remaining_api_calls = (
            int(remaining_api_calls) if remaining_api_calls is not None else None
        )
        self._remaining_cost_usd = (
            float(remaining_cost_usd) if remaining_cost_usd is not None else None
        )
        self._remaining_wall_seconds = (
            float(remaining_wall_seconds)
            if remaining_wall_seconds is not None
            else None
        )

    @staticmethod
    def name() -> str:
        return "adaptive-rollout-checkpoint"

    async def install(self, environment: BaseEnvironment) -> None:
        probe = await self.exec_as_agent(
            environment,
            command=f'test -x "{_AGENT_PYTHON}" && echo ARE_AGENT_READY',
        )
        if "ARE_AGENT_READY" in (probe.stdout or ""):
            self.logger.info("using preinstalled mini-swe-agent environment")
            return
        await super().install(environment)

    async def setup(self, environment: BaseEnvironment) -> None:
        await super().setup(environment)
        package_dir = Path(__file__).resolve().parent
        await environment.upload_dir(
            package_dir,
            f"{_REMOTE_ROOT}/src/adaptive_rollout",
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._upload_config_text(
            environment,
            content=self._config_yaml or "{}\n",
            remote_path=_REMOTE_CONFIG,
            filename="config.yaml",
        )
        await self._upload_config_text(
            environment,
            content=self.render_instruction(instruction),
            remote_path=_REMOTE_TASK,
            filename="task.txt",
        )

        if self._phase == "resume":
            if self._checkpoint_path is None or not self._checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"Checkpoint directory not found: {self._checkpoint_path}"
                )
            await environment.upload_dir(
                self._checkpoint_path,
                _REMOTE_CHECKPOINT,
            )

        access = self.model_connection
        env = {
            **access.env,
            "MSWEA_CONFIGURED": "true",
            "MSWEA_COST_TRACKING": "ignore_errors",
            "LITELLM_LOCAL_MODEL_COST_MAP": "true",
            "PYTHONPATH": f"{_REMOTE_ROOT}/src",
        }
        if self._phase == "start":
            env.update(
                {
                    "ARE_CHECKPOINT_EVERY": str(self._checkpoint_every),
                    "ARE_STOP_AFTER_CHECKPOINT_STEP": str(self._checkpoint_step),
                }
            )
        elif self._phase == "root":
            # Ordinary roots keep checkpointing disabled. TRACE two-stage runs
            # explicitly opt in so every exported state is an agent-step boundary.
            env["ARE_CHECKPOINT_EVERY"] = str(self._checkpoint_every or 0)

        command = (
            "set -o pipefail; "
            'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; '
            f"{_AGENT_PYTHON} -m adaptive_rollout.sandbox_runner {self._phase} "
            f"--model {shlex.quote(self.model_name or '')} "
            f"--config {_REMOTE_CONFIG} "
            f"--task-file {_REMOTE_TASK} "
            f"--output {_TRAJECTORY} "
            f"--result {_PHASE_RESULT} "
            f"--sampling-config {shlex.quote(self._sampling_config)} "
            + (
                f"--checkpoint {_REMOTE_CHECKPOINT} "
                if self._phase == "resume"
                else ""
            )
            + (
                f"--remaining-api-calls {self._remaining_api_calls} "
                if self._remaining_api_calls is not None
                else ""
            )
            + (
                f"--remaining-cost-usd {self._remaining_cost_usd} "
                if self._remaining_cost_usd is not None
                else ""
            )
            + (
                f"--remaining-wall-seconds {self._remaining_wall_seconds} "
                if self._remaining_wall_seconds is not None
                else ""
            )
            + "2>&1 </dev/null | tee /logs/agent/mini-swe-agent.txt"
        )

        command_timeout = None
        if self._remaining_wall_seconds is not None:
            command_timeout = max(1, int(self._remaining_wall_seconds))
            command = (
                f"timeout -k 30 {command_timeout} bash -c {shlex.quote(command)}"
            )
        await self.exec_as_agent(
            environment,
            command=command,
            env=env,
            timeout_sec=(command_timeout + 60 if command_timeout is not None else None),
        )
        patch_started = time.monotonic()
        capture = await environment.exec(
            command=(
                "mkdir -p /logs/agent; "
                "repo=$(git -C /app rev-parse --show-toplevel 2>/dev/null || "
                "git -C /testbed rev-parse --show-toplevel 2>/dev/null || echo /app); "
                'cd "$repo" && git add -A 2>/dev/null; '
                "git diff --cached --binary > /logs/agent/model.patch 2>/dev/null; "
                "git reset -q 2>/dev/null; "
                "wc -c < /logs/agent/model.patch; true"
            ),
            user="root",
            timeout_sec=300,
        )
        patch_seconds = time.monotonic() - patch_started
        timing_script = (
            "import json; "
            f"p={_PHASE_RESULT!r}; "
            "d=json.load(open(p)); "
            f"d['patch_export_seconds']={patch_seconds!r}; "
            "open(p,'w').write(json.dumps(d, indent=2))"
        )
        await environment.exec(
            command=f"{_AGENT_PYTHON} -c {shlex.quote(timing_script)}",
            user="root",
            timeout_sec=30,
        )
        self.logger.info(f"model.patch bytes: {(capture.stdout or '').strip()}")
