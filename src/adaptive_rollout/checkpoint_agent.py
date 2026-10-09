from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from minisweagent.agents.interactive import (
    InteractiveAgent,
    InteractiveAgentConfig,
)
from minisweagent.exceptions import FormatError, InterruptAgentFlow, Submitted

from adaptive_rollout.checkpoint import create_checkpoint, find_repo_root


class CheckpointPause(InterruptAgentFlow):
    """Cleanly end a rollout immediately after a requested checkpoint."""


class CheckpointAgentConfig(InteractiveAgentConfig):
    checkpoint_every: int = 1
    checkpoint_dir: str = "/logs/agent/checkpoints"
    checkpoint_repo_root: str = ""
    checkpoint_task_id: str = ""
    checkpoint_run_id: str = ""
    stop_after_checkpoint_step: int = 0


class CheckpointAgent(InteractiveAgent):
    """
    mini-swe-agent with automatic rehydratable checkpoints.

    A checkpoint is created only after a complete agent step:
        model response
            -> tool execution
            -> observation
            -> checkpoint
    """

    def __init__(
        self,
        *args: Any,
        config_class: type = CheckpointAgentConfig,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            config_class=config_class,
            **kwargs,
        )
        self.model_seconds = 0.0
        self.tool_seconds = 0.0
        self.failure_stage: str | None = None

    def _checkpoint_repo_root(self) -> Path:
        configured = self.config.checkpoint_repo_root.strip()

        if configured:
            return find_repo_root(configured)

        env_cwd = getattr(
            getattr(self.env, "config", None),
            "cwd",
            "",
        )

        start = Path(env_cwd or os.getcwd())

        return find_repo_root(start)

    def _checkpoint_root(self) -> Path:
        return Path(
            os.getenv(
                "ARE_CHECKPOINT_DIR",
                self.config.checkpoint_dir,
            )
        ).resolve()

    def _task_id(self) -> str:
        return os.getenv(
            "ARE_TASK_ID",
            self.config.checkpoint_task_id or "unknown-task",
        )

    def _run_id(self) -> str:
        return os.getenv(
            "ARE_RUN_ID",
            self.config.checkpoint_run_id or "unknown-run",
        )

    def _checkpoint_every(self) -> int:
        raw = os.getenv("ARE_CHECKPOINT_EVERY")

        if raw is not None:
            value = int(raw)
        else:
            value = self.config.checkpoint_every

        if value < 0:
            raise ValueError("checkpoint_every cannot be negative")

        return value

    def _should_checkpoint(self) -> bool:
        checkpoint_every = self._checkpoint_every()
        return checkpoint_every > 0 and self.n_calls > 0 and (
            self.n_calls % checkpoint_every == 0
        )

    def _stop_after_checkpoint_step(self) -> int:
        raw = os.getenv("ARE_STOP_AFTER_CHECKPOINT_STEP")
        if raw is not None:
            return int(raw)
        return self.config.stop_after_checkpoint_step

    def _save_checkpoint(self, *, allow_pause: bool = True) -> Path | None:
        if not self._should_checkpoint():
            return None

        checkpoint_dir = (
            self._checkpoint_root()
            / f"step-{self.n_calls:04d}"
        )

        checkpoint = create_checkpoint(
            checkpoint_dir,
            agent_state=self.serialize(),
            step=self.n_calls,
            task_id=self._task_id(),
            run_id=self._run_id(),
            repo_root=self._checkpoint_repo_root(),
        )

        if allow_pause and self.n_calls == self._stop_after_checkpoint_step():
            raise CheckpointPause(
                {
                    "role": "exit",
                    "content": "CheckpointPause",
                    "extra": {
                        "exit_status": "CheckpointPause",
                        "submission": "",
                        "checkpoint_path": str(checkpoint),
                    },
                }
            )

        return checkpoint

    def serialize(self, *extra_dicts: dict) -> dict:
        runtime_state = {
            "runtime_state": {
                "n_calls": self.n_calls,
                "cost": self.cost,
                "extra_template_vars": self.extra_template_vars,
                "n_consecutive_format_errors": self.n_consecutive_format_errors,
                "cost_last_confirmed": self.cost_last_confirmed,
                "elapsed_seconds": time.time() - self._start_time,
                "model_seconds": self.model_seconds,
                "tool_seconds": self.tool_seconds,
            }
        }
        return super().serialize(runtime_state, *extra_dicts)

    def restore_state(self, agent_state: dict[str, Any]) -> None:
        """Restore the conversation and accumulated rollout budget."""
        messages = agent_state.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Checkpoint agent state is missing messages")

        model_stats = agent_state.get("info", {}).get("model_stats", {})
        runtime_state = agent_state.get("runtime_state", {})
        if not isinstance(runtime_state, dict):
            raise ValueError("Checkpoint runtime_state must be an object")

        self.messages = messages
        self.n_calls = int(
            runtime_state.get("n_calls", model_stats.get("api_calls", 0))
        )
        self.cost = float(
            runtime_state.get("cost", model_stats.get("instance_cost", 0.0))
        )

        extra_template_vars = runtime_state.get("extra_template_vars", {})
        if not isinstance(extra_template_vars, dict):
            raise ValueError("Checkpoint extra_template_vars must be an object")
        self.extra_template_vars = extra_template_vars

        self.n_consecutive_format_errors = int(
            runtime_state.get("n_consecutive_format_errors", 0)
        )
        self.cost_last_confirmed = float(
            runtime_state.get("cost_last_confirmed", self.cost)
        )
        elapsed_seconds = max(
            0.0,
            float(runtime_state.get("elapsed_seconds", 0.0)),
        )
        self._start_time = time.time() - elapsed_seconds

        # Timings after restore describe only the continuation suffix.
        self.model_seconds = 0.0
        self.tool_seconds = 0.0
        self.failure_stage = None

    def resume(self) -> dict:
        """Continue from restored state without rebuilding the initial messages."""
        if not self.messages:
            raise ValueError("Cannot resume without restored messages")

        while self.messages[-1].get("role") != "exit":
            try:
                self.step()
                self.n_consecutive_format_errors = 0
            except FormatError as exc:
                self.cost += exc.messages[0].get("extra", {}).get("cost", 0.0)
                self.n_consecutive_format_errors += 1
                if (
                    0 < self.config.max_consecutive_format_errors
                    <= self.n_consecutive_format_errors
                ):
                    self.add_messages(
                        *exc.messages,
                        {
                            "role": "exit",
                            "content": "RepeatedFormatError",
                            "extra": {
                                "exit_status": "RepeatedFormatError",
                                "submission": "",
                            },
                        },
                    )
                else:
                    self.add_messages(*exc.messages)
            except Submitted as exc:
                self.add_messages(*exc.messages)
            except InterruptAgentFlow as exc:
                self.add_messages(*exc.messages)
            except Exception as exc:
                self.handle_uncaught_exception(exc)
                raise
            finally:
                self.save(self.config.output_path)

        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """
        Checkpoint only after a coherent completed step.

        Normal step:
            query -> execute -> observation -> checkpoint

        Submitted step:
            mini-swe-agent has already appended the final observation
            before propagating Submitted, so checkpoint that state too.

        Other exceptions are intentionally not checkpointed here because
        they may represent an incomplete step.
        """
        self.failure_stage = None
        try:
            result = super().step()
        except Submitted:
            self._save_checkpoint(allow_pause=False)
            raise

        self._save_checkpoint()
        return result

    def query(self) -> dict:
        started = time.monotonic()
        try:
            return super().query()
        except Exception:
            self.failure_stage = "model"
            raise
        finally:
            self.model_seconds += time.monotonic() - started

    def execute_actions(self, message: dict) -> list[dict]:
        started = time.monotonic()
        try:
            return super().execute_actions(message)
        except Exception:
            self.failure_stage = "tool"
            raise
        finally:
            self.tool_seconds += time.monotonic() - started
