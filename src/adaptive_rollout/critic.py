from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.estimator import PrefixExample


CRITIC_PROMPT_VERSION = "prefix-critic-v1"
CRITIC_SCHEMA_VERSION = "are-prefix-critic-v0.1"


def _content(message: dict[str, Any], limit: int = 4000) -> str:
    content = message.get("content")
    return content[:limit] if isinstance(content, str) else ""


def visible_prefix(checkpoint_dir: Path, *, max_chars: int = 30000) -> str:
    """Render only information already visible to the agent at checkpoint time."""
    _, agent_state = load_checkpoint(checkpoint_dir)
    rendered = []
    for message in agent_state.get("messages", []):
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        text = _content(message)
        if role == "assistant":
            commands = []
            for action in (message.get("extra") or {}).get("actions") or []:
                command = action.get("command")
                if isinstance(command, str):
                    commands.append(command[:2000])
            if commands:
                text += "\nVisible tool calls:\n" + "\n".join(commands)
        elif role == "tool":
            extra = message.get("extra") or {}
            raw_output = extra.get("raw_output")
            if isinstance(raw_output, str):
                text = raw_output[:4000]
            text += f"\nreturncode={extra.get('returncode', 'unknown')}"
        rendered.append(f"[{role}]\n{text}")
    return "\n\n".join(rendered)[:max_chars]


def build_critic_prompt(example: PrefixExample) -> list[dict[str, str]]:
    budget = {
        "remaining_api_calls": (
            None
            if example.features["remaining_api_calls_missing"]
            else example.features["remaining_api_calls"]
        ),
        "remaining_cost_usd": (
            None
            if example.features["remaining_cost_usd_missing"]
            else example.features["remaining_cost_usd"]
        ),
        "remaining_wall_seconds": (
            None
            if example.features["remaining_wall_seconds_missing"]
            else example.features["remaining_wall_seconds"]
        ),
    }
    system = (
        "You estimate whether a coding agent will solve its task from the current prefix "
        "under the stated remaining budget. Use only the supplied prefix. Return one JSON "
        "object with keys predicted_success_probability (number 0..1), confidence (number "
        "0..1), and reason (short string). Do not call tools. The reason is an unverified "
        "rationale, not a failure diagnosis."
    )
    user = (
        f"Prompt version: {CRITIC_PROMPT_VERSION}\n"
        f"Remaining budget: {json.dumps(budget, sort_keys=True)}\n\n"
        "Agent-visible prefix:\n"
        f"{visible_prefix(example.checkpoint_path)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_json(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1])
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("Critic output must be a JSON object")
    probability = value.get("predicted_success_probability")
    confidence = value.get("confidence")
    reason = value.get("reason")
    if (
        not isinstance(probability, (int, float))
        or isinstance(probability, bool)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Critic probability must be in [0, 1]")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Critic confidence must be in [0, 1]")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Critic reason must be a non-empty string")
    return {
        "predicted_success_probability": float(probability),
        "confidence": float(confidence),
        "reason": reason.strip(),
    }


class LLMCriticPredictor:
    name = "llm_critic"

    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: Path,
        model_kwargs: dict[str, Any] | None = None,
        retries: int = 1,
        max_new_calls: int = 0,
        model_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_kwargs = {
            **(model_kwargs or {}),
            "temperature": 0.0,
            "max_tokens": min(int((model_kwargs or {}).get("max_tokens", 256)), 256),
        }
        self.retries = retries
        if max_new_calls < 0:
            raise ValueError("max_new_calls cannot be negative")
        self.max_new_calls = max_new_calls
        self.new_calls = 0
        self._model_factory = model_factory

    def _model(self) -> Any:
        config = {"model_name": self.model_name, "model_kwargs": self.model_kwargs}
        if self._model_factory is not None:
            return self._model_factory(config)
        from minisweagent.models import get_model

        return get_model(config=config)

    def _cache_key(self, prompt: list[dict[str, str]]) -> str:
        payload = {
            "schema_version": CRITIC_SCHEMA_VERSION,
            "prompt_version": CRITIC_PROMPT_VERSION,
            "model": self.model_name,
            "model_kwargs": self.model_kwargs,
            "prompt": prompt,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def predict_detail(self, example: PrefixExample) -> dict[str, Any]:
        prompt = build_critic_prompt(example)
        cache_key = self._cache_key(prompt)
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            if (
                cached.get("schema_version") != CRITIC_SCHEMA_VERSION
                or cached.get("prompt_version") != CRITIC_PROMPT_VERSION
                or cached.get("cache_key") != cache_key
                or cached.get("model") != self.model_name
            ):
                raise ValueError(f"Invalid critic cache metadata: {cache_path}")
            parsed = _parse_json(json.dumps(cached))
            return {**cached, **parsed}

        required_calls = self.retries + 1
        if self.new_calls + required_calls > self.max_new_calls:
            raise RuntimeError(
                "LLM critic call budget exhausted before uncached evaluation; "
                f"need up to {required_calls}, remaining {self.max_new_calls - self.new_calls}"
            )

        model = self._model()
        messages = list(prompt)
        last_error = ""
        for attempt in range(self.retries + 1):
            self.new_calls += 1
            response = model.query(messages)
            if response.get("tool_calls") or (response.get("extra") or {}).get("actions"):
                last_error = "Critic attempted a tool call"
            else:
                content = response.get("content")
                if not isinstance(content, str):
                    content = ""
                try:
                    parsed = _parse_json(content)
                    result = {
                        "schema_version": CRITIC_SCHEMA_VERSION,
                        "prompt_version": CRITIC_PROMPT_VERSION,
                        "cache_key": cache_key,
                        "model": self.model_name,
                        "model_kwargs": self.model_kwargs,
                        "attempts": attempt + 1,
                        **parsed,
                        "usage": (response.get("extra") or {}).get("response", {}).get(
                            "usage"
                        ),
                        "cost_usd": (response.get("extra") or {}).get("cost"),
                    }
                    temporary = cache_path.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(result, indent=2) + "\n")
                    temporary.replace(cache_path)
                    return result
                except (ValueError, json.JSONDecodeError) as exc:
                    last_error = str(exc)
            messages = messages + [
                {
                    "role": "user",
                    "content": (
                        f"Invalid response: {last_error}. Return only the required JSON object."
                    ),
                }
            ]
        raise ValueError(f"LLM critic failed validation: {last_error}")

    def predict(self, example: PrefixExample) -> float:
        return float(self.predict_detail(example)["predicted_success_probability"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "schema_version": CRITIC_SCHEMA_VERSION,
            "prompt_version": CRITIC_PROMPT_VERSION,
            "model": self.model_name,
            "model_kwargs": self.model_kwargs,
            "cache_dir": str(self.cache_dir),
            "max_new_calls": self.max_new_calls,
        }
