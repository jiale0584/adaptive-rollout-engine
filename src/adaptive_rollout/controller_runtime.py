from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptive_rollout.budget_estimator import (
    BudgetQuery,
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.controller import (
    AdaptiveAllocationController,
    BudgetValueEstimate,
    CostAwareContrastiveController,
    ControllerCandidate,
    ControllerContext,
    FixedAllocationController,
    RemainingBudget,
    TraceContrastiveController,
)
from adaptive_rollout.contrastive import IncrementalActionCost
from adaptive_rollout.dataset import checkpoint_fingerprint
from adaptive_rollout.estimator import LogisticPredictor
from adaptive_rollout.features import extract_prefix_features
from adaptive_rollout.runner import (
    ContinuationFailure,
    _find_checkpoint,
    run_checkpoint_continuation,
    run_root_rollout,
    validate_sandbox_provider,
)
from adaptive_rollout.rl_metrics import compute_rl_oriented_metrics


CONTROLLER_RUN_SCHEMA_VERSION = "are-controller-run-v0.3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _identity(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _tree_node_id(candidate_id: str, fingerprint: str) -> str:
    return f"node-{_identity({'candidate_id': candidate_id, 'fingerprint': fingerprint})[:16]}"


def _budget(value: dict[str, Any]) -> RemainingBudget:
    return RemainingBudget(
        model_calls=int(value["model_calls"]),
        cost_usd=float(value["cost_usd"]),
        wall_seconds=float(value["wall_seconds"]),
        input_tokens=(
            int(value["input_tokens"]) if value.get("input_tokens") is not None else None
        ),
        output_tokens=(
            int(value["output_tokens"])
            if value.get("output_tokens") is not None
            else None
        ),
        max_output_tokens_per_call=(
            int(value["max_output_tokens_per_call"])
            if value.get("max_output_tokens_per_call") is not None
            else None
        ),
    )


def _remaining_after(
    budget: RemainingBudget, *, calls: int, cost: float, wall: float, tokens: dict[str, int]
) -> RemainingBudget:
    return RemainingBudget(
        model_calls=max(0, budget.model_calls - calls),
        cost_usd=max(0.0, round(budget.cost_usd - cost, 12)),
        wall_seconds=max(0.0, budget.wall_seconds - wall),
        input_tokens=(
            max(0, budget.input_tokens - tokens["input_tokens"])
            if budget.input_tokens is not None
            else None
        ),
        output_tokens=(
            max(0, budget.output_tokens - tokens["output_tokens"])
            if budget.output_tokens is not None
            else None
        ),
        max_output_tokens_per_call=budget.max_output_tokens_per_call,
    )


def _suffix_tokens(branch_record_path: Path, pre_calls: int) -> dict[str, int]:
    record = json.loads(branch_record_path.read_text(encoding="utf-8"))
    agent_steps = [step for step in record.get("steps", []) if step.get("source") == "agent"]
    usage = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}
    for step in agent_steps[pre_calls:]:
        step_usage = step.get("usage") or {}
        for key in usage:
            usage[key] += int(step_usage.get(key) or 0)
    return usage


def _checkpoint_prefix_usage(
    path: Path,
    manifest: dict[str, Any],
    *,
    end_to_end_wall_seconds: float | None = None,
) -> dict[str, Any]:
    state = json.loads((path / "agent_state.json").read_text(encoding="utf-8"))
    tokens = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}
    for message in state.get("messages") or []:
        extra = message.get("extra") or {}
        usage = (extra.get("response") or {}).get("usage") or extra.get("usage") or {}
        tokens["input_tokens"] += int(usage.get("prompt_tokens") or 0)
        tokens["output_tokens"] += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        tokens["cached_tokens"] += int(details.get("cached_tokens") or 0)
    agent_wall_seconds = float(
        (state.get("runtime_state") or {}).get("elapsed_seconds", 0.0)
    )
    return {
        "model_calls": int(manifest["agent"]["api_calls"]),
        "cost_usd": float(manifest["agent"]["cost_usd"]),
        "wall_seconds": (
            float(end_to_end_wall_seconds)
            if end_to_end_wall_seconds is not None
            else agent_wall_seconds
        ),
        "wall_seconds_source": (
            "configured_end_to_end"
            if end_to_end_wall_seconds is not None
            else "agent_elapsed_fallback"
        ),
        **tokens,
    }


@dataclass
class RuntimeCandidate:
    candidate_id: str
    task_id: str
    checkpoint_id: str
    original_path: Path | None
    original_manifest: dict[str, Any] | None
    original_fingerprint: str
    prefix_wall_seconds: float | None = None
    branch_count: int = 0
    continuation_count: int = 0
    rewards: list[float] = field(default_factory=list)
    latest_path: Path | None = None
    latest_node_id: str | None = None
    root_success_probability: float | None = None
    root_probability_source: str | None = None
    factual_reward: float | None = None
    factual_reward_provenance: str | None = None


@dataclass
class RuntimeAction:
    action_index: int
    candidate_id: str
    action: str
    checkpoint_path: Path | None
    manifest: dict[str, Any] | None
    fingerprint: str
    budget: RemainingBudget
    branch_id: str
    job_name: str
    experiment_identity: str
    decision_path: Path
    decision_record: dict[str, Any]
    parent_node_id: str
    contrast_group_id: str
    attempts: int = 0
    retry_wall_seconds: float = 0.0


def _budget_sum(values: list[RemainingBudget]) -> RemainingBudget:
    def optional_sum(field: str) -> int | None:
        items = [getattr(value, field) for value in values]
        return sum(item for item in items if item is not None) if any(
            item is not None for item in items
        ) else None

    return RemainingBudget(
        model_calls=sum(value.model_calls for value in values),
        cost_usd=sum(value.cost_usd for value in values),
        wall_seconds=sum(value.wall_seconds for value in values),
        input_tokens=optional_sum("input_tokens"),
        output_tokens=optional_sum("output_tokens"),
        max_output_tokens_per_call=None,
    )


def _available_budget(
    remaining: RemainingBudget, reservations: list[RemainingBudget]
) -> RemainingBudget:
    reserved = _budget_sum(reservations)
    return _remaining_after(
        remaining,
        calls=reserved.model_calls,
        cost=reserved.cost_usd,
        wall=reserved.wall_seconds,
        tokens={
            "input_tokens": reserved.input_tokens or 0,
            "output_tokens": reserved.output_tokens or 0,
        },
    )


def _budget_overrun(
    reserved: RemainingBudget,
    *,
    calls: int,
    cost: float,
    wall: float,
    tokens: dict[str, int],
) -> dict[str, float | int]:
    overrun: dict[str, float | int] = {}
    for key, actual, limit in (
        ("model_calls", calls, reserved.model_calls),
        ("cost_usd", cost, reserved.cost_usd),
        ("wall_seconds", wall, reserved.wall_seconds),
        ("input_tokens", tokens["input_tokens"], reserved.input_tokens),
        ("output_tokens", tokens["output_tokens"], reserved.output_tokens),
    ):
        if limit is not None and actual > limit:
            overrun[key] = actual - limit
    return overrun


def _budget_fits(required: RemainingBudget, available: RemainingBudget) -> bool:
    return not (
        required.model_calls > available.model_calls
        or required.cost_usd > available.cost_usd
        or required.wall_seconds > available.wall_seconds
        or (
            required.input_tokens is not None
            and available.input_tokens is not None
            and required.input_tokens > available.input_tokens
        )
        or (
            required.output_tokens is not None
            and available.output_tokens is not None
            and required.output_tokens > available.output_tokens
        )
    )


def _cleanup_alibaba_sandboxes(experiment_id: str, env: dict[str, str]) -> int:
    if not env.get("E2B_API_KEY"):
        return 0
    harbor = shutil.which("harbor")
    if harbor is None:
        return 0
    python = Path(harbor).resolve().parent / "python"
    if not python.exists():
        return 0
    script = """
from e2b import Sandbox
from e2b.sandbox.sandbox_api import SandboxQuery
import sys

paginator = Sandbox.list(query=SandboxQuery(metadata={"are_experiment_id": sys.argv[1]}))
count = 0
while True:
    rows = paginator.next_items()
    for row in rows:
        Sandbox.connect(row.sandbox_id).kill()
        count += 1
    if not paginator.has_next:
        break
print(count)
"""
    try:
        completed = subprocess.run(
            [str(python), "-c", script, experiment_id],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return -1
    return int(completed.stdout.strip() or 0)


def run_controller(config: dict[str, Any], *, config_base: Path) -> Path:
    if config.get("trace_two_stage") and not config.get("_trace_stage_child"):
        from adaptive_rollout.trace_runtime import run_trace_two_stage

        return run_trace_two_stage(
            config,
            config_base=config_base,
            stage_runner=lambda child, base: run_controller(child, config_base=base),
        )
    experiment_id = str(config["experiment_id"])
    output_dir = Path(config["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (config_base / output_dir).resolve()
    final_path = output_dir / "controller_run.json"
    if final_path.exists():
        raise FileExistsError(f"Controller run already completed: {final_path}")
    swebench_root = Path(config["swebench_root"]).expanduser().resolve()
    model = str(config.get("model", "deepseek/deepseek-flash"))
    sampling = dict(config.get("sampling") or {})
    provider = str(config.get("sandbox_provider", "alibaba-e2b"))
    env = os.environ.copy()
    if not env.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not loaded")
    validate_sandbox_provider(provider, env)
    env["ARE_CONTROLLER_EXPERIMENT_ID"] = experiment_id
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        (str(project_root / "src"), str(swebench_root / "v2" / "tooling"))
    )

    strategy_name = str(config.get("strategy", "adaptive"))
    contrastive_strategies = {"trace_contrastive", "cost_aware_contrastive"}
    if strategy_name not in {"root", "fixed", "adaptive", *contrastive_strategies}:
        raise ValueError(
            "strategy must be 'root', 'fixed', 'adaptive', "
            "'trace_contrastive', or 'cost_aware_contrastive'"
        )
    candidate_origin = str(
        config.get("candidate_origin", "root" if strategy_name == "root" else "checkpoint")
    )
    if candidate_origin not in {"root", "checkpoint"}:
        raise ValueError("candidate_origin must be 'root' or 'checkpoint'")
    if strategy_name in {"root", "fixed", "adaptive"}:
        expected_origin = "root" if strategy_name == "root" else "checkpoint"
        if candidate_origin != expected_origin:
            raise ValueError(f"{strategy_name} requires candidate_origin={expected_origin}")
    root_mode = candidate_origin == "root"
    sources = []
    for raw in config.get("evidence_sources") or []:
        path = Path(raw["path"]).expanduser()
        if not path.is_absolute():
            path = config_base / path
        sources.append(
            EvidenceSource(
                path.resolve(), str(raw["role"]), raw.get("continuations_sha256")
            )
        )
    task_allowlist = config.get("estimator_task_allowlist")
    estimator_strategies = {"adaptive", *contrastive_strategies}
    requires_estimator = strategy_name in estimator_strategies and (
        not root_mode or config.get("formal_protocol")
    )
    predictor = None
    predictor_version = None
    predictor_sha256 = None
    raw_predictor = config.get("logistic_model")
    if raw_predictor is not None and requires_estimator:
        predictor_path = Path(raw_predictor["path"]).expanduser()
        if not predictor_path.is_absolute():
            predictor_path = config_base / predictor_path
        predictor_path = predictor_path.resolve()
        predictor_bytes = predictor_path.read_bytes()
        predictor_sha256 = hashlib.sha256(predictor_bytes).hexdigest()
        expected_hash = raw_predictor.get("sha256")
        if expected_hash is not None and predictor_sha256 != expected_hash:
            raise ValueError(f"Logistic model hash mismatch for {predictor_path}")
        predictor_payload = json.loads(predictor_bytes)
        predictor = LogisticPredictor.from_dict(
            predictor_payload.get("logistic", predictor_payload)
        )
        predictor_version = predictor_payload.get("model_version") or raw_predictor.get(
            "version"
        )
        if not predictor_version:
            raise ValueError("Logistic model requires a model_version")
    if config.get("formal_protocol") and requires_estimator:
        if not task_allowlist:
            raise ValueError("Formal Adaptive runs require estimator_task_allowlist")
        if not sources or any(source.sha256 is None for source in sources):
            raise ValueError("Formal Adaptive runs require hash-pinned evidence sources")
        if raw_predictor is not None and raw_predictor.get("sha256") is None:
            raise ValueError("Formal Adaptive runs require a hash-pinned logistic model")
    estimator = (
        SmoothedEmpiricalBudgetEstimator.from_sources(
            sources,
            prior_strength=float(config.get("prior_strength", 2.0)),
            allowed_task_ids=set(task_allowlist) if task_allowlist is not None else None,
            predictor=predictor,
            predictor_version=str(predictor_version) if predictor_version is not None else None,
            predictor_sha256=predictor_sha256,
        )
        if requires_estimator
        else None
    )
    total_budget = _budget(config["total_budget"])
    action_budget = _budget(config["action_budget"])
    default_post_rollout_reserve = min(
        300.0, max(1.0, action_budget.wall_seconds * 0.2)
    )
    post_rollout_wall_reserve = float(
        config.get("post_rollout_wall_reserve_seconds", default_post_rollout_reserve)
    )
    if not 0 < post_rollout_wall_reserve < action_budget.wall_seconds:
        raise ValueError(
            "post_rollout_wall_reserve_seconds must be positive and below action wall budget"
        )
    output_cap = action_budget.max_output_tokens_per_call
    if output_cap is not None and (
        sampling.get("max_tokens") is None or int(sampling["max_tokens"]) > output_cap
    ):
        raise ValueError(
            "sampling.max_tokens must be set at or below max_output_tokens_per_call"
        )
    if action_budget.cost_usd > float(config.get("max_action_cost_usd", action_budget.cost_usd)):
        raise ValueError("action_budget exceeds max_action_cost_usd")
    if (
        action_budget.output_tokens is not None
        and action_budget.max_output_tokens_per_call is not None
        and action_budget.output_tokens
        < action_budget.model_calls * action_budget.max_output_tokens_per_call
    ):
        raise ValueError(
            "action_budget.output_tokens cannot safely reserve the configured per-call cap"
        )
    max_actions = int(config["max_actions"])
    if max_actions <= 0:
        raise ValueError("max_actions must be greater than zero")

    candidates: dict[str, RuntimeCandidate] = {}
    raw_candidates = (
        config.get("root_tasks") if root_mode else config.get("candidates")
    ) or []
    for raw in raw_candidates:
        task_id = str(raw["task_id"])
        candidate_id = str(raw["candidate_id"])
        if candidate_id in candidates:
            raise ValueError(f"Duplicate candidate_id: {candidate_id}")
        if root_mode:
            task_dir = swebench_root / "v2" / "tasks" / task_id
            if not task_dir.is_dir():
                raise ValueError(f"Root task directory not found: {task_dir}")
            candidates[candidate_id] = RuntimeCandidate(
                candidate_id=candidate_id,
                task_id=task_id,
                checkpoint_id="root",
                original_path=None,
                original_manifest=None,
                original_fingerprint=_identity({"origin": "root", "task_id": task_id}),
                root_success_probability=None,
            )
            configured_probability = (
                float(raw["success_probability"])
                if raw.get("success_probability") is not None
                else None
            )
            if (
                config.get("formal_protocol")
                and strategy_name in contrastive_strategies
            ):
                assert estimator is not None
                probability = float(estimator.constant.probability)
                if (
                    configured_probability is not None
                    and abs(configured_probability - probability) > 1e-12
                ):
                    raise ValueError(
                        "Configured root probability differs from hash-pinned development evidence"
                    )
                candidates[candidate_id].root_probability_source = (
                    "hash_pinned_development_evidence_global_constant"
                )
            else:
                probability = configured_probability
                candidates[candidate_id].root_probability_source = (
                    "configured_root_predictor"
                    if probability is not None
                    else None
                )
            candidates[candidate_id].root_success_probability = probability
            if strategy_name in contrastive_strategies and probability is None:
                raise ValueError(
                    "Contrastive root candidates require success_probability"
                )
            if probability is not None and not 0.0 <= probability <= 1.0:
                raise ValueError("root success_probability must be in [0, 1]")
            continue
        path = Path(raw["checkpoint_path"]).expanduser()
        if not path.is_absolute():
            path = config_base / path
        path = path.resolve()
        manifest, _ = load_checkpoint(path)
        if manifest.get("task_id") != task_id:
            raise ValueError(f"Checkpoint task mismatch for {path}")
        expected_step = raw.get("expected_step")
        if expected_step is not None and manifest.get("step") != int(expected_step):
            raise ValueError(f"Checkpoint step mismatch for {path}")
        prefix_wall_seconds = raw.get("prefix_wall_seconds")
        if prefix_wall_seconds is not None and float(prefix_wall_seconds) < 0:
            raise ValueError("prefix_wall_seconds cannot be negative")
        if (
            config.get("formal_protocol")
            and not root_mode
            and prefix_wall_seconds is None
        ):
            raise ValueError("Formal checkpoint candidates require prefix_wall_seconds")
        candidates[candidate_id] = RuntimeCandidate(
            candidate_id=candidate_id,
            task_id=task_id,
            checkpoint_id=str(raw.get("checkpoint_id") or path.name),
            original_path=path,
            original_manifest=manifest,
            original_fingerprint=checkpoint_fingerprint(manifest),
            prefix_wall_seconds=(
                float(prefix_wall_seconds) if prefix_wall_seconds is not None else None
            ),
            factual_reward=(
                float(raw["factual_reward"])
                if raw.get("factual_reward") is not None
                else (
                    float(raw["verified_endpoint_reward"])
                    if raw.get("verified_endpoint_reward") is not None
                    else None
                )
            ),
            factual_reward_provenance=(
                "verified_endpoint_reward"
                if raw.get("verified_endpoint_reward") is not None
                else (
                    str(raw["factual_reward_provenance"])
                    if raw.get("factual_reward_provenance") is not None
                    else None
                )
            ),
        )
        if raw.get("factual_reward") is not None and raw.get("verified_endpoint_reward") is not None:
            raise ValueError("Candidate cannot specify both factual_reward and verified_endpoint_reward")
        factual_reward = candidates[candidate_id].factual_reward
        if factual_reward is not None:
            if factual_reward not in (0.0, 1.0):
                raise ValueError("factual_reward must be binary")
            if not raw.get("factual_reward_provenance"):
                if raw.get("verified_endpoint_reward") is None:
                    raise ValueError("factual_reward requires factual_reward_provenance")
            if config.get("formal_protocol"):
                raise ValueError(
                    "Formal evaluation candidates cannot inject factual_reward labels"
                )
    if not candidates:
        raise ValueError("Controller requires at least one candidate")
    if root_mode and len({row.task_id for row in candidates.values()}) != len(
        candidates
    ):
        raise ValueError("Root candidates must use distinct task IDs")

    strategy_config = dict(config.get("strategy_config") or {})
    if strategy_name == "adaptive":
        strategy = AdaptiveAllocationController(**strategy_config)
    elif strategy_name == "trace_contrastive":
        strategy = TraceContrastiveController(**strategy_config)
    elif strategy_name == "cost_aware_contrastive":
        strategy = CostAwareContrastiveController(**strategy_config)
    elif strategy_name == "fixed":
        fixed_plan = list(config.get("fixed_plan") or [])
        for item in fixed_plan:
            if str(item.get("candidate_id")) not in candidates:
                raise ValueError(f"Unknown fixed-plan candidate: {item.get('candidate_id')}")
            if str(item.get("action", "branch")) not in {"branch", "continue"}:
                raise ValueError(f"Unsupported fixed action: {item.get('action')}")
        strategy = FixedAllocationController(plan=fixed_plan)
    elif strategy_name == "root":
        root_plan = list(config.get("root_plan") or [])
        if not root_plan:
            root_plan = [
                {"candidate_id": candidate_id, "action": "root"}
                for candidate_id in candidates
            ]
        for item in root_plan:
            if str(item.get("candidate_id")) not in candidates:
                raise ValueError(f"Unknown root-plan candidate: {item.get('candidate_id')}")
            if str(item.get("action", "root")) != "root":
                raise ValueError("Root plan actions must be 'root'")
        strategy = FixedAllocationController(plan=root_plan)
    else:
        raise AssertionError(f"Unhandled strategy: {strategy_name}")

    source_prefix_usage: dict[tuple[str, str], dict[str, Any]] = {}
    for candidate in candidates.values():
        if candidate.original_manifest is None:
            continue
        source = (candidate.task_id, str(candidate.original_manifest.get("run_id")))
        assert candidate.original_path is not None
        usage = _checkpoint_prefix_usage(
            candidate.original_path,
            candidate.original_manifest,
            end_to_end_wall_seconds=candidate.prefix_wall_seconds,
        )
        if usage["model_calls"] > source_prefix_usage.get(source, {}).get(
            "model_calls", -1
        ):
            source_prefix_usage[source] = usage
    prefix_usage = {
        key: sum(float(row[key]) for row in source_prefix_usage.values())
        for key in (
            "model_calls",
            "cost_usd",
            "wall_seconds",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
        )
    }
    prefix_usage["model_calls"] = int(prefix_usage["model_calls"])
    prefix_usage["input_tokens"] = int(prefix_usage["input_tokens"])
    prefix_usage["cached_tokens"] = int(prefix_usage["cached_tokens"])
    prefix_usage["output_tokens"] = int(prefix_usage["output_tokens"])
    wall_sources = {row["wall_seconds_source"] for row in source_prefix_usage.values()}
    prefix_usage["wall_seconds_accounting"] = (
        next(iter(wall_sources)) if len(wall_sources) == 1 else "mixed"
    )
    shared_prefix_accounting = str(config.get("shared_prefix_accounting", "charged_here"))
    if shared_prefix_accounting not in {"charged_here", "externally_charged"}:
        raise ValueError("shared_prefix_accounting must be charged_here or externally_charged")
    shared_prefix_cost = (
        float(prefix_usage["cost_usd"])
        if shared_prefix_accounting == "charged_here"
        else 0.0
    )
    measured_prefix_budget = RemainingBudget(
        model_calls=int(prefix_usage["model_calls"]),
        cost_usd=float(prefix_usage["cost_usd"]),
        wall_seconds=float(prefix_usage["wall_seconds"]),
        input_tokens=int(prefix_usage["input_tokens"]),
        output_tokens=int(prefix_usage["output_tokens"]),
    )
    prefix_budget = (
        measured_prefix_budget
        if shared_prefix_accounting == "charged_here"
        else RemainingBudget(0, 0.0, 0.0, 0, 0)
    )
    formal_prefix_budget = config.get("prefix_budget")
    if config.get("formal_protocol") and not root_mode:
        if formal_prefix_budget is None:
            raise ValueError("Formal checkpoint runs require prefix_budget")
        if not _budget_fits(measured_prefix_budget, _budget(formal_prefix_budget)):
            raise ValueError("Checkpoint prefix usage exceeds its formal prefix budget")
    if not _budget_fits(prefix_budget, total_budget):
        raise ValueError("Deduplicated checkpoint prefix usage exceeds total budget")
    remaining = _remaining_after(
        total_budget,
        calls=prefix_budget.model_calls,
        cost=prefix_budget.cost_usd,
        wall=prefix_budget.wall_seconds,
        tokens={
            "input_tokens": prefix_budget.input_tokens or 0,
            "output_tokens": prefix_budget.output_tokens or 0,
        },
    )
    observations: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    tree_nodes: dict[str, dict[str, Any]] = {}
    tree_edges: list[dict[str, Any]] = []
    for candidate in candidates.values():
        node_id = _tree_node_id(candidate.candidate_id, candidate.original_fingerprint)
        candidate.latest_node_id = node_id
        tree_nodes[node_id] = {
            "node_id": node_id,
            "candidate_id": candidate.candidate_id,
            "task_id": candidate.task_id,
            "kind": "root" if root_mode else "checkpoint",
            "checkpoint_id": candidate.checkpoint_id,
            "checkpoint_fingerprint": candidate.original_fingerprint,
            "checkpoint_path": (
                str(candidate.original_path) if candidate.original_path is not None else None
            ),
            "parent_node_id": None,
            "created_by_decision_index": None,
            "observed_endpoint_reward": candidate.factual_reward,
            "matched_terminal_factual_reward": (
                candidate.factual_reward
                if candidate.factual_reward_provenance == "root_terminal_factual_suffix"
                else None
            ),
            "verified_endpoint_reward": (
                candidate.factual_reward
                if candidate.factual_reward_provenance == "verified_endpoint_reward"
                else None
            ),
            "terminal_reward": None,
            "factual_reward_provenance": candidate.factual_reward_provenance,
        }
    failure_dir = output_dir / "failures"
    infrastructure_failures = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(failure_dir.glob("failure-*.json"))
    ]
    max_branches = int(config.get("max_branches_per_candidate", max_actions))
    max_continuations = int(config.get("max_continuations_per_candidate", max_actions))
    max_concurrent = int(config.get("max_concurrent_rollouts", 1))
    max_retries = int(config.get("max_action_retries", 1))
    if max_concurrent <= 0:
        raise ValueError("max_concurrent_rollouts must be greater than zero")
    if max_retries < 0:
        raise ValueError("max_action_retries cannot be negative")
    active: dict[concurrent.futures.Future, RuntimeAction] = {}
    reservations: dict[int, RemainingBudget] = {}
    resume_actions: list[RuntimeAction] = []
    run_started_at = _now()
    run_started = time.monotonic()
    controller_decision_seconds = 0.0
    stop_decision_record: dict[str, Any] | None = None
    cleanup = lambda: _cleanup_alibaba_sandboxes(experiment_id, env)
    cleanup_registered = provider == "alibaba-e2b" and bool(env.get("E2B_API_KEY"))
    if cleanup_registered:
        atexit.register(cleanup)

    existing_decision_paths = sorted((output_dir / "decisions").glob("decision-*.json"))
    for expected_index, decision_path in enumerate(existing_decision_paths):
        record = json.loads(decision_path.read_text(encoding="utf-8"))
        if int(record.get("decision_index", -1)) != expected_index:
            raise RuntimeError("Persisted Controller decisions are not contiguous")
        decisions.append(record)
        decision = record.get("decision") or {}
        if decision.get("action") == "stop":
            stop_decision_record = record
            continue
        if record.get("status") == "completed" and record.get("observation"):
            observations.append(record["observation"])
            continue
        if record.get("status") == "failed":
            usage = record.get("settled_usage") or {}
            remaining = _remaining_after(
                remaining,
                calls=int(usage.get("model_calls", 0)),
                cost=float(usage.get("cost_usd", 0.0)),
                wall=float(usage.get("wall_seconds", 0.0)),
                tokens={
                    "input_tokens": int(usage.get("input_tokens", 0)),
                    "output_tokens": int(usage.get("output_tokens", 0)),
                },
            )
            continue
        execution = record.get("execution")
        if not execution:
            raise RuntimeError(
                f"Cannot safely resume incomplete legacy decision: {decision_path}"
            )
        checkpoint_path = (
            Path(execution["checkpoint_path"])
            if execution.get("checkpoint_path") is not None
            else None
        )
        manifest = None
        if checkpoint_path is not None:
            manifest, _ = load_checkpoint(checkpoint_path)
        row = RuntimeAction(
            action_index=expected_index,
            candidate_id=str(decision["candidate_id"]),
            action=str(decision["action"]),
            checkpoint_path=checkpoint_path,
            manifest=manifest,
            fingerprint=str(execution["checkpoint_fingerprint"]),
            budget=_budget(record["reserved_budget"]),
            branch_id=str(execution["branch_id"]),
            job_name=str(execution["job_name"]),
            experiment_identity=str(execution["experiment_identity"]),
            decision_path=decision_path,
            decision_record=record,
            parent_node_id=str(
                execution.get("parent_node_id")
                or _tree_node_id(str(decision["candidate_id"]), str(execution["checkpoint_fingerprint"]))
            ),
            contrast_group_id=str(
                execution.get("contrast_group_id")
                or execution.get("parent_node_id")
                or _tree_node_id(str(decision["candidate_id"]), str(execution["checkpoint_fingerprint"]))
            ),
            attempts=int(record.get("attempt", 0)),
            retry_wall_seconds=float(record.get("retry_wall_seconds", 0.0)),
        )
        if row.retry_wall_seconds:
            remaining = _remaining_after(
                remaining,
                calls=0,
                cost=0.0,
                wall=row.retry_wall_seconds,
                tokens={"input_tokens": 0, "output_tokens": 0},
            )
        reservations[expected_index] = row.budget
        resume_actions.append(row)

    for observation in sorted(
        observations,
        key=lambda row: (row.get("completed_at", ""), row["decision_index"]),
    ):
        remaining = _remaining_after(
            remaining,
            calls=int(observation["incremental_calls"]),
            cost=float(observation["incremental_cost_usd"]),
            wall=float(observation["timing"]["rollout_wall_seconds"])
            + float(observation["timing"]["regrade_wall_seconds"])
            + float(observation.get("retry_wall_seconds", 0.0)),
            tokens=observation["incremental_tokens"],
        )
        candidate = candidates[observation["candidate_id"]]
        candidate.rewards.append(float(observation["reward"]))
        if estimator is not None and observation["action"] != "root":
            estimator.observe(
                BudgetQuery(
                    task_id=candidate.task_id,
                    checkpoint_fingerprint=str(observation["origin_fingerprint"]),
                    model=model,
                    sampling_config=dict(observation.get("sampling_config") or sampling),
                    budget=_budget(observation["budget"]),
                ),
                reward=float(observation["reward"]),
                incremental_calls=int(observation["incremental_calls"]),
                incremental_cost_usd=float(observation["incremental_cost_usd"]),
                observation_id=str(
                    observation.get("experiment_identity")
                    or f"{experiment_id}:{observation['decision_index']}"
                ),
            )
        if observation["action"] in {"branch", "root"}:
            candidate.branch_count += 1
        else:
            candidate.continuation_count += 1
        next_path = observation.get("next_checkpoint_path")
        candidate.latest_path = Path(next_path) if next_path and Path(next_path).exists() else None
        parent_node_id = str(
            observation.get("parent_node_id")
            or _tree_node_id(candidate.candidate_id, observation["origin_fingerprint"])
        )
        observation.setdefault("parent_node_id", parent_node_id)
        observation.setdefault("contrast_group_id", parent_node_id)
        observation.setdefault("task_id", candidate.task_id)
        child_node_id = str(
            observation.get("child_node_id")
            or f"leaf-action-{int(observation['decision_index']):03d}"
        )
        candidate.latest_node_id = child_node_id
        tree_nodes.setdefault(
            child_node_id,
            {
                "node_id": child_node_id,
                "candidate_id": candidate.candidate_id,
                "task_id": candidate.task_id,
                "kind": "checkpoint" if next_path else "terminal",
                "checkpoint_id": None,
                "checkpoint_fingerprint": observation.get("child_checkpoint_fingerprint"),
                "checkpoint_path": next_path,
                "parent_node_id": parent_node_id,
                "created_by_decision_index": observation["decision_index"],
                "observed_endpoint_reward": (
                    observation["reward"] if next_path else None
                ),
                "terminal_reward": observation["reward"] if not next_path else None,
                "factual_reward_provenance": "verified_endpoint_reward",
            },
        )
        tree_edges.append(
            {
                "parent_node_id": parent_node_id,
                "child_node_id": child_node_id,
                "decision_index": observation["decision_index"],
                "action": observation["action"],
                "reward": observation["reward"],
                "contrast_group_id": observation.get(
                    "contrast_group_id", parent_node_id
                ),
            }
        )
    if strategy_name in {"fixed", "root"}:
        strategy.position = sum(
            (record.get("decision") or {}).get("action") in {"branch", "continue", "root"}
            for record in decisions
        )

    def options() -> tuple[
        list[ControllerCandidate],
        dict[
            tuple[str, str],
            tuple[Path | None, dict[str, Any] | None, str, str, str],
        ],
    ]:
        controller_candidates: list[ControllerCandidate] = []
        option_paths: dict[
            tuple[str, str],
            tuple[Path | None, dict[str, Any] | None, str, str, str],
        ] = {}
        active_actions = list(active.values())
        for candidate in candidates.values():
            active_branches = sum(
                row.candidate_id == candidate.candidate_id
                and row.action in {"branch", "root"}
                for row in active_actions
            )
            candidate_is_active = any(
                row.candidate_id == candidate.candidate_id for row in active_actions
            )
            option_specs: list[
                tuple[str, Path | None, dict[str, Any] | None, str, str]
            ] = []
            original_node_id = _tree_node_id(
                candidate.candidate_id, candidate.original_fingerprint
            )
            if root_mode:
                max_roots = int(config.get("max_root_rollouts_per_task", max_actions))
                if candidate.branch_count + active_branches < max_roots:
                    option_specs.append(
                        (
                            "root",
                            None,
                            None,
                            candidate.original_fingerprint,
                            original_node_id,
                        )
                    )
            elif candidate.original_path is not None and candidate.original_manifest is not None:
                if (
                    candidate.branch_count + active_branches < max_branches
                    and (strategy_name != "adaptive" or active_branches == 0)
                ):
                    option_specs.append(
                        (
                            "branch",
                            candidate.original_path,
                            candidate.original_manifest,
                            candidate.original_fingerprint,
                            original_node_id,
                        )
                    )
            if (
                not root_mode
                and
                not candidate_is_active
                and candidate.latest_path is not None
                and candidate.continuation_count < max_continuations
                and (
                    strategy_name in contrastive_strategies
                    or not candidate.rewards
                    or candidate.rewards[-1] <= 0
                )
            ):
                latest_manifest, _ = load_checkpoint(candidate.latest_path)
                option_specs.append(
                    (
                        "continue",
                        candidate.latest_path,
                        latest_manifest,
                        checkpoint_fingerprint(latest_manifest),
                        candidate.latest_node_id
                        or _tree_node_id(
                            candidate.candidate_id,
                            checkpoint_fingerprint(latest_manifest),
                        ),
                    )
                )
            for action, path, manifest, fingerprint, parent_node_id in option_specs:
                contrast_group_id = parent_node_id
                group_rewards = tuple(
                    float(row["reward"])
                    for row in observations
                    if row.get("contrast_group_id") == contrast_group_id
                )
                parent_factual_reward = tree_nodes.get(parent_node_id, {}).get(
                    "observed_endpoint_reward"
                )
                if parent_factual_reward is not None:
                    group_rewards = (float(parent_factual_reward), *group_rewards)
                budget_config = {
                    "remaining_api_calls": action_budget.model_calls,
                    "remaining_cost_usd": action_budget.cost_usd,
                    "remaining_wall_seconds": action_budget.wall_seconds,
                }
                if action == "root":
                    features = {}
                    probability = candidate.root_success_probability
                    estimate = (
                        BudgetValueEstimate(
                            success_probability=float(probability),
                            sample_count=len(group_rewards),
                            expected_incremental_cost_usd=action_budget.cost_usd,
                            budget=action_budget,
                            uncertainty_lower=0.0,
                            uncertainty_upper=1.0,
                            source=candidate.root_probability_source
                            or "configured_root_predictor",
                            successes=sum(group_rewards),
                        )
                        if probability is not None
                        else None
                    )
                else:
                    assert path is not None
                    features = extract_prefix_features(
                        path, remaining_budget=budget_config, sampling_config=sampling
                    )
                    estimate = (
                        estimator.estimate(
                            BudgetQuery(
                                task_id=candidate.task_id,
                                checkpoint_fingerprint=fingerprint,
                                model=model,
                                sampling_config=sampling,
                                budget=action_budget,
                                checkpoint_features=features,
                            )
                        )
                        if estimator is not None
                        else None
                    )
                controller_candidates.append(
                    ControllerCandidate(
                        candidate_id=candidate.candidate_id,
                        task_id=candidate.task_id,
                        checkpoint_fingerprint=fingerprint,
                        checkpoint_features=features,
                        estimate=estimate,
                        branch_count=candidate.branch_count,
                        continuation_count=candidate.continuation_count,
                        observed_rewards=group_rewards,
                        action=action,  # type: ignore[arg-type]
                        shared_prefix_cost_usd=(
                            float(candidate.original_manifest["agent"]["cost_usd"])
                            if candidate.original_manifest is not None
                            else 0.0
                        ),
                        contrast_group_id=contrast_group_id,
                        parent_node_id=parent_node_id,
                        remaining_group_capacity=(
                            max_roots - candidate.branch_count - active_branches
                            if action == "root"
                            else (
                                max_branches
                                - candidate.branch_count
                                - active_branches
                                if action == "branch"
                                else max_continuations
                                - candidate.continuation_count
                            )
                        ),
                        contrast_reference_kind=(
                            str(
                                tree_nodes.get(parent_node_id, {}).get(
                                    "factual_reward_provenance"
                                )
                            )
                            if parent_factual_reward is not None
                            else "unobserved_prefix_bootstrap"
                        ),
                        expected_action_cost=IncrementalActionCost(
                            model_calls=action_budget.model_calls,
                            model_cost_usd=(
                                estimate.expected_incremental_cost_usd
                                if estimate is not None
                                else action_budget.cost_usd
                            ),
                            input_tokens=action_budget.input_tokens or 0,
                            output_tokens=action_budget.output_tokens or 0,
                            checkpoint_creation_seconds=(
                                0.0
                                if action == "root"
                                else float(
                                    (config.get("contrastive_cost_model") or {}).get(
                                        "checkpoint_creation_seconds", 0.0
                                    )
                                )
                            ),
                            checkpoint_restore_seconds=(
                                0.0
                                if action == "root"
                                else float(
                                    (config.get("contrastive_cost_model") or {}).get(
                                        "checkpoint_restore_seconds", 0.0
                                    )
                                )
                            ),
                            sandbox_seconds=float(
                                (config.get("contrastive_cost_model") or {}).get(
                                    "sandbox_seconds",
                                    max(
                                        0.0,
                                        action_budget.wall_seconds
                                        - post_rollout_wall_reserve
                                        - float(
                                            (
                                                config.get("contrastive_cost_model")
                                                or {}
                                            ).get("checkpoint_creation_seconds", 0.0)
                                        )
                                        - float(
                                            (
                                                config.get("contrastive_cost_model")
                                                or {}
                                            ).get("checkpoint_restore_seconds", 0.0)
                                        ),
                                    ),
                                )
                            ),
                            verifier_regrade_seconds=float(
                                (config.get("contrastive_cost_model") or {}).get(
                                    "verifier_regrade_seconds",
                                    post_rollout_wall_reserve,
                                )
                            ),
                            shared_prefix_cost_usd=(
                                float(candidate.original_manifest["agent"]["cost_usd"])
                                if candidate.original_manifest is not None
                                else 0.0
                            ),
                        ),
                        in_flight_group_actions=sum(
                            row.contrast_group_id == contrast_group_id
                            for row in active_actions
                        ),
                    )
                )
                option_paths[(candidate.candidate_id, action)] = (
                    path,
                    manifest,
                    fingerprint,
                    parent_node_id,
                    contrast_group_id,
                )
        return controller_candidates, option_paths

    def execute(row: RuntimeAction) -> tuple[dict[str, Any], Path, Path, str, str]:
        started_at = _now()
        attempt_job_name = (
            row.job_name
            if row.attempts == 1
            else f"{row.job_name}-try-{row.attempts}"
        )
        common = {
            "task_id": candidates[row.candidate_id].task_id,
            "model": model,
            "job_name": attempt_job_name,
            "swebench_root": swebench_root,
            "out_root": output_dir / "runs",
            "run_root": output_dir / "runs" / row.job_name,
            "env": env,
            "agent_env": ["DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}"],
            "sampling_config": sampling,
            "budget_config": {
                "remaining_api_calls": row.budget.model_calls,
                "remaining_cost_usd": row.budget.cost_usd,
                "remaining_wall_seconds": (
                    row.budget.wall_seconds - post_rollout_wall_reserve
                ),
                "total_wall_seconds": row.budget.wall_seconds,
                "prior_retry_wall_seconds": row.retry_wall_seconds,
            },
            "experiment_identity": row.experiment_identity,
            "sandbox_provider": provider,
        }
        if row.action == "root":
            summary, rollout_job, regrade_job = run_root_rollout(
                **common,
                run_id=row.branch_id,
                rollout_state_path=output_dir / "states" / f"{row.branch_id}.json",
                checkpoint_every=int(config.get("root_checkpoint_every", 0)),
            )
        else:
            assert row.checkpoint_path is not None and row.manifest is not None
            summary, rollout_job, regrade_job = run_checkpoint_continuation(
                **common,
                branch_id=row.branch_id,
                checkpoint_path=row.checkpoint_path,
                checkpoint_step=int(row.manifest["step"]),
                checkpoint_manifest=row.manifest,
                continuation_state_path=output_dir / "states" / f"{row.branch_id}.json",
                checkpoint_fingerprint=row.fingerprint,
            )
        return summary, rollout_job, regrade_job, started_at, _now()

    def submit(
        executor: concurrent.futures.ThreadPoolExecutor,
        row: RuntimeAction,
        *,
        resume_orphan: bool = False,
    ) -> None:
        if not resume_orphan:
            row.attempts += 1
        row.decision_record.update(
            {
                "status": "running",
                "attempt": row.attempts,
                "attempt_submitted_at": _now(),
                "started_at": _now(),
            }
        )
        _write_json(row.decision_path, row.decision_record)
        active[executor.submit(execute, row)] = row

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        for row in resume_actions:
            # The prior process may have completed a paid Harbor rollout before it
            # persisted local state. Reuse the same job identity so the runner can
            # discover those artifacts instead of launching a duplicate attempt.
            submit(executor, row, resume_orphan=True)
        while True:
            scheduled = False
            while (
                stop_decision_record is None
                and len(active) < max_concurrent
                and len(decisions) < max_actions
            ):
                available = _available_budget(remaining, list(reservations.values()))
                if (
                    action_budget.model_calls > available.model_calls
                    or action_budget.cost_usd > available.cost_usd
                    or action_budget.wall_seconds > available.wall_seconds
                    or (
                        action_budget.input_tokens is not None
                        and available.input_tokens is not None
                        and action_budget.input_tokens > available.input_tokens
                    )
                    or (
                        action_budget.output_tokens is not None
                        and available.output_tokens is not None
                        and action_budget.output_tokens > available.output_tokens
                    )
                ):
                    break
                controller_candidates, option_paths = options()
                # A Fixed CONTINUE may depend on an in-flight BRANCH. It must wait
                # for that checkpoint rather than observing or inventing future state.
                if strategy_name in {"fixed", "root"} and active:
                    next_item = strategy.plan[strategy.position] if strategy.position < len(strategy.plan) else None
                    if next_item is not None and not any(
                        row.candidate_id == str(next_item["candidate_id"])
                        and row.action == str(next_item.get("action", "branch"))
                        for row in controller_candidates
                    ):
                        break
                context = ControllerContext(
                    candidates=tuple(controller_candidates),
                    remaining_budget=available,
                    action_budget=action_budget,
                    completed_actions=len(observations),
                    in_flight_actions=len(active),
                    max_actions=max_actions,
                    consumed_action_slots=sum(
                        (record.get("decision") or {}).get("action") != "stop"
                        for record in decisions
                    ),
                    verified_rewards=tuple(
                        reward
                        for candidate in candidates.values()
                        for reward in candidate.rewards
                    ),
                )
                decision_started = time.monotonic()
                decision = strategy.decide(context)
                controller_decision_seconds += time.monotonic() - decision_started
                if decision.action == "stop" and active:
                    break
                action_index = len(decisions)
                decision_record = {
                    "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
                    "decision_index": action_index,
                    "decided_at": _now(),
                    "status": "completed" if decision.action == "stop" else "pending",
                    "decision": decision.to_dict(),
                    "remaining_budget_before": asdict(remaining),
                    "reserved_budget_before": asdict(
                        _budget_sum(list(reservations.values()))
                    ),
                    "available_budget_before": asdict(available),
                    "running_actions_before": sorted(
                        row.action_index for row in active.values()
                    ),
                    "observed_rewards_before": {
                        key: list(value.rewards) for key, value in candidates.items()
                    },
                }
                decision_path = output_dir / "decisions" / f"decision-{action_index:03d}.json"
                _write_json(decision_path, decision_record)
                decisions.append(decision_record)
                if decision.action == "stop":
                    stop_decision_record = decision_record
                    break
                assert decision.candidate_id is not None and decision.budget is not None
                (
                    checkpoint_path,
                    manifest,
                    fingerprint,
                    parent_node_id,
                    contrast_group_id,
                ) = option_paths[
                    (decision.candidate_id, decision.action)
                ]
                if not _budget_fits(decision.budget, available):
                    raise RuntimeError(
                        "Controller selected an action budget that exceeds available budget"
                    )
                branch_id = f"action-{action_index:03d}"
                job_name = (
                    f"{_safe(experiment_id)}-{_safe(decision.candidate_id)}-{action_index:03d}"
                )
                row = RuntimeAction(
                    action_index=action_index,
                    candidate_id=decision.candidate_id,
                    action=decision.action,
                    checkpoint_path=checkpoint_path,
                    manifest=manifest,
                    fingerprint=fingerprint,
                    budget=decision.budget,
                    branch_id=branch_id,
                    job_name=job_name,
                    experiment_identity=_identity(
                        {
                            "experiment_id": experiment_id,
                            "experiment_seed": config.get("experiment_seed"),
                            "replicate": config.get("replicate"),
                            "decision_index": action_index,
                            "action": decision.action,
                            "origin_fingerprint": fingerprint,
                            "model": model,
                            "sampling": sampling,
                            "budget": asdict(decision.budget),
                        }
                    ),
                    decision_path=decision_path,
                    decision_record=decision_record,
                    parent_node_id=parent_node_id,
                    contrast_group_id=contrast_group_id,
                )
                reservations[action_index] = decision.budget
                decision_record["reserved_budget"] = asdict(decision.budget)
                decision_record["execution"] = {
                    "origin": "root" if decision.action == "root" else "checkpoint",
                    "checkpoint_path": (
                        str(checkpoint_path) if checkpoint_path is not None else None
                    ),
                    "checkpoint_fingerprint": fingerprint,
                    "branch_id": branch_id,
                    "job_name": job_name,
                    "experiment_identity": row.experiment_identity,
                    "parent_node_id": parent_node_id,
                    "contrast_group_id": contrast_group_id,
                }
                submit(executor, row)
                scheduled = True
            if stop_decision_record is not None and not active:
                break
            if not active:
                if len(decisions) >= max_actions:
                    break
                if not scheduled:
                    # No in-flight dependency can change the legal options or budget.
                    controller_candidates, _ = options()
                    available = _available_budget(remaining, [])
                    context = ControllerContext(
                        candidates=tuple(controller_candidates),
                        remaining_budget=available,
                        action_budget=action_budget,
                        completed_actions=len(observations),
                        max_actions=max_actions,
                        consumed_action_slots=sum(
                            (record.get("decision") or {}).get("action") != "stop"
                            for record in decisions
                        ),
                        verified_rewards=tuple(
                            reward
                            for candidate in candidates.values()
                            for reward in candidate.rewards
                        ),
                    )
                    decision_started = time.monotonic()
                    decision = strategy.decide(context)
                    controller_decision_seconds += time.monotonic() - decision_started
                    action_index = len(decisions)
                    decision_record = {
                        "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
                        "decision_index": action_index,
                        "decided_at": _now(),
                        "status": "completed",
                        "decision": decision.to_dict(),
                        "remaining_budget_before": asdict(remaining),
                        "reserved_budget_before": asdict(_budget_sum([])),
                        "available_budget_before": asdict(available),
                        "running_actions_before": [],
                        "observed_rewards_before": {
                            key: list(value.rewards) for key, value in candidates.items()
                        },
                    }
                    path = output_dir / "decisions" / f"decision-{action_index:03d}.json"
                    _write_json(path, decision_record)
                    decisions.append(decision_record)
                    if decision.action != "stop":
                        raise RuntimeError("scheduler could not launch a selected action")
                    stop_decision_record = decision_record
                    break
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in sorted(done, key=lambda item: active[item].action_index):
                row = active.pop(future)
                try:
                    summary, rollout_job, regrade_job, started_at, completed_at = future.result()
                except ContinuationFailure as exc:
                    failure = {
                        "decision_index": row.action_index,
                        "attempt": row.attempts,
                        "failed_at": _now(),
                        "stage": exc.stage,
                        "recoverable": exc.recoverable,
                        "message": str(exc),
                        "partial": exc.partial,
                    }
                    infrastructure_failures.append(failure)
                    _write_json(
                        failure_dir / f"failure-{len(infrastructure_failures) - 1:03d}.json",
                        failure,
                    )
                    row.decision_record.setdefault("failures", []).append(failure)
                    if exc.recoverable and row.attempts <= max_retries:
                        retry_wall = (
                            float(exc.partial.get("regrade_wall_seconds", 0.0))
                            if exc.partial.get("rollout_complete")
                            else float(exc.partial.get("rollout_wall_seconds", 0.0))
                            + float(exc.partial.get("regrade_wall_seconds", 0.0))
                        )
                        projected_retry_wall = row.retry_wall_seconds + retry_wall
                        if exc.partial.get("rollout_complete"):
                            required_row_wall = (
                                float(exc.partial.get("rollout_wall_seconds", 0.0))
                                + projected_retry_wall
                                + post_rollout_wall_reserve
                            )
                        else:
                            required_row_wall = row.budget.wall_seconds + projected_retry_wall
                        projected_reservations = [
                            RemainingBudget(
                                model_calls=value.model_calls,
                                cost_usd=value.cost_usd,
                                wall_seconds=(
                                    required_row_wall
                                    if index == row.action_index
                                    else value.wall_seconds
                                ),
                                input_tokens=value.input_tokens,
                                output_tokens=value.output_tokens,
                                max_output_tokens_per_call=value.max_output_tokens_per_call,
                            )
                            for index, value in reservations.items()
                        ]
                        if _budget_fits(_budget_sum(projected_reservations), remaining):
                            row.retry_wall_seconds += retry_wall
                            row.decision_record["status"] = "pending"
                            row.decision_record["retry_reason"] = exc.stage
                            row.decision_record["retry_wall_seconds"] = row.retry_wall_seconds
                            row.decision_record["remaining_budget_after_retry"] = asdict(remaining)
                            _write_json(row.decision_path, row.decision_record)
                            submit(executor, row)
                            continue
                        failure["retry_blocked_reason"] = "remaining budget cannot fund retry reservation"
                        _write_json(
                            failure_dir
                            / f"failure-{len(infrastructure_failures) - 1:03d}.json",
                            failure,
                        )
                    reservations.pop(row.action_index, None)
                    partial = exc.partial
                    consumed_model_budget = bool(
                        partial.get("rollout_complete")
                        or partial.get("incremental_calls")
                        or partial.get("incremental_cost")
                    )
                    partial_tokens = {
                        "input_tokens": (
                            row.budget.input_tokens
                            if consumed_model_budget and row.budget.input_tokens is not None
                            else 0
                        ),
                        "output_tokens": (
                            row.budget.output_tokens
                            if consumed_model_budget and row.budget.output_tokens is not None
                            else 0
                        ),
                    }
                    partial_wall = float(partial.get("rollout_wall_seconds", 0.0)) + float(
                        partial.get("regrade_wall_seconds", 0.0)
                    )
                    remaining = _remaining_after(
                        remaining,
                        calls=int(partial.get("incremental_calls", 0)),
                        cost=float(partial.get("incremental_cost", 0.0)),
                        wall=partial_wall + row.retry_wall_seconds,
                        tokens=partial_tokens,
                    )
                    row.decision_record.update(
                        {
                            "status": "failed",
                            "completed_at": _now(),
                            "settled_usage": {
                                "model_calls": int(partial.get("incremental_calls", 0)),
                                "cost_usd": float(partial.get("incremental_cost", 0.0)),
                                "wall_seconds": partial_wall + row.retry_wall_seconds,
                                "input_tokens": partial_tokens["input_tokens"],
                                "output_tokens": partial_tokens["output_tokens"],
                                "token_accounting": (
                                    "conservative_reservation"
                                    if consumed_model_budget
                                    else "no_model_usage_observed"
                                ),
                            },
                            "remaining_budget_after": asdict(remaining),
                        }
                    )
                    _write_json(row.decision_path, row.decision_record)
                    continue
                reservations.pop(row.action_index, None)
                tokens = _suffix_tokens(
                    Path(summary["branch_record_path"]),
                    (
                        int(row.manifest["agent"]["api_calls"])
                        if row.manifest is not None
                        else 0
                    ),
                )
                action_wall = float(summary["timing"]["rollout_wall_seconds"]) + float(
                    summary["timing"]["regrade_wall_seconds"]
                )
                remaining = _remaining_after(
                    remaining,
                    calls=int(summary["incremental_calls"]),
                    cost=float(summary["incremental_cost"]),
                    wall=action_wall + row.retry_wall_seconds,
                    tokens=tokens,
                )
                candidate = candidates[row.candidate_id]
                reward = float(summary["regrade_reward"])
                candidate.rewards.append(reward)
                if row.action in {"branch", "root"}:
                    candidate.branch_count += 1
                else:
                    candidate.continuation_count += 1
                child_manifest = None
                if row.action != "root":
                    try:
                        candidate.latest_path = _find_checkpoint(
                            rollout_job, int(summary["final_api_calls"])
                        )
                        child_manifest, _ = load_checkpoint(candidate.latest_path)
                    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                        candidate.latest_path = None
                child_checkpoint_fingerprint = None
                if candidate.latest_path is not None and child_manifest is not None:
                    child_checkpoint_fingerprint = checkpoint_fingerprint(child_manifest)
                    child_node_id = _tree_node_id(
                        candidate.candidate_id, child_checkpoint_fingerprint
                    )
                else:
                    child_node_id = f"leaf-action-{row.action_index:03d}"
                candidate.latest_node_id = child_node_id
                tree_nodes[child_node_id] = {
                    "node_id": child_node_id,
                    "candidate_id": candidate.candidate_id,
                    "task_id": candidate.task_id,
                    "kind": (
                        "checkpoint"
                        if child_checkpoint_fingerprint is not None
                        else "terminal"
                    ),
                    "checkpoint_id": (
                        candidate.latest_path.name
                        if candidate.latest_path is not None
                        else None
                    ),
                    "checkpoint_fingerprint": child_checkpoint_fingerprint,
                    "checkpoint_path": (
                        str(candidate.latest_path)
                        if candidate.latest_path is not None
                        else None
                    ),
                    "parent_node_id": row.parent_node_id,
                    "created_by_decision_index": row.action_index,
                    "observed_endpoint_reward": (
                        reward if child_checkpoint_fingerprint is not None else None
                    ),
                    "terminal_reward": (
                        reward if child_checkpoint_fingerprint is None else None
                    ),
                    "factual_reward_provenance": "verified_endpoint_reward",
                }
                tree_edges.append(
                    {
                        "parent_node_id": row.parent_node_id,
                        "child_node_id": child_node_id,
                        "decision_index": row.action_index,
                        "action": row.action,
                        "reward": reward,
                        "contrast_group_id": row.contrast_group_id,
                    }
                )
                observation = {
                    "decision_index": row.action_index,
                    "candidate_id": candidate.candidate_id,
                    "task_id": candidate.task_id,
                    "action": row.action,
                    "origin": "root" if row.action == "root" else "checkpoint",
                    "checkpoint_path": (
                        str(row.checkpoint_path)
                        if row.checkpoint_path is not None
                        else None
                    ),
                    "checkpoint_fingerprint": (
                        row.fingerprint if row.action != "root" else None
                    ),
                    "origin_fingerprint": row.fingerprint,
                    "parent_node_id": row.parent_node_id,
                    "child_node_id": child_node_id,
                    "child_checkpoint_fingerprint": child_checkpoint_fingerprint,
                    "contrast_group_id": row.contrast_group_id,
                    "budget": asdict(row.budget),
                    "reservation_overrun": _budget_overrun(
                        row.budget,
                        calls=int(summary["incremental_calls"]),
                        cost=float(summary["incremental_cost"]),
                        wall=action_wall + row.retry_wall_seconds,
                        tokens=tokens,
                    ),
                    "reward": reward,
                    "incremental_calls": summary["incremental_calls"],
                    "incremental_tokens": tokens,
                    "incremental_cost_usd": summary["incremental_cost"],
                    "termination_reason": summary["termination_reason"],
                    "patch_sha256": summary["patch_sha256"],
                    "first_effective_modification": summary["first_effective_modification"],
                    "branch_record_path": summary["branch_record_path"],
                    "timing": summary["timing"],
                    "retry_wall_seconds": row.retry_wall_seconds,
                    "scheduled_at": row.decision_record["decided_at"],
                    "started_at": started_at,
                    "queue_seconds": max(
                        0.0,
                        (
                            datetime.fromisoformat(started_at)
                            - datetime.fromisoformat(
                                row.decision_record["attempt_submitted_at"]
                            )
                        ).total_seconds(),
                    ),
                    "completed_at": completed_at,
                    "rollout_job": str(rollout_job),
                    "regrade_job": str(regrade_job),
                    "next_checkpoint_path": (
                        str(candidate.latest_path) if candidate.latest_path is not None else None
                    ),
                    "remaining_budget_after": asdict(remaining),
                }
                observations.append(observation)
                if estimator is not None and row.action != "root":
                    estimator.observe(
                        BudgetQuery(
                            task_id=candidate.task_id,
                            checkpoint_fingerprint=row.fingerprint,
                            model=model,
                            sampling_config=sampling,
                            budget=row.budget,
                        ),
                        reward=reward,
                        incremental_calls=int(summary["incremental_calls"]),
                        incremental_cost_usd=float(observation["incremental_cost_usd"]),
                        observation_id=row.experiment_identity,
                    )
                row.decision_record.update(
                    {"status": "completed", "completed_at": completed_at, "observation": observation}
                )
                _write_json(row.decision_path, row.decision_record)

    cleaned_sandboxes = cleanup() if cleanup_registered else 0
    if cleanup_registered:
        atexit.unregister(cleanup)
    result = {
        "schema_version": CONTROLLER_RUN_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "experiment_seed": config.get("experiment_seed"),
        "replicate": config.get("replicate"),
        "suite_unit_id": config.get("suite_unit_id"),
        "unit_spec_sha256": config.get("unit_spec_sha256"),
        "suite_sha256": config.get("suite_sha256"),
        "strategy": strategy_name,
        "model": model,
        "sampling_config": sampling,
        "estimator": estimator.to_dict() if estimator is not None else None,
        "initial_total_budget": asdict(total_budget),
        "remaining_budget": asdict(remaining),
        "reserved_budget": asdict(_budget_sum(list(reservations.values()))),
        "max_concurrent_rollouts": max_concurrent,
        "max_action_retries": max_retries,
        "cleanup": {
            "run_scoped_metadata": provider == "alibaba-e2b",
            "residual_sandboxes_terminated": cleaned_sandboxes,
        },
        "budget_reservation_policy": {
            "calls_cost_wall": "full action budget reserved before launch",
            "post_rollout_wall_reserve_seconds": post_rollout_wall_reserve,
            "agent_wall_limit_seconds": (
                action_budget.wall_seconds - post_rollout_wall_reserve
            ),
            "tokens": (
                "reserved when action_budget specifies token limits; otherwise measured "
                "and settled at completion with in-flight overshoot risk"
            ),
            "api_cost_risk": "provider request limits are soft and may overshoot by one request",
        },
        "shared_prefix_cost_usd": shared_prefix_cost,
        "shared_prefix_accounting": shared_prefix_accounting,
        "shared_prefix_usage": prefix_usage,
        "incremental_model_cost_usd": sum(
            float(row["incremental_cost_usd"]) for row in observations
        )
        + sum(
            float((row.get("settled_usage") or {}).get("cost_usd", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "budget_matched_model_cost_usd": shared_prefix_cost
        + sum(float(row["incremental_cost_usd"]) for row in observations)
        + sum(
            float((row.get("settled_usage") or {}).get("cost_usd", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "observations": observations,
        "decisions": decisions,
        "trajectory_tree": {
            "nodes": sorted(tree_nodes.values(), key=lambda row: row["node_id"]),
            "edges": sorted(tree_edges, key=lambda row: row["decision_index"]),
        },
        "infrastructure_failures": infrastructure_failures,
        "failed_attempt_wall_seconds": sum(
            float(row["partial"].get("regrade_wall_seconds", 0.0))
            + (
                0.0
                if row["partial"].get("rollout_complete")
                else float(row["partial"].get("rollout_wall_seconds", 0.0))
            )
            for row in infrastructure_failures
        ),
        "completed_actions": len(observations),
        "failed_actions": sum(row.get("status") == "failed" for row in decisions),
        "run_started_at": run_started_at,
        "run_completed_at": _now(),
        "wall_clock_seconds": time.monotonic() - run_started,
        "controller_decision_seconds": controller_decision_seconds,
        "cumulative_action_wall_seconds": sum(
            float(row["timing"]["rollout_wall_seconds"])
            + float(row["timing"]["regrade_wall_seconds"])
            + float(row.get("retry_wall_seconds", 0.0))
            for row in observations
        )
        + sum(
            float((row.get("settled_usage") or {}).get("wall_seconds", 0.0))
            for row in decisions
            if row.get("status") == "failed"
        ),
        "created_at": _now(),
    }
    sandbox_seconds = float(result["cumulative_action_wall_seconds"]) + float(
        prefix_usage["wall_seconds"]
    )
    sandbox_rate = float(config.get("sandbox_price_cny_per_hour", 0.234))
    result["cost_accounting"] = {
        "model_api_actual_usd": result["budget_matched_model_cost_usd"],
        "sandbox_estimate": {
            "currency": "CNY",
            "rate_per_hour": sandbox_rate,
            "metered_seconds_proxy": sandbox_seconds,
            "estimated_cost": sandbox_seconds * sandbox_rate / 3600.0,
            "status": "reference_rate_estimate_not_provider_invoice",
            "scope": "deduplicated_checkpoint_prefixes_and_controller_actions",
        },
        "image_build_cost": {"value": None, "status": "unavailable"},
        "template_build_cost": {"value": None, "status": "unavailable"},
        "other_cloud_cost": {"value": None, "status": "unavailable"},
    }
    initial_group_rewards = {
        node_id: [float(node["observed_endpoint_reward"])]
        for node_id, node in tree_nodes.items()
        if node.get("observed_endpoint_reward") is not None
    }
    initial_group_tasks = {
        node_id: str(node["task_id"])
        for node_id, node in tree_nodes.items()
        if node.get("kind") in {"root", "checkpoint"}
    }
    declared_group_stages = {
        node_id: ("root" if node.get("kind") == "root" else "prefix")
        for node_id, node in tree_nodes.items()
        if node.get("kind") in {"root", "checkpoint"}
    }
    result["rl_oriented_metrics"] = compute_rl_oriented_metrics(
        observations,
        task_ids={candidate.task_id for candidate in candidates.values()},
        initial_group_rewards=initial_group_rewards,
        initial_group_tasks=initial_group_tasks,
        declared_group_stages=declared_group_stages,
        incremental_model_cost_usd=float(result["incremental_model_cost_usd"]),
        total_model_cost_usd=float(result["budget_matched_model_cost_usd"]),
        rollout_wall_clock_seconds=float(result["wall_clock_seconds"]),
        sandbox_estimated_cost_cny=float(
            result["cost_accounting"]["sandbox_estimate"]["estimated_cost"]
        ),
    )
    _write_json(final_path, result)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = run_controller(config, config_base=config_path.parent)
    print(f"Controller run completed: {output}")


if __name__ == "__main__":
    main()
