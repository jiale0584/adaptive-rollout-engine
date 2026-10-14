from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from adaptive_rollout.budget_estimator import EvidenceSource, SmoothedEmpiricalBudgetEstimator
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.estimator import LogisticPredictor


SUITE_SCHEMA_VERSION = "are-comparison-suite-materialization-v0.1"
REVISED_SUITE_SCHEMA_VERSION = "are-comparison-suite-materialization-v0.2"
LEDGER_SCHEMA_VERSION = "are-comparison-suite-ledger-v0.1"
REVISED_LEDGER_SCHEMA_VERSION = "are-comparison-suite-ledger-v0.2"
SUMMARY_SCHEMA_VERSION = "are-comparison-suite-summary-v0.1"
REVISED_SUMMARY_SCHEMA_VERSION = "are-comparison-suite-summary-v0.2"
STRATEGIES = (
    "root_uniform",
    "fixed_branching",
    "success_oriented_adaptive",
    "trace_contrastive",
    "cost_aware_contrastive",
)
THREE_STRATEGY_SUBSET = STRATEGIES[:3]
SUBSET_PROTOCOL_SCHEMA_VERSION = "are-algorithm-comparison-suite-v0.8"
GLOBAL_BUDGET = {"model_calls": 3240, "cost_usd": 8.10, "wall_seconds": 486000.0}
HARD_BUDGET_KEYS = (
    "model_calls",
    "cost_usd",
    "wall_seconds",
    "input_tokens",
    "output_tokens",
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _newline_hash(values: list[str]) -> str:
    contents = "".join(f"{value}\n" for value in sorted(values))
    return hashlib.sha256(contents.encode()).hexdigest()


def _active_strategies(protocol: dict[str, Any]) -> tuple[str, ...]:
    if protocol.get("schema_version") != SUBSET_PROTOCOL_SCHEMA_VERSION:
        return STRATEGIES
    active = tuple(protocol.get("active_strategies") or ())
    _require(
        active == THREE_STRATEGY_SUBSET,
        "v0.8 active_strategies must be Root, Fixed, and Adaptive in frozen order",
    )
    return active


def _validate_protocol(protocol_path: Path) -> tuple[dict[str, Any], Path, tuple[str, ...]]:
    protocol_path = protocol_path.expanduser().resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _require(
        protocol.get("schema_version")
        in {
            "are-algorithm-comparison-suite-v0.5",
            "are-algorithm-comparison-suite-v0.6",
            "are-algorithm-comparison-suite-v0.7",
            "are-algorithm-comparison-suite-v0.7.1",
            SUBSET_PROTOCOL_SCHEMA_VERSION,
        },
        "Unsupported comparison protocol schema",
    )
    seeds = protocol.get("replicate_seeds") or []
    tasks = protocol.get("evaluation_task_ids") or []
    steps = (protocol.get("shared") or {}).get("checkpoint_steps")
    active = _active_strategies(protocol)
    subset = protocol.get("schema_version") == SUBSET_PROTOCOL_SCHEMA_VERSION
    role = protocol.get("protocol_role", "formal")
    if subset:
        _require(role in {"formal", "canary"}, "v0.8 protocol_role must be formal or canary")
        expected_seed_count = 3 if role == "formal" else 1
        expected_task_count = 3 if role == "formal" else 1
        _require(
            len(seeds) == expected_seed_count and len(set(seeds)) == len(seeds),
            f"v0.8 {role} protocol has an invalid seed count",
        )
        _require(
            len(tasks) == expected_task_count and len(set(tasks)) == len(tasks),
            f"v0.8 {role} protocol has an invalid evaluation task count",
        )
        _require(
            tuple(protocol.get("strategies") or {}) == active,
            "v0.8 strategy definitions must exactly match active_strategies",
        )
        _require(
            protocol.get("formal_unit_count") == len(active) * len(seeds),
            "v0.8 formal_unit_count does not match strategies times seeds",
        )
        selection = protocol.get("task_selection") or {}
        _require(selection.get("task_ids") == tasks, "v0.8 task selection does not match evaluation tasks")
        _require(
            selection.get("task_ids_sha256") == _newline_hash(tasks),
            "v0.8 task selection hash mismatch",
        )
        estimator = protocol.get("adaptive_estimator") or {}
        training = estimator.get("training_data") or {}
        training_ids = list(training.get("task_ids") or [])
        _require(bool(training_ids), "v0.8 requires explicit estimator training task IDs")
        _require(
            training.get("task_ids_sha256") == _newline_hash(training_ids),
            "Estimator training task ID hash mismatch",
        )
        _require(
            not set(tasks).intersection(training_ids),
            "Evaluation tasks overlap Logistic training tasks",
        )
        training_path = (protocol_path.parent / training["path"]).resolve()
        _require(_file_hash(training_path) == training["sha256"], "Estimator training data hash mismatch")
        with training_path.open(encoding="utf-8", newline="") as stream:
            observed_training_ids = sorted({row["task_id"] for row in csv.DictReader(stream)})
        _require(observed_training_ids == sorted(training_ids), "Estimator training task inventory mismatch")
        model = estimator.get("logistic_model") or {}
        model_path = (protocol_path.parent / model["path"]).resolve()
        _require(_file_hash(model_path) == model["sha256"], "Logistic model hash mismatch")
        model_payload = json.loads(model_path.read_text(encoding="utf-8"))
        _require(model_payload.get("model_version") == model["model_version"], "Logistic model version mismatch")
        LogisticPredictor.from_dict(model_payload.get("logistic", model_payload))
        if role == "canary":
            parent = protocol.get("parent_protocol") or {}
            parent_path = (protocol_path.parent / parent["path"]).resolve()
            _require(_file_hash(parent_path) == parent["sha256"], "Canary parent protocol hash mismatch")
            parent_payload = json.loads(parent_path.read_text(encoding="utf-8"))
            _require(parent_payload.get("protocol_role") == "formal", "Canary parent is not formal")
            _require(tasks == parent_payload["evaluation_task_ids"][:1], "Canary must use the first parent task")
            _require(seeds == parent_payload["replicate_seeds"][:1], "Canary must use the first parent seed")
            _require(tuple(parent_payload["active_strategies"]) == active, "Canary strategies differ from parent")
            _require(protocol["strategies"] == parent_payload["strategies"], "Canary strategy parameters differ from parent")
            _require(
                protocol["adaptive_estimator"] == parent_payload["adaptive_estimator"],
                "Canary estimator differs from parent",
            )
            canary_shared = protocol["shared"]
            parent_shared = parent_payload["shared"]
            for key in (
                "model",
                "sampling",
                "sandbox_provider",
                "verifier",
                "checkpoint_steps",
                "max_concurrent_rollouts",
                "max_action_retries",
                "checkpoint_action_budget",
                "root_action_budget",
            ):
                _require(canary_shared[key] == parent_shared[key], f"Canary shared {key} differs from parent")
            scale = len(parent_payload["evaluation_task_ids"])
            for budget_name in ("total_budget", "prefix_budget"):
                for key in HARD_BUDGET_KEYS:
                    _require(
                        float(canary_shared[budget_name][key]) * scale
                        == float(parent_shared[budget_name][key]),
                        f"Canary {budget_name}.{key} does not scale from parent",
                    )
    else:
        _require(len(seeds) == 3 and len(set(seeds)) == 3, "Protocol must define exactly three unique seeds")
        expected_task_counts = {2, 3} if protocol.get("schema_version") == "are-algorithm-comparison-suite-v0.7.1" else {3}
        _require(len(tasks) in expected_task_counts and len(set(tasks)) == len(tasks), "Protocol has an invalid evaluation task count")
        _require(set(protocol.get("strategies") or {}) == set(STRATEGIES), "Protocol must define exactly the five frozen strategies")
        _require(protocol.get("formal_unit_count") == 15, "Protocol formal_unit_count must be 15")
    _require(steps == [3, 7, 12], "Protocol checkpoint_steps must be [3, 7, 12]")
    shared = protocol["shared"]
    _require(shared.get("max_actions") == 6 * len(tasks), "Protocol max_actions must be six per task")
    if subset:
        expected_global = {
            key: float(shared["total_budget"][key]) * protocol["formal_unit_count"]
            for key in HARD_BUDGET_KEYS
        }
        _require(protocol.get("global_budget") == expected_global, "v0.8 global budget mismatch")
        projection = protocol.get("budget_projection") or {}
        task_seeds = len(tasks) * len(seeds)
        endpoint_actions = task_seeds * len(active) * 6
        endpoint_calls = task_seeds * 6 * (
            int(shared["root_action_budget"]["model_calls"])
            + 2 * int(shared["checkpoint_action_budget"]["model_calls"])
        )
        preparation_calls = task_seeds * int(shared["root_action_budget"]["model_calls"])
        preparation_attempts = int(projection.get("preparation_max_attempts", 0))
        _require(preparation_attempts >= 1, "v0.8 preparation_max_attempts must be positive")
        expected_projection = {
            "endpoint_actions": endpoint_actions,
            "physical_calls_clean": endpoint_calls + preparation_calls,
            "physical_calls_hard_limit": endpoint_calls
            + preparation_attempts * preparation_calls,
            "protocol_accounted_calls": endpoint_calls + 2 * preparation_calls,
        }
        for key, expected in expected_projection.items():
            _require(projection.get(key) == expected, f"v0.8 {key} projection mismatch")
        _require(
            projection["protocol_accounted_calls"] == protocol["global_budget"]["model_calls"],
            "v0.8 protocol call projection does not equal global hard budget",
        )
    else:
        for key, cap in GLOBAL_BUDGET.items():
            expected = float(shared["total_budget"][key]) * protocol["formal_unit_count"]
            scaled_cap = float(cap) * len(tasks) / 3
            _require(abs(expected - scaled_cap) <= 1e-12, f"Protocol-derived global {key} cap mismatch")
    return protocol, protocol_path, active


def plan_protocol(protocol_path: Path) -> dict[str, Any]:
    """Return the frozen no-execution plan for a protocol."""
    protocol, resolved, active = _validate_protocol(protocol_path)
    return {
        "protocol_path": str(resolved),
        "protocol_sha256": _file_hash(resolved),
        "protocol_role": protocol.get("protocol_role", "legacy_formal"),
        "strategies": list(active),
        "tasks": list(protocol["evaluation_task_ids"]),
        "seeds": list(protocol["replicate_seeds"]),
        "unit_count": protocol["formal_unit_count"],
        "endpoint_actions": 6
        * len(protocol["evaluation_task_ids"])
        * len(protocol["replicate_seeds"])
        * len(active),
        "global_budget": protocol.get("global_budget"),
        "budget_projection": protocol.get("budget_projection"),
        "paid_execution_started": False,
    }


def validate_inputs(protocol_path: Path, checkpoint_root: Path) -> dict[str, Any]:
    """Validate the frozen protocol and every prepared formal checkpoint."""
    checkpoint_root = checkpoint_root.expanduser().resolve()
    protocol, protocol_path, _ = _validate_protocol(protocol_path)
    seeds = protocol.get("replicate_seeds")
    tasks = protocol.get("evaluation_task_ids")
    steps = (protocol.get("shared") or {}).get("checkpoint_steps")
    shared = protocol["shared"]
    inventory: list[dict[str, Any]] = []
    preparations: list[dict[str, Any]] = []
    expected_preparations = {
        checkpoint_root / f"seed-{seed}" / "checkpoints" / task / "preparation.json"
        for seed in seeds
        for task in tasks
    }
    actual_preparations = set(checkpoint_root.glob("seed-*/checkpoints/*/preparation.json"))
    _require(actual_preparations == expected_preparations, "Checkpoint tree must contain exactly the expected preparation records")

    for seed in seeds:
        for task in tasks:
            preparation_path = checkpoint_root / f"seed-{seed}" / "checkpoints" / task / "preparation.json"
            preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
            _require(preparation.get("status") == "completed", f"Preparation is not completed: {preparation_path}")
            _require(preparation.get("task_id") == task, f"Preparation task mismatch: {preparation_path}")
            _require(preparation.get("model") == shared["model"], f"Preparation model mismatch: {preparation_path}")
            _require(preparation.get("sampling_config") == shared["sampling"], f"Preparation sampling mismatch: {preparation_path}")
            _require(preparation.get("checkpoint_steps") == steps, f"Preparation steps mismatch: {preparation_path}")
            _require(preparation.get("sandbox_provider") == shared["sandbox_provider"], f"Preparation provider mismatch: {preparation_path}")
            root_budget = shared["root_action_budget"]
            _require(preparation.get("maximum_prefix_api_calls") == root_budget["model_calls"], f"Preparation call budget mismatch: {preparation_path}")
            _require(preparation.get("maximum_prefix_cost_usd") == root_budget["cost_usd"], f"Preparation cost budget mismatch: {preparation_path}")
            _require(float(preparation.get("maximum_prefix_wall_seconds", -1)) == float(root_budget["wall_seconds"]), f"Preparation wall budget mismatch: {preparation_path}")
            _require(float(preparation.get("observed_model_cost_usd", -1)) <= root_budget["cost_usd"], f"Preparation exceeded cost budget: {preparation_path}")
            _require(float(preparation.get("end_to_end_wall_seconds", -1)) <= root_budget["wall_seconds"], f"Preparation exceeded wall budget: {preparation_path}")
            rows = preparation.get("checkpoints") or []
            _require([row.get("step") for row in rows] == steps, f"Preparation checkpoint list mismatch: {preparation_path}")
            run_ids: set[str] = set()
            for row, step in zip(rows, steps):
                expected_path = preparation_path.parent / f"step-{step:04d}"
                path = Path(str(row.get("path"))).expanduser().resolve()
                _require(path == expected_path.resolve(), f"Checkpoint path is outside its expected trajectory: {path}")
                manifest, state = load_checkpoint(path)
                _require(manifest.get("task_id") == task, f"Checkpoint task mismatch: {path}")
                _require(manifest.get("step") == step, f"Checkpoint step mismatch: {path}")
                run_ids.add(str(manifest.get("run_id")))
                config = (state.get("info") or {}).get("config") or {}
                model_config = config.get("model") or {}
                agent_config = config.get("agent") or {}
                model_kwargs = model_config.get("model_kwargs") or {}
                _require(model_config.get("model_name") == shared["model"], f"Checkpoint model mismatch: {path}")
                for key, value in shared["sampling"].items():
                    _require(model_kwargs.get(key) == value, f"Checkpoint sampling mismatch for {key}: {path}")
                _require(agent_config.get("step_limit") == root_budget["model_calls"], f"Checkpoint call budget mismatch: {path}")
                _require(agent_config.get("cost_limit") == root_budget["cost_usd"], f"Checkpoint cost budget mismatch: {path}")
                _require(float(agent_config.get("wall_time_limit_seconds", -1)) == float(root_budget["wall_seconds"]), f"Checkpoint wall budget mismatch: {path}")
                inventory.append(
                    {
                        "seed": seed,
                        "task_id": task,
                        "step": step,
                        "run_id": manifest["run_id"],
                        "path": str(path),
                        "manifest_sha256": _file_hash(path / "manifest.json"),
                        "files": manifest["files"],
                    }
                )
            _require(len(run_ids) == 1 and "None" not in run_ids, f"Checkpoints do not share one run_id: {preparation_path}")
            preparations.append(
                {
                    "seed": seed,
                    "task_id": task,
                    "path": str(preparation_path),
                    "sha256": _file_hash(preparation_path),
                    "run_id": next(iter(run_ids)),
                    "end_to_end_wall_seconds": float(preparation["end_to_end_wall_seconds"]),
                }
            )

    inventory_value = {
        "schema_version": "are-formal-checkpoint-inventory-v0.1",
        "protocol_sha256": _file_hash(protocol_path),
        "checkpoint_root": str(checkpoint_root),
        "preparations": preparations,
        "checkpoints": inventory,
    }
    inventory_value["checkpoint_inventory_sha256"] = _hash(inventory_value)
    return {"protocol": protocol, "protocol_path": protocol_path, "inventory": inventory_value}


def _estimator(protocol: dict[str, Any], protocol_path: Path) -> SmoothedEmpiricalBudgetEstimator:
    raw = protocol["adaptive_estimator"]
    sources = [
        EvidenceSource(
            (protocol_path.parent / source["path"]).resolve(),
            str(source["role"]),
            str(source["continuations_sha256"]),
        )
        for source in raw["evidence_sources"]
    ]
    return SmoothedEmpiricalBudgetEstimator.from_sources(
        sources,
        prior_strength=float(raw["prior_strength"]),
        allowed_task_ids=set(protocol["development_task_ids"]),
    )


def _unit_config(
    *,
    strategy_name: str,
    seed: int,
    protocol: dict[str, Any],
    protocol_path: Path,
    inventory: dict[str, Any],
    suite_dir: Path,
    swebench_root: Path,
    probability: float,
) -> dict[str, Any]:
    shared = protocol["shared"]
    tasks = list(protocol["evaluation_task_ids"])
    strategy = protocol["strategies"][strategy_name]
    unit_id = f"{strategy_name}-seed-{seed}"
    experiment_id = (
        f"{protocol.get('experiment_id_prefix', protocol['suite_id'])}-{unit_id}"
        if protocol["schema_version"]
        in {
            "are-algorithm-comparison-suite-v0.7",
            "are-algorithm-comparison-suite-v0.7.1",
        }
        else unit_id
    )
    common: dict[str, Any] = {
        "experiment_id": experiment_id,
        "experiment_seed": seed,
        "replicate": seed,
        "output_dir": str(suite_dir / "results" / unit_id),
        "swebench_root": str(swebench_root),
        "model": shared["model"],
        "sampling": shared["sampling"],
        "sandbox_provider": shared["sandbox_provider"],
        "strategy": strategy["runtime_strategy"],
        "candidate_origin": strategy["candidate_origin"],
        "total_budget": shared["total_budget"],
        "max_actions": shared["max_actions"],
        "max_concurrent_rollouts": shared["max_concurrent_rollouts"],
        "max_action_retries": shared["max_action_retries"],
        "post_rollout_wall_reserve_seconds": 300,
        "max_action_cost_usd": 0.04,
        "formal_protocol": True,
        "checkpoint_inventory_sha256": inventory["checkpoint_inventory_sha256"],
        "checkpoint_inventory_provenance": {
            "schema_version": inventory["schema_version"],
            "protocol": str(protocol_path),
            "protocol_sha256": inventory["protocol_sha256"],
            "checkpoint_root": inventory["checkpoint_root"],
            "preparation_sha256": [
                row["sha256"]
                for row in inventory["preparations"]
                if row["seed"] == seed
            ],
        },
    }
    if protocol["schema_version"] == "are-algorithm-comparison-suite-v0.6":
        common["formal_protocol_revision"] = "TRACE-v0.6-post-hoc-budget-clarification"
    elif protocol["schema_version"] == "are-algorithm-comparison-suite-v0.7":
        common["formal_protocol_revision"] = "TRACE-v0.7-frozen-expanded-comparison"
    elif protocol["schema_version"] == "are-algorithm-comparison-suite-v0.7.1":
        common["formal_protocol_revision"] = "TRACE-v0.7.1-infrastructure-exclusion"
    elif protocol["schema_version"] == SUBSET_PROTOCOL_SCHEMA_VERSION:
        common["formal_protocol_revision"] = "Agentic-RL-three-strategy-v1"
        common["protocol_role"] = protocol["protocol_role"]
    root_tasks = [
        {"candidate_id": f"task-{index:02d}", "task_id": task}
        for index, task in enumerate(tasks, 1)
    ]
    if strategy_name == "root_uniform":
        common.update(
            {
                "action_budget": shared["root_action_budget"],
                "root_tasks": root_tasks,
                "root_plan": [
                    {"candidate_id": row["candidate_id"], "action": "root"}
                    for _ in range(6)
                    for row in root_tasks
                ],
                "max_root_rollouts_per_task": 6,
            }
        )
        return common

    preparation_by_task = {
        row["task_id"]: row
        for row in inventory["preparations"]
        if row["seed"] == seed
    }
    candidates = []
    for task_index, task in enumerate(tasks, 1):
        prep = preparation_by_task[task]
        for step in shared["checkpoint_steps"]:
            candidates.append(
                {
                    "candidate_id": f"task-{task_index:02d}-step-{step:02d}",
                    "task_id": task,
                    "checkpoint_id": f"step-{step:04d}",
                    "checkpoint_path": str(Path(prep["path"]).parent / f"step-{step:04d}"),
                    "expected_step": step,
                    "prefix_wall_seconds": prep["end_to_end_wall_seconds"],
                }
            )
    evidence = [
        {
            **source,
            "path": str((protocol_path.parent / source["path"]).resolve()),
        }
        for source in protocol["adaptive_estimator"]["evidence_sources"]
    ]
    estimator_fields = {
        "evidence_sources": evidence,
        "estimator_task_allowlist": protocol["development_task_ids"],
        "prior_strength": protocol["adaptive_estimator"]["prior_strength"],
    }
    if protocol["schema_version"] == SUBSET_PROTOCOL_SCHEMA_VERSION:
        model = protocol["adaptive_estimator"]["logistic_model"]
        estimator_fields["logistic_model"] = {
            "path": str((protocol_path.parent / model["path"]).resolve()),
            "sha256": model["sha256"],
            "version": model["model_version"],
        }
    if strategy_name == "fixed_branching":
        common.update(
            {
                "action_budget": shared["checkpoint_action_budget"],
                "prefix_budget": shared["prefix_budget"],
                "candidates": candidates,
                "fixed_plan": [
                    {"candidate_id": candidate["candidate_id"], "action": "branch"}
                    for _ in range(2)
                    for candidate in candidates
                ],
                "max_branches_per_candidate": 2,
            }
        )
    elif strategy_name == "success_oriented_adaptive":
        common.update(
            {
                **estimator_fields,
                "action_budget": shared["checkpoint_action_budget"],
                "prefix_budget": shared["prefix_budget"],
                "candidates": candidates,
                "strategy_config": {"stop_on_success": False},
                "max_branches_per_candidate": 2,
                "max_continuations_per_candidate": 2,
            }
        )
    else:
        trace_roots = [
            {
                **row,
                "success_probability": probability,
                "success_probability_provenance": {
                    "source": "hash_pinned_development_evidence_global_constant",
                    "evidence_sha256": [
                        source["continuations_sha256"]
                        for source in protocol["adaptive_estimator"]["evidence_sources"]
                    ],
                },
                "max_root_rollouts": 2,
            }
            for row in root_tasks
        ]
        common.update(
            {
                **estimator_fields,
                "action_budget": shared["checkpoint_action_budget"],
                "root_action_budget": shared["root_action_budget"],
                "prefix_action_budget": shared["checkpoint_action_budget"],
                "root_tasks": trace_roots,
                "trace_two_stage": {
                    "root_budget": protocol["two_stage"]["root_budget"],
                    "expansion_factor": protocol["two_stage"]["expansion_factor"],
                    "checkpoint_every": protocol["two_stage"]["checkpoint_every"],
                    "root_barrier": True,
                    "prefix_success_probability": probability,
                },
            }
        )
        if strategy_name == "cost_aware_contrastive":
            common["contrastive_cost_model"] = strategy["contrastive_cost_model"]
    return common


def materialize_suite(
    protocol_path: Path,
    checkpoint_root: Path,
    output_dir: Path,
    swebench_root: Path,
) -> Path:
    validated = validate_inputs(protocol_path, checkpoint_root)
    protocol = validated["protocol"]
    protocol_path = validated["protocol_path"]
    inventory = validated["inventory"]
    output_dir = output_dir.expanduser().resolve()
    swebench_root = swebench_root.expanduser().resolve()
    for task_id in protocol["evaluation_task_ids"]:
        _require(
            (swebench_root / "v2" / "tasks" / task_id).is_dir(),
            f"SWE-bench evaluation task is missing: {task_id}",
        )
        if protocol["schema_version"] == SUBSET_PROTOCOL_SCHEMA_VERSION:
            expected_hash = protocol["task_selection"]["task_file_sha256"][task_id]
            _require(
                _file_hash(swebench_root / "v2" / "tasks" / task_id / "task.toml")
                == expected_hash,
                f"SWE-bench evaluation task hash mismatch: {task_id}",
            )
    estimator = _estimator(protocol, protocol_path)
    revised = protocol["schema_version"] in {
        "are-algorithm-comparison-suite-v0.6",
        "are-algorithm-comparison-suite-v0.7",
        "are-algorithm-comparison-suite-v0.7.1",
        SUBSET_PROTOCOL_SCHEMA_VERSION,
    }
    units: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    for strategy in _active_strategies(protocol):
        for seed in protocol["replicate_seeds"]:
            config = _unit_config(
                strategy_name=strategy,
                seed=seed,
                protocol=protocol,
                protocol_path=protocol_path,
                inventory=inventory,
                suite_dir=output_dir,
                swebench_root=swebench_root,
                probability=float(estimator.constant.probability),
            )
            unit_spec_sha256 = _hash(config)
            config["suite_unit_id"] = config["experiment_id"]
            config["unit_spec_sha256"] = unit_spec_sha256
            configs.append(config)
    suite_sha256 = _hash(
        {
            "protocol_sha256": inventory["protocol_sha256"],
            "checkpoint_inventory_sha256": inventory["checkpoint_inventory_sha256"],
            "unit_spec_sha256": [config["unit_spec_sha256"] for config in configs],
        }
    )
    config_dir = output_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    expected_paths = set()
    for config in configs:
        config["suite_sha256"] = suite_sha256
        path = config_dir / f"{config['suite_unit_id']}.json"
        expected_paths.add(path)
        _write_json(path, config)
        units.append(
            {
                "suite_unit_id": config["suite_unit_id"],
                "strategy_name": config["suite_unit_id"].rsplit("-seed-", 1)[0],
                "runtime_strategy": config["strategy"],
                "seed": config["experiment_seed"],
                "config_path": str(path),
                "config_sha256": _hash(config),
                "unit_spec_sha256": config["unit_spec_sha256"],
                "output_dir": config["output_dir"],
                "unit_budget": {
                    key: config["total_budget"][key]
                    for key in (HARD_BUDGET_KEYS if revised else GLOBAL_BUDGET)
                },
            }
        )
    extras = set(config_dir.glob("*.json")) - expected_paths
    _require(not extras, f"Suite config directory contains unexpected configs: {sorted(str(path) for path in extras)}")
    global_budget = dict(GLOBAL_BUDGET)
    if revised:
        global_budget = {
            key: float(protocol["shared"]["total_budget"][key]) * len(configs)
            for key in HARD_BUDGET_KEYS
        }
    manifest = {
        "schema_version": REVISED_SUITE_SCHEMA_VERSION if revised else SUITE_SCHEMA_VERSION,
        "suite_sha256": suite_sha256,
        "protocol_path": str(protocol_path),
        "protocol_sha256": inventory["protocol_sha256"],
        "checkpoint_inventory_sha256": inventory["checkpoint_inventory_sha256"],
        "checkpoint_inventory": inventory,
        "estimator": estimator.to_dict(),
        "global_budget": global_budget,
        "unit_count": len(units),
        "units": units,
    }
    if protocol["schema_version"] == SUBSET_PROTOCOL_SCHEMA_VERSION:
        manifest["active_strategies"] = list(_active_strategies(protocol))
        manifest["protocol_role"] = protocol["protocol_role"]
        manifest["logistic_model"] = protocol["adaptive_estimator"]["logistic_model"]
    if protocol["schema_version"] == "are-algorithm-comparison-suite-v0.6":
        carry = protocol.get("carry_over") or {}
        source_manifest = (protocol_path.parent / carry["source_manifest"]).resolve()
        manifest["protocol_revision"] = protocol["protocol_revision"]
        manifest["carry_over"] = {
            **carry,
            "source_manifest": str(source_manifest),
        }
    manifest_path = output_dir / "materialization_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path


def _load_config(unit: dict[str, Any], suite_sha256: str) -> dict[str, Any]:
    path = Path(unit["config_path"])
    config = json.loads(path.read_text(encoding="utf-8"))
    _require(_hash(config) == unit["config_sha256"], f"Config hash mismatch: {path}")
    _require(config.get("suite_sha256") == suite_sha256, f"Config suite identity mismatch: {path}")
    _require(config.get("suite_unit_id") == unit["suite_unit_id"], f"Config unit identity mismatch: {path}")
    _require(config.get("unit_spec_sha256") == unit["unit_spec_sha256"], f"Config unit spec mismatch: {path}")
    return config


def audit_usage(result: dict[str, Any]) -> dict[str, float]:
    """Reconstruct charged usage without trusting clamped remaining-budget fields."""
    usage = {key: 0.0 for key in HARD_BUDGET_KEYS}
    if result.get("shared_prefix_accounting") == "charged_here":
        prefix = result.get("shared_prefix_usage") or {}
        for key in HARD_BUDGET_KEYS:
            usage[key] += float(prefix.get(key) or 0.0)
    for observation in result.get("observations") or []:
        tokens = observation.get("incremental_tokens") or {}
        timing = observation.get("timing") or {}
        usage["model_calls"] += float(observation.get("incremental_calls") or 0.0)
        usage["cost_usd"] += float(observation.get("incremental_cost_usd") or 0.0)
        usage["input_tokens"] += float(tokens.get("input_tokens") or 0.0)
        usage["output_tokens"] += float(tokens.get("output_tokens") or 0.0)
        usage["wall_seconds"] += (
            float(timing.get("rollout_wall_seconds") or 0.0)
            + float(timing.get("regrade_wall_seconds") or 0.0)
            + float(observation.get("retry_wall_seconds") or 0.0)
        )
    for decision in result.get("decisions") or []:
        if decision.get("status") != "failed":
            continue
        settled = decision.get("settled_usage") or {}
        for key in HARD_BUDGET_KEYS:
            usage[key] += float(settled.get(key) or 0.0)
    return usage


def _soft_cost_overruns(result: dict[str, Any]) -> list[dict[str, Any]]:
    overruns = []
    for observation in result.get("observations") or []:
        overrun = observation.get("reservation_overrun") or {}
        _require(
            set(overrun) <= {"cost_usd"},
            "Controller result contains a non-cost action reservation overrun",
        )
        if overrun:
            overruns.append(
                {
                    "decision_index": observation.get("decision_index"),
                    "cost_usd": float(overrun["cost_usd"]),
                }
            )
    return overruns


def _unresolved_infrastructure_failures(result: dict[str, Any]) -> list[dict[str, Any]]:
    completed_retries = {
        int(decision["decision_index"]): decision
        for decision in result.get("decisions") or []
        if decision.get("status") == "completed"
        and isinstance(decision.get("decision_index"), int)
    }
    unresolved = []
    for failure in result.get("infrastructure_failures") or []:
        decision_index = failure.get("decision_index")
        decision = completed_retries.get(decision_index)
        if not (
            failure.get("recoverable") is True
            and decision is not None
            and int(decision.get("attempt", 0)) > int(failure.get("attempt", 0))
            and failure in (decision.get("failures") or [])
            and (decision.get("observation") or {}).get("decision_index")
            == decision_index
        ):
            unresolved.append(failure)
    return unresolved


def validate_completion(
    result_path: Path,
    config: dict[str, Any],
    *,
    allow_soft_cost_overrun: bool = False,
) -> dict[str, Any]:
    result_path = result_path.expanduser().resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    schema = result.get("schema_version")
    _require(schema in {"are-controller-run-v0.3", "are-controller-run-v0.4"}, "Unsupported controller result schema")
    expected_schema = "are-controller-run-v0.4" if config.get("trace_two_stage") else "are-controller-run-v0.3"
    _require(schema == expected_schema, "Controller result schema does not match the configured execution mode")
    for field in ("suite_unit_id", "unit_spec_sha256", "suite_sha256"):
        _require(result.get(field) == config.get(field), f"Controller result {field} mismatch")
    _require(result.get("experiment_id") == config.get("experiment_id"), "Controller result experiment_id mismatch")
    _require(result.get("strategy") == config.get("strategy"), "Controller result strategy mismatch")
    _require(result.get("experiment_seed") == config.get("experiment_seed"), "Controller result seed mismatch")
    _require(result.get("model") == config.get("model"), "Controller result model mismatch")
    _require(result.get("sampling_config") == config.get("sampling"), "Controller result sampling mismatch")
    _require(result.get("completed_actions") == config["max_actions"], "Controller run has an invalid completed action count")
    _require(result.get("failed_actions") == 0, "Controller run contains failed actions")
    _require(
        not _unresolved_infrastructure_failures(result),
        "Controller run contains unresolved infrastructure failures",
    )
    observations = result.get("observations") or []
    _require(len(observations) == config["max_actions"], "Controller result has an invalid observation count")
    tasks = set(config.get("root_tasks") and [row["task_id"] for row in config["root_tasks"]] or [row["task_id"] for row in config["candidates"]])
    expected_task_counts = {1} if config.get("protocol_role") == "canary" else {2, 3}
    _require(
        {row.get("task_id") for row in observations} == tasks
        and len(tasks) in expected_task_counts,
        "Controller result does not cover every evaluation task",
    )
    initial = result.get("initial_total_budget") or {}
    for key in HARD_BUDGET_KEYS:
        _require(float(initial.get(key, -1)) == float(config["total_budget"][key]), f"Controller result initial {key} mismatch")
    usage = audit_usage(result)
    for key in HARD_BUDGET_KEYS:
        _require(
            usage[key] <= float(config["total_budget"][key]) + 1e-12,
            f"Controller result exceeded hard unit {key} budget",
        )
    soft_overruns = _soft_cost_overruns(result)
    _require(
        not soft_overruns
        or allow_soft_cost_overrun
        or config.get("formal_protocol_revision")
        in {
            "TRACE-v0.6-post-hoc-budget-clarification",
            "TRACE-v0.7-frozen-expanded-comparison",
            "TRACE-v0.7.1-infrastructure-exclusion",
        },
        "Controller result contains an action reservation overrun",
    )
    reported_cost = float((result.get("cost_accounting") or {}).get("model_api_actual_usd", usage["cost_usd"]))
    _require(abs(reported_cost - usage["cost_usd"]) <= 1e-9, "Controller result actual model cost is inconsistent")

    if config["strategy"] == "root":
        _require(all(row.get("action") == "root" for row in observations), "Root strategy emitted a non-root action")
        _require(all(sum(row.get("task_id") == task for row in observations) == 6 for task in tasks), "Root strategy must complete six actions per task")
    elif config["strategy"] == "fixed":
        expected = {row["candidate_id"] for row in config["candidates"]}
        _require(all(row.get("action") == "branch" for row in observations), "Fixed strategy emitted a non-branch action")
        _require(all(sum(row.get("candidate_id") == candidate for row in observations) == 2 for candidate in expected), "Fixed strategy must complete two branches per candidate")
    elif config["strategy"] == "adaptive":
        expected = {row["candidate_id"] for row in config["candidates"]}
        _require(all(row.get("action") in {"branch", "continue"} and row.get("candidate_id") in expected for row in observations), "Adaptive strategy emitted an invalid action distribution")
    else:
        root_budget = int(config["trace_two_stage"]["root_budget"])
        expansion_factor = int(config["trace_two_stage"]["expansion_factor"])
        expansion_budget = root_budget * expansion_factor
        roots_per_task = root_budget // len(tasks)
        expansions_per_task = expansion_budget // len(tasks)
        _require(root_budget % len(tasks) == 0, "Two-stage TRACE root budget must be balanced across tasks")
        _require(expansion_budget % len(tasks) == 0, "Two-stage TRACE expansion budget must be balanced across tasks")
        stages = [row.get("trace_stage") for row in observations]
        _require(stages.count("root") == root_budget, "Two-stage TRACE has an invalid root action count")
        _require(sum(stage in {"prefix", "fallback_root"} for stage in stages) == expansion_budget, "Two-stage TRACE has an invalid expansion action count")
        for task in tasks:
            task_rows = [row for row in observations if row.get("task_id") == task]
            _require(
                sum(row.get("trace_stage") == "root" for row in task_rows) == roots_per_task
                and sum(
                    row.get("trace_stage") in {"prefix", "fallback_root"}
                    for row in task_rows
                )
                == expansions_per_task,
                "Two-stage TRACE has an invalid per-task action distribution",
            )
    return result


def _usage(result: dict[str, Any]) -> dict[str, float]:
    return audit_usage(result)


def _execution_spec(config: dict[str, Any]) -> dict[str, Any]:
    ignored = {
        "output_dir",
        "suite_sha256",
        "suite_unit_id",
        "unit_spec_sha256",
        "checkpoint_inventory_provenance",
        "checkpoint_inventory_sha256",
        "formal_protocol_revision",
    }
    return {key: value for key, value in config.items() if key not in ignored}


def _admit_carry_over(manifest: dict[str, Any], ledger: dict[str, Any]) -> None:
    carry = manifest.get("carry_over") or {}
    expected_results = carry.get("results") or {}
    if not expected_results:
        return
    source_path = Path(carry["source_manifest"])
    _require(_file_hash(source_path) == carry["source_manifest_sha256"], "Carry-over source manifest hash mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    _require(source.get("suite_sha256") == carry["source_suite_sha256"], "Carry-over source suite mismatch")
    source_inventory = dict(source["checkpoint_inventory"])
    target_inventory = dict(manifest["checkpoint_inventory"])
    for inventory in (source_inventory, target_inventory):
        inventory.pop("protocol_sha256", None)
        inventory.pop("checkpoint_inventory_sha256", None)
    _require(source_inventory == target_inventory, "Carry-over checkpoint inventory content mismatch")
    source_units = {unit["suite_unit_id"]: unit for unit in source["units"]}
    target_units = {unit["suite_unit_id"]: unit for unit in manifest["units"]}
    for unit_id, expected_hash in expected_results.items():
        source_unit = source_units[unit_id]
        target_unit = target_units[unit_id]
        source_config = _load_config(source_unit, source["suite_sha256"])
        target_config = _load_config(target_unit, manifest["suite_sha256"])
        _require(_execution_spec(source_config) == _execution_spec(target_config), f"Carry-over execution spec mismatch: {unit_id}")
        result_path = Path(source_unit["output_dir"]) / "controller_run.json"
        _require(_file_hash(result_path) == expected_hash, f"Carry-over result hash mismatch: {unit_id}")
        result = validate_completion(
            result_path, source_config, allow_soft_cost_overrun=True
        )
        ledger["units"][unit_id] = {
            "status": "carried",
            "result_path": str(result_path),
            "usage": _usage(result),
            "soft_action_cost_overruns": _soft_cost_overruns(result),
            "provenance": {
                "source_suite_sha256": source["suite_sha256"],
                "source_manifest": str(source_path),
                "source_manifest_sha256": carry["source_manifest_sha256"],
                "source_config": source_unit["config_path"],
                "source_config_sha256": source_unit["config_sha256"],
                "source_unit_spec_sha256": source_unit["unit_spec_sha256"],
                "source_result_sha256": expected_hash,
                "compatibility_spec_sha256": _hash(_execution_spec(source_config)),
            },
        }


def initialize_revised_ledger(manifest_path: Path) -> Path:
    """Create the independent v0.6 ledger and admit only hash-pinned results."""
    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(
        manifest.get("schema_version") == REVISED_SUITE_SCHEMA_VERSION,
        "Recovery requires a revised materialization manifest",
    )
    ledger_path = manifest_path.parent / "execution_ledger.json"
    _require(not ledger_path.exists(), f"Execution ledger already exists: {ledger_path}")
    ledger = {
        "schema_version": REVISED_LEDGER_SCHEMA_VERSION,
        "suite_sha256": manifest["suite_sha256"],
        "global_budget": manifest["global_budget"],
        "units": {
            unit["suite_unit_id"]: {"status": "pending"}
            for unit in manifest["units"]
        },
    }
    _admit_carry_over(manifest, ledger)
    _require(
        sum(entry.get("status") == "carried" for entry in ledger["units"].values())
        == len((manifest.get("carry_over") or {}).get("results") or {}),
        "Not all declared carry-over results were admitted",
    )
    _write_json(ledger_path, ledger)
    return ledger_path


def run_suite(
    manifest_path: Path,
    *,
    controller_command: str = "are-run-controller",
    max_parallel_units: int = 1,
    max_units: int | None = None,
    authorize_paid_execution: bool = False,
) -> Path:
    _require(1 <= max_parallel_units <= 10, "max_parallel_units must be between 1 and 10")
    _require(max_units is None or max_units > 0, "max_units must be greater than zero")
    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    revised = manifest.get("schema_version") == REVISED_SUITE_SCHEMA_VERSION
    _require(revised or manifest.get("schema_version") == SUITE_SCHEMA_VERSION, "Unsupported materialization manifest")
    protocol_path = Path(manifest["protocol_path"])
    _require(_file_hash(protocol_path) == manifest["protocol_sha256"], "Materialized protocol hash mismatch")
    protocol, _, active_strategies = _validate_protocol(protocol_path)
    if protocol["schema_version"] == SUBSET_PROTOCOL_SCHEMA_VERSION:
        _require(
            authorize_paid_execution,
            "v0.8 execution requires explicit paid-execution authorization",
        )
    expected_units = len(active_strategies) * len(protocol["replicate_seeds"])
    _require(
        manifest.get("unit_count") == expected_units
        and len(manifest.get("units") or []) == expected_units,
        f"Materialized suite must contain exactly {expected_units} units",
    )
    expected_global = dict(GLOBAL_BUDGET)
    if revised:
        expected_global = {
            key: sum(float(unit["unit_budget"][key]) for unit in manifest["units"])
            for key in HARD_BUDGET_KEYS
        }
    _require(manifest.get("global_budget") == expected_global, "Materialized suite global budget mismatch")
    _require(
        len({unit.get("suite_unit_id") for unit in manifest["units"]}) == expected_units,
        "Materialized suite unit IDs must be unique",
    )
    suite_sha256 = manifest["suite_sha256"]
    suite_dir = manifest_path.parent
    ledger_path = suite_dir / "execution_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        expected_ledger_schema = REVISED_LEDGER_SCHEMA_VERSION if revised else LEDGER_SCHEMA_VERSION
        _require(ledger.get("schema_version") == expected_ledger_schema, "Unsupported execution ledger")
        _require(ledger.get("suite_sha256") == suite_sha256, "Execution ledger belongs to another suite")
    else:
        if revised:
            initialize_revised_ledger(manifest_path)
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        else:
            ledger = {
                "schema_version": LEDGER_SCHEMA_VERSION,
                "suite_sha256": suite_sha256,
                "global_budget": manifest["global_budget"],
                "units": {unit["suite_unit_id"]: {"status": "pending"} for unit in manifest["units"]},
            }
            _write_json(ledger_path, ledger)

    actual = {key: 0.0 for key in manifest["global_budget"]}
    reserved = {key: 0.0 for key in manifest["global_budget"]}
    prepared: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    for unit in manifest["units"]:
        config = _load_config(unit, suite_sha256)
        final_path = Path(unit["output_dir"]) / "controller_run.json"
        entry = ledger["units"].setdefault(unit["suite_unit_id"], {"status": "pending"})
        if final_path.exists():
            try:
                result = validate_completion(final_path, config)
            except (KeyError, TypeError, ValueError) as error:
                entry.update({"status": "failed_validation", "validation_error": str(error)})
                _write_json(ledger_path, ledger)
                raise
            entry.update({"status": "completed", "result_path": str(final_path), "usage": _usage(result)})
        if entry.get("status") in {"completed", "carried"}:
            entry_result_path = Path(entry.get("result_path") or final_path)
            _require(entry_result_path.exists(), f"Ledger completion has no final result: {entry_result_path}")
            if entry.get("status") == "carried":
                provenance = entry["provenance"]
                source_manifest = Path(provenance["source_manifest"])
                source_config = Path(provenance["source_config"])
                _require(
                    _file_hash(source_manifest) == provenance["source_manifest_sha256"],
                    f"Carry-over source manifest hash mismatch: {unit['suite_unit_id']}",
                )
                _require(
                    _hash(json.loads(source_config.read_text(encoding="utf-8")))
                    == provenance["source_config_sha256"],
                    f"Carry-over source config hash mismatch: {unit['suite_unit_id']}",
                )
                expected_hash = entry["provenance"]["source_result_sha256"]
                _require(_file_hash(entry_result_path) == expected_hash, f"Carry-over result hash mismatch: {unit['suite_unit_id']}")
                result = json.loads(entry_result_path.read_text(encoding="utf-8"))
            else:
                result = validate_completion(entry_result_path, config)
            entry["usage"] = _usage(result)
            for key in actual:
                actual[key] += float(entry["usage"][key])
        elif entry.get("status") in {"reserved", "running", "failed"}:
            reservation = entry.get("reservation") or unit["unit_budget"]
            entry["reservation"] = reservation
            for key in reserved:
                reserved[key] += float(reservation[key])
        prepared.append((unit, config, final_path))
    _write_json(ledger_path, ledger)

    queue = [
        row
        for row in prepared
        if ledger["units"][row[0]["suite_unit_id"]]["status"]
        not in {"completed", "carried"}
    ]
    _require(
        all(
            ledger["units"][unit["suite_unit_id"]]["status"]
            in {"pending", "reserved", "running", "failed"}
            for unit, _, _ in queue
        ),
        "Suite contains a unit that cannot be resumed safely",
    )
    if max_units is not None:
        queue = queue[:max_units]
    executable = shutil.which(controller_command) or controller_command
    active: dict[
        concurrent.futures.Future[subprocess.CompletedProcess[Any]],
        tuple[dict[str, Any], dict[str, Any], Path],
    ] = {}
    first_error: Exception | None = None

    def reserve_and_submit(
        executor: concurrent.futures.ThreadPoolExecutor,
        row: tuple[dict[str, Any], dict[str, Any], Path],
    ) -> None:
        unit, _, _ = row
        entry = ledger["units"][unit["suite_unit_id"]]
        if entry["status"] == "pending":
            for key, cap in manifest["global_budget"].items():
                if actual[key] + reserved[key] + float(unit["unit_budget"][key]) > float(cap) + 1e-12:
                    raise RuntimeError(
                        f"Global suite {key} reservation would exceed the remaining budget"
                    )
            entry.update({"status": "reserved", "reservation": unit["unit_budget"]})
            for key in reserved:
                reserved[key] += float(unit["unit_budget"][key])
        entry["status"] = "running"
        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        _write_json(ledger_path, ledger)
        future = executor.submit(
            subprocess.run,
            [executable, "--config", unit["config_path"]],
            check=False,
        )
        active[future] = row

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel_units) as executor:
        while queue or active:
            while queue and len(active) < max_parallel_units and first_error is None:
                reserve_and_submit(executor, queue.pop(0))
            if not active:
                break
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                unit, config, final_path = active.pop(future)
                entry = ledger["units"][unit["suite_unit_id"]]
                completed = future.result()
                if completed.returncode != 0:
                    entry.update({"status": "failed", "returncode": completed.returncode})
                    first_error = first_error or RuntimeError(
                        f"Controller failed for {unit['suite_unit_id']} with exit code {completed.returncode}"
                    )
                    _write_json(ledger_path, ledger)
                    continue
                try:
                    result = validate_completion(final_path, config)
                except (KeyError, TypeError, ValueError) as error:
                    entry.update(
                        {"status": "failed_validation", "validation_error": str(error)}
                    )
                    first_error = first_error or error
                    _write_json(ledger_path, ledger)
                    continue
                usage = _usage(result)
                reservation = entry["reservation"]
                for key in actual:
                    reserved[key] -= float(reservation[key])
                    actual[key] += usage[key]
                entry.update(
                    {
                        "status": "completed",
                        "result_path": str(final_path),
                        "usage": usage,
                    }
                )
                _write_json(ledger_path, ledger)
    if first_error is not None:
        raise first_error
    if any(
        entry.get("status") not in {"completed", "carried"}
        for entry in ledger["units"].values()
    ):
        return ledger_path

    results = []
    totals = {key: 0.0 for key in manifest["global_budget"]}
    for unit in manifest["units"]:
        entry = ledger["units"][unit["suite_unit_id"]]
        _require(entry.get("status") in {"completed", "carried"}, f"Suite unit is incomplete: {unit['suite_unit_id']}")
        for key in totals:
            totals[key] += float(entry["usage"][key])
        results.append({"suite_unit_id": unit["suite_unit_id"], "strategy_name": unit["strategy_name"], "seed": unit["seed"], "result_path": entry["result_path"], "usage": entry["usage"]})
    summary = {
        "schema_version": REVISED_SUMMARY_SCHEMA_VERSION if revised else SUMMARY_SCHEMA_VERSION,
        "suite_sha256": suite_sha256,
        "completed_units": len(results),
        "global_budget": manifest["global_budget"],
        "actual_usage": totals,
        "remaining_budget": {key: float(manifest["global_budget"][key]) - totals[key] for key in totals},
        "results": results,
    }
    summary_path = suite_dir / "summary.json"
    _write_json(summary_path, summary)
    return summary_path


def _defaults() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[2]
    return (
        root / "configs" / "algorithm-comparison-suite-trace-v0.5.json",
        root / "runs" / "formal-checkpoints-trace-v0.5",
    )


def main() -> None:
    protocol_default, checkpoints_default = _defaults()
    parser = argparse.ArgumentParser(description="Validate, materialize, and run the frozen comparison suite.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "materialize", "plan"):
        child = subparsers.add_parser(name)
        child.add_argument("--protocol", type=Path, default=protocol_default)
        if name != "plan":
            child.add_argument("--checkpoints", type=Path, default=checkpoints_default)
        if name == "materialize":
            child.add_argument("--out", type=Path, required=True)
            child.add_argument("--swebench-root", type=Path, required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--controller-command", default="are-run-controller")
    run_parser.add_argument("--max-parallel-units", type=int, default=1)
    run_parser.add_argument("--max-units", type=int)
    run_parser.add_argument("--authorize-paid-execution", action="store_true")
    recover_parser = subparsers.add_parser("recover")
    recover_parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        validated = validate_inputs(args.protocol, args.checkpoints)
        print(json.dumps({"checkpoint_inventory_sha256": validated["inventory"]["checkpoint_inventory_sha256"], "checkpoint_count": len(validated["inventory"]["checkpoints"])}, sort_keys=True))
    elif args.command == "materialize":
        print(materialize_suite(args.protocol, args.checkpoints, args.out, args.swebench_root))
    elif args.command == "plan":
        print(json.dumps(plan_protocol(args.protocol), indent=2, sort_keys=True))
    elif args.command == "run":
        print(
            run_suite(
                args.manifest,
                controller_command=args.controller_command,
                max_parallel_units=args.max_parallel_units,
                max_units=args.max_units,
                authorize_paid_execution=args.authorize_paid_execution,
            )
        )
    else:
        print(initialize_revised_ledger(args.manifest))


if __name__ == "__main__":
    main()
