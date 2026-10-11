#!/usr/bin/env python3
"""Reproducible, stdlib-only analysis of the expanded v0.7.1 comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, variance
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adaptive_rollout.comparison_suite import validate_completion  # noqa: E402
from adaptive_rollout.budget_estimator import (  # noqa: E402
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.rl_metrics import compute_rl_oriented_metrics  # noqa: E402


DEFAULT_DATASET = ROOT / "datasets" / "expanded-comparison-trace-v0.7.1-r3"
DEFAULT_OUTPUT = ROOT / "evidence" / "expanded-comparison-trace-v0.7.1-r3"
BOOTSTRAP_SEED = 20261011
TASK_REPOSITORY_PATTERN = re.compile(r"^instance_(.+)-[0-9a-f]{40}(?:-v.*)?$")
STRATEGIES = (
    "root_uniform",
    "fixed_branching",
    "success_oriented_adaptive",
    "trace_contrastive",
    "cost_aware_contrastive",
)
RUNTIME_STRATEGY = {
    "root": "root_uniform",
    "fixed": "fixed_branching",
    "adaptive": "success_oriented_adaptive",
    "trace_contrastive": "trace_contrastive",
    "cost_aware_contrastive": "cost_aware_contrastive",
}
EXPECTED = {
    "frozen_identities": 135,
    "completed_configs": 120,
    "failed_b04_configs": 15,
    "task_strategy_seed_rows": 330,
    "matched_blocks": 66,
    "actions": 1980,
    "successes": 426,
    "failures": 1554,
    "pairs": 174,
    "action_calls": 20872,
    "protocol_calls": 22456,
    "unique_prefix_calls": 792,
    "physical_dedup_calls": 21664,
    "action_usd": 12.272782191,
    "protocol_usd": 13.163329989,
    "unique_prefix_usd": 0.445273899,
    "physical_dedup_usd": 12.718056090,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def repository_id(task_id: str) -> str:
    match = TASK_REPOSITORY_PATTERN.fullmatch(task_id)
    require(match is not None, f"Cannot parse repository identity from task: {task_id}")
    return match.group(1)


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def success_failure_pairs(rewards: Iterable[float]) -> int:
    """Return the exact number of ordered success/failure choices in one group."""
    values = [float(value) for value in rewards]
    require(all(value in {0.0, 1.0} for value in values), "Rewards must be binary")
    successes = values.count(1.0)
    return successes * (len(values) - successes)


def quantile_type7(values: Sequence[float], probability: float) -> float:
    """R/NumPy linear (Hyndman-Fan type 7) sample quantile."""
    require(bool(values), "A quantile requires at least one value")
    require(0.0 <= probability <= 1.0, "Quantile probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    fraction = position - lower
    if lower == len(ordered) - 1:
        return ordered[lower]
    return ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])


def cluster_bootstrap_ci(
    task_values: dict[str, Sequence[float]],
    repetitions: int = 50_000,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Bootstrap a block mean by resampling independent tasks with replacement."""
    require(repetitions > 0, "Bootstrap repetitions must be positive")
    require(bool(task_values), "The bootstrap requires at least one task")
    tasks = sorted(task_values)
    clusters = [tuple(float(value) for value in task_values[task]) for task in tasks]
    require(all(cluster for cluster in clusters), "Every task cluster must be non-empty")
    cluster_sums = [sum(cluster) for cluster in clusters]
    cluster_sizes = [len(cluster) for cluster in clusters]
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        total = count = 0.0
        for _task in tasks:
            index = rng.randrange(len(tasks))
            total += cluster_sums[index]
            count += cluster_sizes[index]
        estimates.append(total / count)
    return quantile_type7(estimates, 0.025), quantile_type7(estimates, 0.975)


def exact_sign_permutation_pvalue(task_deltas: Sequence[float]) -> float:
    """Exact two-sided cluster-level sign-permutation p-value, computed by DP."""
    fractions = [Fraction(str(value)) for value in task_deltas if float(value) != 0.0]
    if not fractions:
        return 1.0
    denominator = math.lcm(*(value.denominator for value in fractions))
    integers = [int(value * denominator) for value in fractions]
    observed = abs(sum(integers))
    distribution: Counter[int] = Counter({0: 1})
    for value in integers:
        updated: Counter[int] = Counter()
        for previous, count in distribution.items():
            updated[previous + value] += count
            updated[previous - value] += count
        distribution = updated
    extreme = sum(count for signed_sum, count in distribution.items() if abs(signed_sum) >= observed)
    return extreme / (2 ** len(integers))


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values while preserving input order."""
    require(all(0.0 <= value <= 1.0 for value in pvalues), "p-values must be in [0, 1]")
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _sample_variance(values: Sequence[float]) -> float:
    return variance(values) if len(values) > 1 else 0.0


def _fmt(value: Any) -> Any:
    if isinstance(value, float):
        return format(value, ".12g")
    return value


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _fmt(row.get(field, "")) for field in fields})


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_bar_svg(
    path: Path,
    title: str,
    labels: Sequence[str],
    series: Sequence[tuple[str, Sequence[float]]],
    y_label: str,
) -> None:
    """Write a deterministic, dependency-free grouped bar chart."""
    require(labels and series, "SVG chart data must be non-empty")
    require(all(len(values) == len(labels) for _, values in series), "SVG series length mismatch")
    width, height = 960, 560
    left, right, top, bottom = 88, 24, 66, 128
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max((float(value) for _, values in series for value in values), default=0.0)
    scale_max = maximum * 1.1 if maximum else 1.0
    colors = ("#2463a7", "#d06b32", "#438a67", "#8b5aa5", "#b18b2c")
    esc = lambda value: html.escape(str(value), quote=True)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width / 2:g}" y="32" text-anchor="middle" font-family="sans-serif" font-size="21" font-weight="700">{esc(title)}</text>',
        f'<text transform="translate(22 {top + plot_h / 2:g}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{esc(y_label)}</text>',
    ]
    for tick in range(6):
        value = scale_max * tick / 5
        y = top + plot_h - plot_h * tick / 5
        lines.append(f'<line x1="{left}" y1="{y:g}" x2="{left + plot_w}" y2="{y:g}" stroke="#ddd8cf"/>')
        lines.append(f'<text x="{left - 8}" y="{y + 4:g}" text-anchor="end" font-family="monospace" font-size="11">{esc(format(value, ".3g"))}</text>')
    group_w = plot_w / len(labels)
    bar_w = min(34.0, group_w * 0.72 / len(series))
    for label_index, label in enumerate(labels):
        center = left + group_w * (label_index + 0.5)
        for series_index, (name, values) in enumerate(series):
            value = float(values[label_index])
            bar_h = plot_h * value / scale_max
            x = center + (series_index - (len(series) - 1) / 2) * bar_w - bar_w * 0.43
            y = top + plot_h - bar_h
            lines.append(f'<rect x="{x:g}" y="{y:g}" width="{bar_w * 0.86:g}" height="{bar_h:g}" fill="{colors[series_index % len(colors)]}"><title>{esc(name)}: {esc(format(value, ".6g"))}</title></rect>')
        lines.append(f'<text transform="translate({center:g} {top + plot_h + 12:g}) rotate(35)" text-anchor="start" font-family="sans-serif" font-size="11">{esc(label)}</text>')
    legend_x = left
    for index, (name, _) in enumerate(series):
        x = legend_x + index * 190
        lines.append(f'<rect x="{x}" y="{height - 24}" width="12" height="12" fill="{colors[index % len(colors)]}"/>')
        lines.append(f'<text x="{x + 17}" y="{height - 13}" font-family="sans-serif" font-size="11">{esc(name)}</text>')
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_recorded(path_value: str, dataset_root: Path) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute() and path.is_file():
        return path.resolve()
    # Frozen records contain absolute paths. Relocation is supported only within this dataset.
    markers = ("/suites/", "/protocols/", "/multisuite-v0.7-state/")
    for marker in markers:
        if marker in path_value:
            candidate = dataset_root / marker.strip("/") / path_value.split(marker, 1)[1]
            if candidate.is_file():
                return candidate.resolve()
    if path.is_file():
        return path.resolve()
    raise FileNotFoundError(path_value)


def _resolve_project_recorded(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute() and (path.is_file() or path.is_dir()):
        return path.resolve()
    for marker in ("/datasets/", "/evidence/", "/configs/"):
        if marker in path_value:
            candidate = ROOT / marker.strip("/") / path_value.split(marker, 1)[1]
            if candidate.is_file() or candidate.is_dir():
                return candidate.resolve()
    if path.is_file() or path.is_dir():
        return path.resolve()
    raise FileNotFoundError(path_value)


def _validated_trace_prefix_groups(
    extracted: Sequence[dict[str, Any]],
    observations: Sequence[dict[str, Any]],
    context: str = "trace result",
) -> tuple[dict[str, list[float]], dict[str, str]]:
    root_observations: dict[int, dict[str, Any]] = {}
    for row in observations:
        if row["action"] != "root" or row.get("trace_stage") not in {None, "root"}:
            continue
        decision_index = int(row.get("stage_decision_index", row["decision_index"]))
        require(decision_index not in root_observations, "Duplicate TRACE root-stage decision identity")
        root_observations[decision_index] = row
    for row in extracted:
        decision_index = int(row["source_root_decision_index"])
        root = root_observations.get(decision_index)
        require(root is not None, "Extracted prefix references a missing root observation")
        require(row["root_action_id"] == f"root-action-{decision_index:03d}", "Extracted prefix root action identity mismatch")
        require(row["task_id"] == root["task_id"], "Extracted prefix task differs from its root observation")
        require(
            float(row["factual_terminal_reward"]) == float(root["reward"]),
            f"Extracted prefix factual reward differs from root {decision_index} in {context}: {row['factual_terminal_reward']} != {root['reward']}",
        )
    return (
        {
            f"prefix:{row['prefix_occurrence_id']}": [float(row["factual_terminal_reward"])]
            for row in extracted
        },
        {
            f"prefix:{row['prefix_occurrence_id']}": str(row["task_id"])
            for row in extracted
        },
    )


def _recomputed_metrics(result: dict[str, Any]) -> dict[str, Any]:
    if result["schema_version"] == "are-controller-run-v0.4":
        initial_rewards, initial_tasks = _validated_trace_prefix_groups(
            result["trace_two_stage"]["extracted_prefixes"],
            result["observations"],
            str(result["experiment_id"]),
        )
        stages = {group_id: "prefix" for group_id in initial_rewards}
        for observation in result["observations"]:
            if observation["action"] == "root":
                group_id = f"root-group:{observation['candidate_id']}"
                initial_tasks[group_id] = observation["task_id"]
                stages[group_id] = "root"
    else:
        nodes = result["trajectory_tree"]["nodes"]
        initial_rewards = {
            str(node["node_id"]): [float(node["observed_endpoint_reward"])]
            for node in nodes
            if node.get("observed_endpoint_reward") is not None
        }
        initial_tasks = {
            str(node["node_id"]): str(node["task_id"])
            for node in nodes
            if node.get("kind") in {"root", "checkpoint"}
        }
        stages = {
            str(node["node_id"]): (
                "root" if node.get("kind") == "root" else "prefix"
            )
            for node in nodes
            if node.get("kind") in {"root", "checkpoint"}
        }
    return compute_rl_oriented_metrics(
        result["observations"],
        task_ids={str(row["task_id"]) for row in result["observations"]},
        initial_group_rewards=initial_rewards,
        initial_group_tasks=initial_tasks,
        declared_group_stages=stages,
        incremental_model_cost_usd=float(result["incremental_model_cost_usd"]),
        total_model_cost_usd=float(result["budget_matched_model_cost_usd"]),
        rollout_wall_clock_seconds=float(result["wall_clock_seconds"]),
    )


def _metric_pairs(result: dict[str, Any]) -> tuple[dict[str, int], int]:
    recomputed = _recomputed_metrics(result)
    require(
        recomputed["groups"] == result["rl_oriented_metrics"]["groups"],
        "Stored reward groups differ from observations and factual lineage",
    )
    require(
        recomputed["success_failure_pair_count"]
        == result["rl_oriented_metrics"]["success_failure_pair_count"],
        "Stored pair total differs from observations and factual lineage",
    )
    by_task: defaultdict[str, int] = defaultdict(int)
    total = 0
    for group in recomputed["groups"]:
        successes = int(group["successes"])
        failures = int(group["failures"])
        pairs = successes * failures
        require(pairs == int(group["success_failure_pairs"]), "Stored group pair count is not successes*failures")
        require(group.get("task_id"), "Reward group is missing its task identity")
        by_task[str(group["task_id"])] += pairs
        total += pairs
    require(total == int(result["rl_oriented_metrics"]["success_failure_pair_count"]), "Run pair total disagrees with exact groups")
    return dict(by_task), total


def _failure_evidence(entry: dict[str, Any], dataset_root: Path) -> dict[str, Any]:
    evidence = {key: entry[key] for key in ("attempts", "returncode", "validation_error", "usage", "result_path") if key in entry}
    if "result_path" in evidence:
        evidence["result_path"] = display_path(
            _resolve_recorded(str(evidence["result_path"]), dataset_root)
        )
    if "stderr" in entry:
        lines = [line for line in str(entry["stderr"]).splitlines() if line]
        evidence["stderr_sha256"] = hashlib.sha256(str(entry["stderr"]).encode()).hexdigest()
        evidence["terminal_error"] = lines[-1] if lines else ""
    return evidence


def analyze(dataset_root: Path, output_dir: Path, bootstrap_repetitions: int) -> dict[str, Any]:
    dataset_root = dataset_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    require("v0.6" not in str(dataset_root), "v0.6 data must remain separate from this analysis")
    coordinator_path = dataset_root / "coordinator.json"
    ledger_path = dataset_root / "multisuite-v0.7-state" / "execution_ledger.json"
    coordinator, ledger = read_json(coordinator_path), read_json(ledger_path)
    require(coordinator.get("schema_version") == "are-multisuite-coordinator-v0.7", "Wrong coordinator schema")
    require(ledger.get("schema_version") == "are-multisuite-ledger-v0.7", "Wrong central ledger schema")
    require(ledger.get("coordinator_sha256") == sha256(coordinator_path), "Central ledger coordinator hash mismatch")
    require(len(ledger.get("units", {})) == EXPECTED["frozen_identities"], "Central ledger must contain 135 identities")

    suite_data: dict[str, dict[str, Any]] = {}
    provenance_suites = []
    unit_specs: dict[str, tuple[dict[str, Any], Path, dict[str, Any], Path]] = {}
    all_manifest_ids: set[str] = set()
    for suite_spec in coordinator["suites"]:
        suite_id = str(suite_spec["suite_id"])
        manifest_path = _resolve_recorded(str(suite_spec["manifest"]), dataset_root)
        manifest = read_json(manifest_path)
        protocol_path = _resolve_recorded(str(manifest["protocol_path"]), dataset_root)
        protocol = read_json(protocol_path)
        require(protocol.get("schema_version") == "are-algorithm-comparison-suite-v0.7.1", f"Non-v0.7.1 protocol: {suite_id}")
        require(protocol.get("suite_id") == suite_id, f"Protocol suite mismatch: {suite_id}")
        require(sha256(protocol_path) == manifest["protocol_sha256"], f"Protocol hash mismatch: {suite_id}")
        require(manifest.get("unit_count") == 15 and len(manifest.get("units", [])) == 15, f"Manifest count mismatch: {suite_id}")
        suite_ledger_path = dataset_root / "multisuite-v0.7-state" / "suites" / suite_id / "execution_ledger.json"
        suite_ledger = read_json(suite_ledger_path)
        require(suite_ledger.get("suite_sha256") == manifest.get("suite_sha256"), f"Suite ledger hash mismatch: {suite_id}")
        preparations = manifest["checkpoint_inventory"]["preparations"]
        suite_data[suite_id] = {"manifest": manifest, "protocol": protocol, "suite_ledger": suite_ledger, "preparations": preparations}
        provenance_suites.append({
            "suite_id": suite_id,
            "manifest_path": display_path(manifest_path), "manifest_sha256": sha256(manifest_path),
            "protocol_path": display_path(protocol_path), "protocol_sha256": sha256(protocol_path),
            "suite_ledger_path": display_path(suite_ledger_path), "suite_ledger_sha256": sha256(suite_ledger_path),
        })
        for unit in manifest["units"]:
            local_id = str(unit["suite_unit_id"])
            global_id = f"{suite_id}:{local_id}"
            require(global_id not in all_manifest_ids, f"Duplicate manifest identity: {global_id}")
            all_manifest_ids.add(global_id)
            config_path = _resolve_recorded(str(unit["config_path"]), dataset_root)
            config = read_json(config_path)
            require(canonical_hash(config) == unit["config_sha256"], f"Config hash mismatch: {global_id}")
            require(config.get("suite_sha256") == manifest.get("suite_sha256"), f"Config suite mismatch: {global_id}")
            require(config.get("suite_unit_id") == local_id, f"Config unit mismatch: {global_id}")
            require(config.get("unit_spec_sha256") == unit.get("unit_spec_sha256"), f"Config unit spec mismatch: {global_id}")
            unit_specs[global_id] = (unit, config_path, config, manifest_path)
    require(all_manifest_ids == set(ledger["units"]), "Coordinator manifests and central ledger identities differ")

    completed_ids = sorted(identity for identity, entry in ledger["units"].items() if entry.get("status") == "completed")
    failed_ids = sorted(identity for identity, entry in ledger["units"].items() if entry.get("status") != "completed")
    require(len(completed_ids) == EXPECTED["completed_configs"], "Expected exactly 120 completed identities")
    require(len(failed_ids) == EXPECTED["failed_b04_configs"] and all(identity.startswith("v0.7-b04:") for identity in failed_ids), "Failures must be exactly all 15 b04 identities")

    result_hashes = []
    config_hashes = []
    runs = []
    task_rows: list[dict[str, Any]] = []
    for global_id in completed_ids:
        ledger_entry = ledger["units"][global_id]
        unit, config_path, config, _ = unit_specs[global_id]
        result_path = _resolve_recorded(str(ledger_entry["result_path"]), dataset_root)
        require(result_path == _resolve_recorded(str(unit["output_dir"] + "/controller_run.json"), dataset_root), f"Ledger result path mismatch: {global_id}")
        result = validate_completion(result_path, config)
        require(result.get("suite_unit_id") == global_id.split(":", 1)[1], f"Result identity mismatch: {global_id}")
        charged_prefix = result.get("shared_prefix_usage") or {} if result.get("shared_prefix_accounting") == "charged_here" else {}
        reconstructed_calls = sum(int(row["incremental_calls"]) for row in result["observations"]) + int(charged_prefix.get("model_calls") or 0)
        reconstructed_cost = sum(float(row["incremental_cost_usd"]) for row in result["observations"]) + float(charged_prefix.get("cost_usd") or 0)
        require(reconstructed_calls == int(ledger_entry["usage"]["model_calls"]), f"Central ledger call usage mismatch: {global_id}")
        require(abs(reconstructed_cost - float(ledger_entry["usage"]["cost_usd"])) <= 1e-12, f"Central ledger cost usage mismatch: {global_id}")
        strategy = RUNTIME_STRATEGY.get(str(result["strategy"]))
        require(strategy in STRATEGIES, f"Unknown strategy: {result['strategy']}")
        observations = result["observations"]
        pair_by_task, run_pairs = _metric_pairs(result)
        tasks = sorted({str(row["task_id"]) for row in observations})
        by_task: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for observation in observations:
            require(float(observation["reward"]) in {0.0, 1.0}, f"Non-binary reward: {global_id}")
            by_task[str(observation["task_id"])].append(observation)
        for task_id in tasks:
            rows = by_task[task_id]
            action_cost = sum(float(row["incremental_cost_usd"]) for row in rows)
            action_calls = sum(int(row["incremental_calls"]) for row in rows)
            successes = sum(float(row["reward"]) == 1.0 for row in rows)
            task_rows.append({
                "suite_id": global_id.split(":", 1)[0], "task_id": task_id,
                "repository_id": repository_id(task_id),
                "strategy": strategy, "seed": int(result["experiment_seed"]),
                "global_unit_id": global_id, "actions": len(rows), "successes": successes,
                "failures": len(rows) - successes, "reward_sum": successes,
                "success_failure_pairs": pair_by_task.get(task_id, 0),
                "action_model_calls": action_calls, "action_model_cost_usd": action_cost,
                "protocol_prefix_calls": 0, "protocol_prefix_cost_usd": 0.0,
                "protocol_model_calls": action_calls, "protocol_model_cost_usd": action_cost,
                "action_wall_seconds": sum(float((row.get("timing") or {}).get("rollout_wall_seconds") or 0) + float((row.get("timing") or {}).get("regrade_wall_seconds") or 0) + float(row.get("retry_wall_seconds") or 0) for row in rows),
            })
        require(sum(row["success_failure_pairs"] for row in task_rows if row["global_unit_id"] == global_id) == run_pairs, f"Task pair split mismatch: {global_id}")
        runs.append(result)
        result_hashes.append({"global_unit_id": global_id, "path": display_path(result_path), "sha256": sha256(result_path)})
        config_hashes.append({"global_unit_id": global_id, "path": display_path(config_path), "sha256": sha256(config_path)})

    admitted_suites = sorted({row["suite_id"] for row in task_rows})
    prefix_assets = []
    assets_by_block: dict[tuple[str, str, int], dict[str, Any]] = {}
    for suite_id in admitted_suites:
        require(suite_id != "v0.7-b04", "Failed b04 suite cannot contribute prefix assets")
        admitted_tasks = {row["task_id"] for row in task_rows if row["suite_id"] == suite_id}
        for record in suite_data[suite_id]["preparations"]:
            task_id, seed = str(record["task_id"]), int(record["seed"])
            require(task_id in admitted_tasks, f"Unexpected preparation task in admitted suite: {suite_id}:{task_id}")
            prep_path = _resolve_project_recorded(str(record["path"]))
            require(prep_path.is_file() and sha256(prep_path) == record["sha256"], f"Preparation provenance mismatch: {suite_id}:{task_id}:{seed}")
            prep = read_json(prep_path)
            asset = {
                "suite_id": suite_id, "task_id": task_id, "seed": seed,
                "preparation_path": display_path(prep_path), "preparation_sha256": sha256(prep_path),
                "run_id": record["run_id"], "model_calls": int(prep["maximum_prefix_api_calls"]),
                "model_cost_usd": float(prep["observed_model_cost_usd"]),
                "metered_seconds_proxy": float(prep["end_to_end_wall_seconds"]),
                "sandbox_rate_cny_per_hour": 0.234,
                "sandbox_estimate_cny": float(prep["end_to_end_wall_seconds"]) * 0.234 / 3600,
                "physical_reuse_count": 2,
            }
            key = (suite_id, task_id, seed)
            require(key not in assets_by_block, f"Duplicate prefix asset: {key}")
            assets_by_block[key] = asset
            prefix_assets.append(asset)
    require(len(prefix_assets) == EXPECTED["matched_blocks"], "Expected exactly 66 unique prefix assets")

    row_by_block_strategy = {(row["suite_id"], row["task_id"], row["seed"], row["strategy"]): row for row in task_rows}
    blocks = sorted(assets_by_block)
    require(len(row_by_block_strategy) == EXPECTED["task_strategy_seed_rows"], "Expected 330 unique task-strategy-seed rows")
    for suite_id, task_id, seed in blocks:
        asset = assets_by_block[(suite_id, task_id, seed)]
        for strategy in STRATEGIES:
            require((suite_id, task_id, seed, strategy) in row_by_block_strategy, f"Incomplete matched block: {suite_id}:{task_id}:{seed}")
        for strategy in ("fixed_branching", "success_oriented_adaptive"):
            row = row_by_block_strategy[(suite_id, task_id, seed, strategy)]
            row["protocol_prefix_calls"] = asset["model_calls"]
            row["protocol_prefix_cost_usd"] = asset["model_cost_usd"]
            row["protocol_model_calls"] += asset["model_calls"]
            row["protocol_model_cost_usd"] += asset["model_cost_usd"]

    totals = {
        "completed_configs": len(completed_ids), "actions": sum(row["actions"] for row in task_rows),
        "successes": sum(row["successes"] for row in task_rows), "failures": sum(row["failures"] for row in task_rows),
        "pairs": sum(row["success_failure_pairs"] for row in task_rows),
        "action_calls": sum(row["action_model_calls"] for row in task_rows),
        "protocol_calls": sum(row["protocol_model_calls"] for row in task_rows),
        "action_usd": sum(row["action_model_cost_usd"] for row in task_rows),
        "protocol_usd": sum(row["protocol_model_cost_usd"] for row in task_rows),
        "unique_prefix_usd": sum(row["model_cost_usd"] for row in prefix_assets),
        "unique_prefix_calls": sum(row["model_calls"] for row in prefix_assets),
    }
    totals["physical_dedup_usd"] = totals["action_usd"] + totals["unique_prefix_usd"]
    totals["physical_dedup_calls"] = totals["action_calls"] + totals["unique_prefix_calls"]
    for key, expected in EXPECTED.items():
        if key in totals:
            tolerance = 1e-12 if isinstance(expected, float) else 0
            require(abs(totals[key] - expected) <= tolerance, f"Authoritative total mismatch for {key}: {totals[key]} != {expected}")

    for row in task_rows:
        row["action_sandbox_estimate_cny"] = row["action_wall_seconds"] * 0.234 / 3600
        row["protocol_sandbox_estimate_cny"] = row["action_sandbox_estimate_cny"]
        if row["strategy"] in {"fixed_branching", "success_oriented_adaptive"}:
            row["protocol_sandbox_estimate_cny"] += assets_by_block[(row["suite_id"], row["task_id"], row["seed"])]["sandbox_estimate_cny"]

    strategy_rows = []
    for strategy in STRATEGIES:
        selected = [row for row in task_rows if row["strategy"] == strategy]
        rewards = [float(row["reward_sum"]) for row in selected]
        pairs = [float(row["success_failure_pairs"]) for row in selected]
        task_reward_means = [mean([float(row["reward_sum"]) for row in selected if row["task_id"] == task]) for task in sorted({row["task_id"] for row in selected})]
        task_pair_means = [mean([float(row["success_failure_pairs"]) for row in selected if row["task_id"] == task]) for task in sorted({row["task_id"] for row in selected})]
        within_reward = mean([_sample_variance([float(row["reward_sum"]) for row in selected if row["task_id"] == task]) for task in sorted({row["task_id"] for row in selected})])
        within_pairs = mean([_sample_variance([float(row["success_failure_pairs"]) for row in selected if row["task_id"] == task]) for task in sorted({row["task_id"] for row in selected})])
        total_pairs = sum(pairs)
        action_cost = sum(float(row["action_model_cost_usd"]) for row in selected)
        protocol_cost = sum(float(row["protocol_model_cost_usd"]) for row in selected)
        protocol_calls = sum(row["protocol_model_calls"] for row in selected)
        successes = sum(row["successes"] for row in selected)
        tasks = sorted({row["task_id"] for row in selected})
        strategy_rows.append({
            "strategy": strategy, "blocks": len(selected), "actions": sum(row["actions"] for row in selected),
            "successes": successes, "failures": sum(row["failures"] for row in selected),
            "action_success_rate": successes / sum(row["actions"] for row in selected),
            "successful_task_seed_blocks": sum(row["successes"] > 0 for row in selected),
            "task_seed_success_rate": sum(row["successes"] > 0 for row in selected) / len(selected),
            "nonzero_pair_tasks": sum(
                any(row["success_failure_pairs"] > 0 for row in selected if row["task_id"] == task)
                for task in tasks
            ),
            "reward_sum": sum(rewards), "reward_mean_per_block": mean(rewards), "success_failure_pairs": total_pairs,
            "pairs_mean_per_block": mean(pairs), "action_model_calls": sum(row["action_model_calls"] for row in selected),
            "protocol_model_calls": protocol_calls,
            "action_model_cost_usd": action_cost, "protocol_model_cost_usd": protocol_cost,
            "pairs_per_action_usd": total_pairs / action_cost if action_cost else None,
            "pairs_per_protocol_usd": total_pairs / protocol_cost if protocol_cost else None,
            "pairs_per_1000_action_calls": total_pairs * 1000 / sum(row["action_model_calls"] for row in selected),
            "pairs_per_1000_protocol_calls": total_pairs * 1000 / protocol_calls,
            "reward_within_task_variance": within_reward, "reward_between_task_variance": _sample_variance(task_reward_means),
            "pairs_within_task_variance": within_pairs, "pairs_between_task_variance": _sample_variance(task_pair_means),
            "sandbox_reference_cny": sum(row["protocol_sandbox_estimate_cny"] for row in selected),
        })

    seed_rows = []
    for strategy in STRATEGIES:
        for seed in sorted({row["seed"] for row in task_rows}):
            selected = [row for row in task_rows if row["strategy"] == strategy and row["seed"] == seed]
            seed_rows.append({
                "strategy": strategy, "seed": seed, "tasks": len(selected), "actions": sum(row["actions"] for row in selected),
                "successes": sum(row["successes"] for row in selected), "failures": sum(row["failures"] for row in selected),
                "reward_sum": sum(row["reward_sum"] for row in selected), "success_failure_pairs": sum(row["success_failure_pairs"] for row in selected),
                "action_model_calls": sum(row["action_model_calls"] for row in selected), "action_model_cost_usd": sum(row["action_model_cost_usd"] for row in selected),
                "protocol_model_calls": sum(row["protocol_model_calls"] for row in selected), "protocol_model_cost_usd": sum(row["protocol_model_cost_usd"] for row in selected),
            })

    stability_rows = []
    for strategy in STRATEGIES:
        for task_id in sorted({row["task_id"] for row in task_rows}):
            selected = sorted((row for row in task_rows if row["strategy"] == strategy and row["task_id"] == task_id), key=lambda row: row["seed"])
            reward_values = [float(row["reward_sum"]) for row in selected]
            pair_values = [float(row["success_failure_pairs"]) for row in selected]
            stability_rows.append({
                "suite_id": selected[0]["suite_id"], "task_id": task_id, "strategy": strategy,
                "seed_count": len(selected), "reward_mean": mean(reward_values), "reward_variance": _sample_variance(reward_values),
                "reward_min": min(reward_values), "reward_max": max(reward_values),
                "pairs_mean": mean(pair_values), "pairs_variance": _sample_variance(pair_values),
                "pairs_min": min(pair_values), "pairs_max": max(pair_values),
            })

    comparison_rows = []
    for left_index, strategy_a in enumerate(STRATEGIES):
        for strategy_b in STRATEGIES[left_index + 1:]:
            for metric in ("reward_sum", "success_failure_pairs"):
                deltas = []
                clustered: defaultdict[str, list[float]] = defaultdict(list)
                repository_clustered: defaultdict[str, list[float]] = defaultdict(list)
                wins = ties = losses = 0
                for suite_id, task_id, seed in blocks:
                    a = float(row_by_block_strategy[(suite_id, task_id, seed, strategy_a)][metric])
                    b = float(row_by_block_strategy[(suite_id, task_id, seed, strategy_b)][metric])
                    delta = a - b
                    deltas.append(delta)
                    clustered[task_id].append(delta)
                    repository_clustered[repository_id(task_id)].append(delta)
                    wins += delta > 0
                    ties += delta == 0
                    losses += delta < 0
                ci_low, ci_high = cluster_bootstrap_ci(dict(clustered), bootstrap_repetitions, BOOTSTRAP_SEED)
                repository_ci_low, repository_ci_high = cluster_bootstrap_ci(
                    dict(repository_clustered), bootstrap_repetitions, BOOTSTRAP_SEED
                )
                task_means = [mean(clustered[task]) for task in sorted(clustered)]
                comparison_rows.append({
                    "strategy_a": strategy_a, "strategy_b": strategy_b, "metric": metric,
                    "primary_cluster_unit": "task",
                    "repository_sensitivity_status": "post_hoc",
                    "exact_sign_and_holm_status": "post_hoc_not_frozen_protocol",
                    "matched_blocks": len(deltas), "mean_a_minus_b": mean(deltas), "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high, "bootstrap_repetitions": bootstrap_repetitions,
                    "bootstrap_seed": BOOTSTRAP_SEED, "exact_task_sign_p_two_sided": exact_sign_permutation_pvalue([sum(clustered[task]) for task in sorted(clustered)]),
                    "repository_clusters": len(repository_clustered),
                    "repository_bootstrap_ci_low": repository_ci_low,
                    "repository_bootstrap_ci_high": repository_ci_high,
                    "exact_repository_sign_p_two_sided": exact_sign_permutation_pvalue(
                        [sum(repository_clustered[key]) for key in sorted(repository_clustered)]
                    ),
                    "wins": wins, "ties": ties, "losses": losses,
                    "within_task_variance": mean([_sample_variance(clustered[task]) for task in sorted(clustered)]),
                    "between_task_variance": _sample_variance(task_means),
                })

    for metric in ("reward_sum", "success_failure_pairs"):
        selected = [row for row in comparison_rows if row["metric"] == metric]
        adjusted = holm_adjust([row["exact_task_sign_p_two_sided"] for row in selected])
        repository_adjusted = holm_adjust(
            [row["exact_repository_sign_p_two_sided"] for row in selected]
        )
        for row, value, repository_value in zip(
            selected, adjusted, repository_adjusted, strict=True
        ):
            row["holm_adjusted_p_within_metric"] = value
            row["repository_holm_adjusted_p_within_metric"] = repository_value

    action_composition: dict[str, Counter[str]] = {
        strategy: Counter() for strategy in STRATEGIES
    }
    adaptive_sources: Counter[str] = Counter()
    adaptive_probabilities: set[float] = set()
    prefix_sources: dict[str, Counter[str]] = {
        "trace_contrastive": Counter(),
        "cost_aware_contrastive": Counter(),
    }
    prefix_probabilities: dict[str, set[float]] = {
        "trace_contrastive": set(),
        "cost_aware_contrastive": set(),
    }
    prefix_expected_costs: dict[str, set[float]] = {
        "trace_contrastive": set(),
        "cost_aware_contrastive": set(),
    }
    allocation_solvers: dict[str, Counter[str]] = {
        "trace_contrastive": Counter(),
        "cost_aware_contrastive": Counter(),
    }
    selected_anchor_rewards: dict[str, Counter[str]] = {
        "trace_contrastive": Counter(),
        "cost_aware_contrastive": Counter(),
    }
    fallback_root_actions = Counter()
    for result in runs:
        strategy = RUNTIME_STRATEGY[str(result["strategy"])]
        action_composition[strategy].update(
            str(observation["action"]) for observation in result["observations"]
        )
        if strategy == "success_oriented_adaptive":
            for decision in result["decisions"]:
                estimate = (decision.get("decision") or {}).get("estimate")
                if estimate:
                    adaptive_sources[str(estimate["source"])] += 1
                    adaptive_probabilities.add(float(estimate["success_probability"]))
        if strategy in prefix_sources:
            trace = result["trace_two_stage"]
            estimates = trace["prefix_estimates"]
            for estimate in estimates.values():
                prefix_sources[strategy][str(estimate["source"])] += 1
                prefix_probabilities[strategy].add(float(estimate["success_probability"]))
                prefix_expected_costs[strategy].add(
                    float(estimate["expected_incremental_cost_usd"])
                )
            extracted = {
                str(row["prefix_occurrence_id"]): row
                for row in trace["extracted_prefixes"]
            }
            selected_roots = set()
            for allocation in trace["prefix_allocations_by_root"].values():
                allocation_solvers[strategy][str(allocation["solver"])] += 1
                for occurrence_id, count in allocation["counts"].items():
                    prefix = extracted[str(occurrence_id)]
                    root_action_id = str(prefix["root_action_id"])
                    selected_roots.add(root_action_id)
                    key = "success" if float(prefix["factual_terminal_reward"]) == 1.0 else "failure"
                    selected_anchor_rewards[strategy][f"{key}_anchored_actions"] += int(count)
            root_rewards = {
                str(row["root_action_id"]): float(row["factual_terminal_reward"])
                for row in trace["extracted_prefixes"]
            }
            selected_anchor_rewards[strategy]["success_anchors"] += sum(
                root_rewards[root] == 1.0 for root in selected_roots
            )
            selected_anchor_rewards[strategy]["failure_anchors"] += sum(
                root_rewards[root] == 0.0 for root in selected_roots
            )
            fallback_root_actions[strategy] += sum(
                int(value) for value in trace["fallback_root_rollouts"].values()
            )

    evidence_specs: dict[str, dict[str, Any]] = {}
    evidence_allowlists: set[tuple[str, ...]] = set()
    evidence_prior_strengths: set[float] = set()
    for _, _, config, _ in unit_specs.values():
        if config.get("evidence_sources"):
            evidence_allowlists.add(tuple(sorted(config["estimator_task_allowlist"])))
            evidence_prior_strengths.add(float(config["prior_strength"]))
        for source in config.get("evidence_sources") or []:
            key = str(source["continuations_sha256"])
            previous = evidence_specs.setdefault(key, source)
            require(previous == source, f"Conflicting estimator evidence source: {key}")
    require(len(evidence_allowlists) == 1, "Formal estimator task allowlist is not constant")
    require(len(evidence_prior_strengths) == 1, "Formal estimator prior strength is not constant")
    allowed_task_ids = set(next(iter(evidence_allowlists)))
    configured_prior_strength = next(iter(evidence_prior_strengths))
    production_sources = []
    evidence_provenance = []
    for expected_hash, source in sorted(evidence_specs.items()):
        source_dir = _resolve_project_recorded(str(source["path"]))
        continuations_path = source_dir / "continuations.jsonl"
        require(sha256(continuations_path) == expected_hash, "Estimator evidence hash mismatch")
        rows = [
            json.loads(line)
            for line in continuations_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        completed = [row for row in rows if row.get("status") == "completed"]
        production_sources.append(
            EvidenceSource(source_dir, str(source["role"]), expected_hash)
        )
        evidence_provenance.append(
            {
                "path": display_path(continuations_path),
                "sha256": expected_hash,
                "role": source["role"],
                "completed_observations": len(completed),
            }
        )
    production_estimator = SmoothedEmpiricalBudgetEstimator.from_sources(
        production_sources,
        prior_strength=configured_prior_strength,
        allowed_task_ids=allowed_task_ids,
    )
    evidence_rows = production_estimator.records
    evidence_successes = sum(int(row["value_reward"]) for row in evidence_rows)
    estimator_states = {
        canonical_hash(result["estimator"]): result["estimator"]
        for result in runs
        if result.get("estimator") is not None
    }
    require(len(estimator_states) == 1, "Formal adaptive estimator state is not constant")
    estimator_state = next(iter(estimator_states.values()))
    prior_strength = float(estimator_state["prior_strength"])
    require(prior_strength == configured_prior_strength, "Configured estimator prior strength mismatch")
    raw_probability = evidence_successes / len(evidence_rows)
    prior_alpha = 0.5 + raw_probability * prior_strength
    prior_beta = 0.5 + (1.0 - raw_probability) * prior_strength
    require(estimator_state["formal_observations"] == len(evidence_rows), "Estimator observation count mismatch")
    require(estimator_state["constant_baseline"]["training_continuations"] == len(evidence_rows), "Estimator training count mismatch")
    require(estimator_state["constant_baseline"]["training_successes"] == evidence_successes, "Estimator success count mismatch")
    require(math.isclose(float(estimator_state["constant_baseline"]["probability"]), raw_probability), "Estimator raw probability mismatch")
    require(math.isclose(float(estimator_state["prior_alpha"]), prior_alpha), "Estimator prior alpha mismatch")
    require(math.isclose(float(estimator_state["prior_beta"]), prior_beta), "Estimator prior beta mismatch")
    estimator_audit = {
        "frozen_development_evidence": {
            "sources": evidence_provenance,
            "observations": len(evidence_rows),
            "successes": evidence_successes,
            "failures": len(evidence_rows) - evidence_successes,
            "raw_constant_probability": raw_probability,
            "prior_strength": prior_strength,
            "prior_alpha": prior_alpha,
            "prior_beta": prior_beta,
            "cold_start_probability": prior_alpha / (prior_alpha + prior_beta),
        },
        "action_composition": {
            strategy: dict(sorted(counter.items()))
            for strategy, counter in action_composition.items()
        },
        "adaptive_selected_estimates": {
            "sources": dict(sorted(adaptive_sources.items())),
            "probabilities": sorted(adaptive_probabilities),
        },
        "two_stage_prefix_estimates": {
            strategy: {
                "sources": dict(sorted(prefix_sources[strategy].items())),
                "probabilities": sorted(prefix_probabilities[strategy]),
                "expected_model_costs_usd": sorted(prefix_expected_costs[strategy]),
                "allocation_solvers": dict(sorted(allocation_solvers[strategy].items())),
                "selected_anchor_rewards": dict(sorted(selected_anchor_rewards[strategy].items())),
                "fallback_root_actions": fallback_root_actions[strategy],
            }
            for strategy in prefix_sources
        },
        "online_estimator_updates": 0,
        "interpretation": "Formal evaluation used frozen evidence only; evaluation rewards did not update estimator parameters.",
    }

    b04_suite_ledger = suite_data["v0.7-b04"]["suite_ledger"]
    failures = []
    for global_id in failed_ids:
        local_id = global_id.split(":", 1)[1]
        central_entry, suite_entry = ledger["units"][global_id], b04_suite_ledger["units"][local_id]
        require(central_entry["status"] == suite_entry["status"], f"Failure ledger status mismatch: {global_id}")
        failures.append({"global_unit_id": global_id, "status": central_entry["status"], "evidence": _failure_evidence(suite_entry, dataset_root)})

    audit = {
        "schema_version": "are-expanded-analysis-audit-v1",
        "dataset_root": display_path(dataset_root),
        "coordinator": {"path": display_path(coordinator_path), "sha256": sha256(coordinator_path)},
        "central_ledger": {"path": display_path(ledger_path), "sha256": sha256(ledger_path)},
        "suites": provenance_suites, "config_hashes": config_hashes, "result_hashes": result_hashes,
        "completed_identities": completed_ids, "failed_b04": failures,
        "counts": {"frozen": len(ledger["units"]), "completed": len(completed_ids), "failed_b04": len(failures), "matched_blocks": len(blocks)},
        "cost_definitions": {
            "action": "Sum of incremental calls and USD on the 1,980 admitted top-level observations.",
            "protocol": "Action usage plus one prepared task-seed prefix charged to each Fixed and Adaptive strategy.",
            "physical_deduplicated": "Action usage plus each of the 66 prepared task-seed prefixes exactly once.",
            "sandbox_reference": "Measured rollout+regrade+retry seconds and applicable prepared-prefix end-to-end seconds at CNY 0.234/hour; reference estimate, not invoice; never combined with USD.",
        },
        "matched_blocks": [{"suite_id": suite, "task_id": task, "seed": seed} for suite, task, seed in blocks],
    }
    summary = {
        "schema_version": "are-expanded-analysis-summary-v1", "dataset": dataset_root.name,
        "bootstrap": {
            "primary_method": "task-cluster resampling",
            "sensitivity_method": "repository-cluster resampling",
            "sensitivity_status": "post_hoc",
            "repository_count": len({row["repository_id"] for row in task_rows}),
            "repetitions": bootstrap_repetitions,
            "seed": BOOTSTRAP_SEED,
            "interval": "95% type-7 percentile",
        },
        "permutation": {
            "status": "post_hoc_sensitivity_not_frozen_protocol_test",
            "method": "exact two-sided cluster-level sign permutation via dynamic programming",
            "assumption": "cluster-effect sign symmetry",
            "task_count": len({row["task_id"] for row in task_rows}),
            "repository_count": len({row["repository_id"] for row in task_rows}),
        },
        "totals": {
            **totals,
            "tasks_with_nonzero_pairs": len(
                {row["task_id"] for row in task_rows if row["success_failure_pairs"] > 0}
            ),
        },
        "sandbox_reference": {
            "action_metered_seconds_proxy": sum(row["action_wall_seconds"] for row in task_rows),
            "unique_prefix_metered_seconds_proxy": sum(row["metered_seconds_proxy"] for row in prefix_assets),
            "physical_dedup_estimate_cny": (sum(row["action_wall_seconds"] for row in task_rows) + sum(row["metered_seconds_proxy"] for row in prefix_assets)) * 0.234 / 3600,
            "status": "reference_rate_estimate_not_provider_invoice", "rate_cny_per_hour": 0.234,
        },
        "definitions": audit["cost_definitions"], "strategies": strategy_rows,
        "estimator_audit": estimator_audit,
    }

    task_fields = ("suite_id", "task_id", "repository_id", "strategy", "seed", "global_unit_id", "actions", "successes", "failures", "reward_sum", "success_failure_pairs", "action_model_calls", "action_model_cost_usd", "protocol_prefix_calls", "protocol_prefix_cost_usd", "protocol_model_calls", "protocol_model_cost_usd", "action_wall_seconds", "action_sandbox_estimate_cny", "protocol_sandbox_estimate_cny")
    write_csv(output_dir / "task_strategy_seed.csv", task_rows, task_fields)
    write_csv(output_dir / "shared_prefix_assets.csv", prefix_assets, tuple(prefix_assets[0]))
    write_csv(output_dir / "strategy_summary.csv", strategy_rows, tuple(strategy_rows[0]))
    write_csv(output_dir / "seed_summary.csv", seed_rows, tuple(seed_rows[0]))
    write_csv(output_dir / "task_strategy_stability.csv", stability_rows, tuple(stability_rows[0]))
    write_csv(output_dir / "paired_comparisons.csv", comparison_rows, tuple(comparison_rows[0]))
    write_json(output_dir / "audit_snapshot.json", audit)
    write_json(output_dir / "summary.json", summary)
    write_bar_svg(
        output_dir / "charts" / "pair_efficiency.svg",
        "Success-failure pair efficiency",
        STRATEGIES,
        [
            ("pairs / protocol USD", [row["pairs_per_protocol_usd"] or 0 for row in strategy_rows]),
            ("pairs / 1,000 protocol calls", [row["pairs_per_1000_protocol_calls"] for row in strategy_rows]),
        ],
        "efficiency (see legend)",
    )
    write_bar_svg(output_dir / "charts" / "reward_pairs.svg", "Reward and contrastive pairs by strategy", STRATEGIES, [("reward", [row["reward_sum"] for row in strategy_rows]), ("pairs", [row["success_failure_pairs"] for row in strategy_rows])], "count")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-repetitions", type=int, default=50_000)
    args = parser.parse_args(argv)
    summary = analyze(args.dataset_root, args.output_dir, args.bootstrap_repetitions)
    print(json.dumps(summary["totals"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
