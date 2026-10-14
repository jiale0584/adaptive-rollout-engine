#!/usr/bin/env python3
"""Validate prefix predictions and Controller decisions without paid execution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_rollout.budget_estimator import (
    BudgetQuery,
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.controller import (
    AdaptiveAllocationController,
    ControllerCandidate,
    ControllerContext,
    RemainingBudget,
)
from adaptive_rollout.estimator import (
    ConstantPredictor,
    LogisticPredictor,
    PrefixExample,
    evaluate_predictions,
)
from adaptive_rollout.features import PREFIX_FEATURE_NAMES, extract_prefix_features

POSTHOC = ROOT / "evidence" / "posthoc-prefix-estimator-v1"
DEFAULT_OUTPUT = ROOT / "evidence" / "estimator-controller-validation-v1"
ACTION_BUDGET = RemainingBudget(
    model_calls=10,
    cost_usd=0.025,
    wall_seconds=1500.0,
    input_tokens=1_000_000,
    output_tokens=81_920,
    max_output_tokens_per_call=8192,
)
SAMPLING = {"temperature": 0.7, "max_tokens": 8192}
MODEL = "deepseek/deepseek-flash"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, sort_keys=True) + "\n")


def verify_checksums(directory: Path) -> None:
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(sha256(directory / name) == expected, f"Checksum mismatch: {name}")


@dataclass(frozen=True)
class Row:
    suite_id: str
    task_id: str
    repository_id: str
    seed: int
    step: int
    checkpoint_id: str
    fingerprint: str
    checkpoint_path: Path
    features: dict[str, float]
    labels: tuple[int, int]
    observation_ids: tuple[str, str]

    @property
    def block(self) -> tuple[str, str, int]:
        return self.suite_id, self.task_id, self.seed

    def example(self) -> PrefixExample:
        return PrefixExample(
            task_id=self.task_id,
            task_group=self.task_id,
            checkpoint_id=self.checkpoint_id,
            checkpoint_fingerprint=self.fingerprint,
            experiment_identity=f"{self.suite_id}:{self.seed}:{self.step}",
            checkpoint_path=self.checkpoint_path,
            features=self.features,
            success_count=sum(self.labels),
            valid_count=2,
            empirical_value=sum(self.labels) / 2,
            continuation_labels=self.labels,
            uncertainty=None,
        )


def load_rows() -> list[Row]:
    feature_rows = read_csv(POSTHOC / "features.csv")
    labels: dict[tuple[str, str, int, int], tuple[tuple[int, int], tuple[str, str]]] = {}
    for raw in read_csv(POSTHOC / "predictions.csv"):
        key = (raw["suite_id"], raw["task_id"], int(raw["seed"]), int(raw["step"]))
        value = (
            (int(raw["label_1"]), int(raw["label_2"])),
            (raw["observation_id_1"], raw["observation_id_2"]),
        )
        if key in labels:
            require(labels[key] == value, f"Prediction label mismatch: {key}")
        labels[key] = value
    rows = []
    for raw in feature_rows:
        key = (raw["suite_id"], raw["task_id"], int(raw["seed"]), int(raw["step"]))
        require(key in labels, f"Missing labels: {key}")
        row_labels, observation_ids = labels[key]
        rows.append(
            Row(
                suite_id=raw["suite_id"],
                task_id=raw["task_id"],
                repository_id=raw["repository_id"],
                seed=int(raw["seed"]),
                step=int(raw["step"]),
                checkpoint_id=raw["checkpoint_id"],
                fingerprint=raw["checkpoint_fingerprint"],
                checkpoint_path=ROOT / raw["checkpoint_path"],
                features={name: float(raw[name]) for name in PREFIX_FEATURE_NAMES},
                labels=row_labels,
                observation_ids=observation_ids,
            )
        )
    require(len(rows) == 198, "Expected 198 checkpoint rows")
    require(len({row.task_id for row in rows}) == 22, "Expected 22 tasks")
    require(sum(len(row.labels) for row in rows) == 396, "Expected 396 outcomes")
    return rows


def log_loss(rows: Sequence[Row], predictions: Sequence[float]) -> float:
    losses = []
    for row, prediction in zip(rows, predictions):
        clipped = min(1 - 1e-15, max(1e-15, prediction))
        losses.extend(
            -(label * math.log(clipped) + (1 - label) * math.log(1 - clipped))
            for label in row.labels
        )
    return fmean(losses)


def metric_summary(rows: list[Row], predictions: list[float]) -> dict[str, Any]:
    metrics = evaluate_predictions(
        [row.example() for row in rows], predictions
    )
    metrics.pop("pairwise_ranking_accuracy", None)
    metrics.pop("ranking_eligible_pairs", None)
    metrics.pop("ranking_eligible_task_groups", None)
    metrics.pop("ranking_undefined_reason", None)
    metrics["log_loss"] = log_loss(rows, predictions)
    return metrics


def prediction_diagnostics(rows: list[Row], predictions: list[float]) -> dict[str, Any]:
    ordered = sorted(predictions)

    def quantile(probability: float) -> float:
        position = (len(ordered) - 1) * probability
        lower = math.floor(position)
        fraction = position - lower
        if lower == len(ordered) - 1:
            return ordered[lower]
        return ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])

    thresholds = {}
    for name, predicate in (
        ("below_0_001", lambda value: value < 0.001),
        ("below_0_01", lambda value: value < 0.01),
        ("below_0_05", lambda value: value < 0.05),
        ("above_0_95", lambda value: value > 0.95),
        ("above_0_99", lambda value: value > 0.99),
        ("above_0_999", lambda value: value > 0.999),
    ):
        selected = [row for row, prediction in zip(rows, predictions) if predicate(prediction)]
        labels = [label for row in selected for label in row.labels]
        thresholds[name] = {
            "checkpoints": len(selected),
            "continuations": len(labels),
            "successes": sum(labels),
            "empirical_rate": sum(labels) / len(labels) if labels else None,
        }
    extremes = []
    for index in sorted(range(len(rows)), key=lambda item: predictions[item])[:3] + sorted(
        range(len(rows)), key=lambda item: predictions[item], reverse=True
    )[:3]:
        row = rows[index]
        extremes.append(
            {
                "task_id": row.task_id,
                "repository_id": row.repository_id,
                "seed": row.seed,
                "step": row.step,
                "prediction": predictions[index],
                "labels": list(row.labels),
            }
        )
    return {
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "quantiles": {str(q): quantile(q) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
        "thresholds": thresholds,
        "extreme_rows": extremes,
    }


def task_grouped_validation(rows: list[Row]) -> dict[str, Any]:
    tasks = sorted({row.task_id for row in rows})
    predictions = {"constant": [None] * len(rows), "logistic": [None] * len(rows)}
    folds = []
    for task in tasks:
        train_indices = [index for index, row in enumerate(rows) if row.task_id != task]
        test_indices = [index for index, row in enumerate(rows) if row.task_id == task]
        require(len(test_indices) == 9, f"Task fold does not contain nine checkpoints: {task}")
        train_examples = [rows[index].example() for index in train_indices]
        constant = ConstantPredictor.fit(train_examples)
        logistic = LogisticPredictor.fit(
            train_examples, l2=1.0, iterations=2000, learning_rate=0.1
        )
        for index in test_indices:
            predictions["constant"][index] = constant.predict(rows[index].example())
            predictions["logistic"][index] = logistic.predict(rows[index].example())
        folds.append(
            {
                "heldout_task": task,
                "repository_id": rows[test_indices[0]].repository_id,
                "training_tasks": 21,
                "training_checkpoints": len(train_indices),
                "training_continuations": sum(len(rows[index].labels) for index in train_indices),
                "test_checkpoints": len(test_indices),
                "test_continuations": sum(len(rows[index].labels) for index in test_indices),
            }
        )
    resolved = {
        name: [float(value) for value in values]
        for name, values in predictions.items()
    }
    metrics = {name: metric_summary(rows, values) for name, values in resolved.items()}
    return {
        "cross_validation": "leave-one-task-out",
        "fold_count": len(folds),
        "split_unit": "task_id",
        "repository_overlap_allowed": True,
        "counts": {
            "tasks": len(tasks),
            "repositories": len({row.repository_id for row in rows}),
            "checkpoints": len(rows),
            "continuations": sum(len(row.labels) for row in rows),
        },
        "folds": folds,
        "metrics": metrics,
        "logistic_minus_constant": {
            "brier_score": metrics["logistic"]["brier_score"]
            - metrics["constant"]["brier_score"],
            "log_loss": metrics["logistic"]["log_loss"]
            - metrics["constant"]["log_loss"],
        },
        "logistic_diagnostics": prediction_diagnostics(rows, resolved["logistic"]),
    }


def observation_map(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    observations = {}
    for record in audit["result_and_config_hashes"]:
        path = ROOT / record["path"]
        require(sha256(path) == record["sha256"], f"Result hash mismatch: {path}")
        result = read_json(path)
        for row in result["observations"]:
            identity = f"{record['global_unit_id']}:decision-{int(row['decision_index']):03d}"
            require(identity not in observations, f"Duplicate observation: {identity}")
            observations[identity] = row
    require(len(observations) == 396, "Expected 396 fixed observations")
    return observations


def frozen_sources(audit: dict[str, Any]) -> list[EvidenceSource]:
    return [
        EvidenceSource(
            path=(ROOT / raw["path"]).parent,
            role=raw["role"],
            sha256=raw["sha256"],
        )
        for raw in audit["original_frozen_estimator"]["evidence_sources"]
    ]


def make_estimator(
    sources: list[EvidenceSource], predictor: LogisticPredictor | None, version: str | None
) -> SmoothedEmpiricalBudgetEstimator:
    return SmoothedEmpiricalBudgetEstimator.from_sources(
        sources,
        prior_strength=2.0,
        predictor=predictor,
        predictor_version=version,
    )


def query(row: Row) -> BudgetQuery:
    return BudgetQuery(
        task_id=row.task_id,
        checkpoint_fingerprint=row.fingerprint,
        model=MODEL,
        sampling_config=SAMPLING,
        budget=ACTION_BUDGET,
        checkpoint_features=row.features,
    )


def context(candidates: list[ControllerCandidate], completed: int) -> ControllerContext:
    return ControllerContext(
        candidates=tuple(candidates),
        remaining_budget=RemainingBudget(60, 0.15, 9000.0),
        action_budget=ACTION_BUDGET,
        completed_actions=completed,
        max_actions=6,
        allowed_actions=("branch", "stop"),
    )


def candidate(row: Row, estimate: Any, branch_count: int) -> ControllerCandidate:
    return ControllerCandidate(
        candidate_id=f"step-{row.step:04d}",
        task_id=row.task_id,
        checkpoint_fingerprint=row.fingerprint,
        checkpoint_features=row.features,
        estimate=estimate,
        branch_count=branch_count,
        continuation_count=0,
        observed_rewards=(),
        action="branch",
        shared_prefix_cost_usd=row.features["prefix_cost_usd"],
    )


def replay_policy(
    block_rows: list[Row],
    estimator: SmoothedEmpiricalBudgetEstimator,
    observations: dict[str, dict[str, Any]],
    *,
    policy: str,
) -> list[dict[str, Any]]:
    controller = AdaptiveAllocationController(stop_on_success=False)
    branch_counts = {row.step: 0 for row in block_rows}
    trace = []
    for decision_index in range(2):
        estimates = {row.step: estimator.estimate(query(row)) for row in block_rows}
        candidates = [
            candidate(row, estimates[row.step], branch_counts[row.step])
            for row in block_rows
            if branch_counts[row.step] < 2
        ]
        scores = {}
        for item in candidates:
            scored = controller.decide(context([item], decision_index))
            scores[item.candidate_id] = {
                "score": scored.score,
                "probability": item.estimate.success_probability,
                "estimate_source": item.estimate.source,
                "sample_count": item.estimate.sample_count,
                "expected_cost_usd": item.estimate.expected_incremental_cost_usd,
            }
        decision = controller.decide(context(candidates, decision_index))
        selected = next(row for row in block_rows if f"step-{row.step:04d}" == decision.candidate_id)
        sibling = branch_counts[selected.step]
        observation_id = selected.observation_ids[sibling]
        observation = observations[observation_id]
        trace.append(
            {
                "policy": policy,
                "decision_index": decision_index,
                "selected_checkpoint": selected.checkpoint_id,
                "selected_step": selected.step,
                "action": decision.action,
                "budget": {
                    "model_calls": ACTION_BUDGET.model_calls,
                    "cost_usd": ACTION_BUDGET.cost_usd,
                    "wall_seconds": ACTION_BUDGET.wall_seconds,
                },
                "reason": decision.reason,
                "selected_score": decision.score,
                "candidate_scores_before_decision": scores,
                "observations_visible_before": decision_index,
                "revealed_after_decision": {
                    "observation_id": observation_id,
                    "completed_at": observation.get("completed_at"),
                    "reward": observation["reward"],
                    "incremental_calls": observation["incremental_calls"],
                    "incremental_cost_usd": observation["incremental_cost_usd"],
                },
            }
        )
        estimator.observe(
            query(selected),
            reward=float(observation["reward"]),
            incremental_calls=int(observation["incremental_calls"]),
            incremental_cost_usd=float(observation["incremental_cost_usd"]),
            observation_id=observation_id,
        )
        branch_counts[selected.step] += 1
    return trace


def controller_validation(rows: list[Row], audit: dict[str, Any]) -> dict[str, Any]:
    fold_payload = read_json(POSTHOC / "fold_models.json")
    fold_models = {
        fold["heldout_repository"]: LogisticPredictor.from_dict(
            fold["models"]["logistic"]
        )
        for fold in fold_payload["folds"]
    }
    observations = observation_map(audit)
    sources = frozen_sources(audit)
    by_block: defaultdict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for row in rows:
        by_block[row.block].append(row)
    traces = []
    initial_changes = 0
    second_action_changes = 0
    distributions = {"constant_cold_start": Counter(), "loro_logistic_empirical": Counter()}
    second_selected_exact = Counter()
    for block in sorted(by_block):
        block_rows = sorted(by_block[block], key=lambda row: row.step)
        require([row.step for row in block_rows] == [3, 7, 12], f"Invalid block: {block}")
        policies = {
            "constant_cold_start": make_estimator(sources, None, None),
            "loro_logistic_empirical": make_estimator(
                sources,
                fold_models[block_rows[0].repository_id],
                f"loro-heldout-{block_rows[0].repository_id}",
            ),
        }
        block_traces = {
            name: replay_policy(
                block_rows, estimator, observations, policy=name
            )
            for name, estimator in policies.items()
        }
        constant_step = block_traces["constant_cold_start"][0]["selected_step"]
        logistic_step = block_traces["loro_logistic_empirical"][0]["selected_step"]
        initial_changes += int(constant_step != logistic_step)
        second_action_changes += int(
            block_traces["constant_cold_start"][1]["selected_step"]
            != block_traces["loro_logistic_empirical"][1]["selected_step"]
        )
        distributions["constant_cold_start"][constant_step] += 1
        distributions["loro_logistic_empirical"][logistic_step] += 1
        for name, policy_trace in block_traces.items():
            second = policy_trace[1]
            key = f"step-{second['selected_step']:04d}"
            second_selected_exact[name] += int(
                second["candidate_scores_before_decision"][key]["estimate_source"]
                == "exact_checkpoint_budget_with_online_observation"
            )
        traces.append(
            {
                "suite_id": block[0],
                "task_id": block[1],
                "repository_id": block_rows[0].repository_id,
                "seed": block[2],
                "initial_action_changed": constant_step != logistic_step,
                "policies": block_traces,
            }
        )
    changed = [row for row in traces if row["initial_action_changed"]]
    return {
        "replay_mode": "serial_two-action_completion-gated",
        "candidate_actions": "branch only; generated child continuations excluded",
        "blocks": len(traces),
        "initial_action_changes": initial_changes,
        "initial_action_change_rate": initial_changes / len(traces),
        "second_action_changes": second_action_changes,
        "second_selected_online_exact": dict(second_selected_exact),
        "initial_step_distribution": {
            name: {str(step): count for step, count in sorted(values.items())}
            for name, values in distributions.items()
        },
        "changed_examples": changed[:8],
        "all_traces": traces,
        "causal_claim_allowed": False,
    }


def teleport_diagnostic() -> dict[str, Any]:
    run_path = ROOT / "runs" / "counterfactual" / "teleport-continuations-001" / "controller_run.json"
    run = read_json(run_path)
    paths = {}
    for observation in run["observations"]:
        paths[int(Path(observation["checkpoint_path"]).name.removeprefix("step-"))] = Path(
            observation["checkpoint_path"]
        )
    payload = read_json(POSTHOC / "runtime_model.json")
    full = LogisticPredictor.from_dict(payload["logistic"])
    folds = read_json(POSTHOC / "fold_models.json")["folds"]
    heldout_payload = next(
        fold["models"]["logistic"]
        for fold in folds
        if fold["heldout_repository"] == "gravitational__teleport"
    )
    heldout = LogisticPredictor.from_dict(heldout_payload)
    budget = {"remaining_api_calls": 1000, "remaining_cost_usd": 1.0, "remaining_wall_seconds": 3600.0}
    rows = []
    for step in sorted(paths):
        features = extract_prefix_features(
            paths[step], remaining_budget=budget, sampling_config=run["sampling_config"]
        )
        rows.append(
            {
                "step": step,
                "full_r3_prediction": full.predict_features(features),
                "teleport_repository_heldout_prediction": heldout.predict_features(features),
                "recorded_rewards": [
                    observation["reward"]
                    for observation in run["observations"]
                    if Path(observation["checkpoint_path"]) == paths[step]
                ],
                "checkpoint_position_training_support": [3, 7, 12],
                "remaining_calls_training_value": 10,
                "remaining_calls_replay_value": 1000,
            }
        )
    return {
        "rows": rows,
        "interpretation": (
            "Both models are highly confident far outside the trained checkpoint-depth and "
            "budget support. The values are integration diagnostics, not calibrated evidence."
        ),
    }


def report(result: dict[str, Any]) -> str:
    loro = result["loro_primary"]
    loto = result["loto_sensitivity"]
    replay = result["controller_replay"]
    examples = replay["changed_examples"][:3]
    example_lines = []
    for row in examples:
        constant = row["policies"]["constant_cold_start"][0]
        logistic = row["policies"]["loro_logistic_empirical"][0]
        constant_key = f"step-{constant['selected_step']:04d}"
        logistic_key = f"step-{logistic['selected_step']:04d}"
        constant_probability = constant["candidate_scores_before_decision"][constant_key][
            "probability"
        ]
        logistic_probability = logistic["candidate_scores_before_decision"][logistic_key][
            "probability"
        ]
        example_lines.append(
            f"| `{row['task_id']}` / {row['seed']} | Step {constant['selected_step']} / "
            f"{constant_probability:.6f} / "
            f"{constant['selected_score']:.6f} | "
            f"Step {logistic['selected_step']} / "
            f"{logistic_probability:.6f} / "
            f"{logistic['selected_score']:.6f} |"
        )
    return f"""# Estimator And Controller Offline Validation

## Scope

This is a local, read-only replay. It made no paid model calls, created no Sandbox, ran no new SWE-bench Pro task, and did not modify historical data. Features are restricted to the original checkpoint-visible `are-prefix-features-v0.1` values.

## Out-of-sample prediction

Primary evidence is the existing 10-fold leave-one-repository-out (LORO) evaluation. It is stricter than task grouping: every task, seed, checkpoint, and continuation from the held-out repository is excluded from fitting. It covers {loro['logistic']['checkpoint_count']} checkpoints and {loro['logistic']['continuation_count']} continuations from 22 tasks and 10 repositories.

Each LORO fold tests 1 repository containing 1-3 tasks, 9-27 checkpoints, and 18-54 continuations; training therefore contains 19-21 tasks, 171-189 checkpoints, and 342-378 continuations. No checkpoint or continuation from a held-out task enters its fold's fit.

| Validation | Model | AUROC | Brier | Log loss |
|---|---|---:|---:|---:|
| LORO | Constant | {loro['constant']['auroc']:.6f} | {loro['constant']['brier_score']:.6f} | {loro['constant']['log_loss']:.6f} |
| LORO | Logistic | {loro['logistic']['auroc']:.6f} | {loro['logistic']['brier_score']:.6f} | {loro['logistic']['log_loss']:.6f} |
| LOTO sensitivity | Constant | {loto['metrics']['constant']['auroc']:.6f} | {loto['metrics']['constant']['brier_score']:.6f} | {loto['metrics']['constant']['log_loss']:.6f} |
| LOTO sensitivity | Logistic | {loto['metrics']['logistic']['auroc']:.6f} | {loto['metrics']['logistic']['brier_score']:.6f} | {loto['metrics']['logistic']['log_loss']:.6f} |

LOTO uses 22 folds. Every fold trains on 21 tasks, 189 checkpoints, and 378 continuations, then tests on one disjoint task with 9 checkpoints and 18 continuations. Repository overlap is allowed in LOTO, so LORO remains primary.

The LORO Logistic improves pooled Brier by {loro['logistic']['brier_score'] - loro['constant']['brier_score']:.6f} and log loss by {loro['logistic']['log_loss'] - loro['constant']['log_loss']:.6f}. Existing repository-cluster uncertainty remains material: the log-loss difference interval crosses zero, while the Brier interval does not. This is exploratory predictive association, not stable calibration proof.

## Overconfidence

LORO predictions range from {result['loro_diagnostics']['minimum']:.3e} to {result['loro_diagnostics']['maximum']:.6f}. There are {result['loro_diagnostics']['thresholds']['below_0_01']['checkpoints']} checkpoints below 0.01 and {result['loro_diagnostics']['thresholds']['above_0_99']['checkpoints']} above 0.99. The maximum prediction belongs to a checkpoint with two failures, demonstrating real tail overconfidence.

Teleport Step 27/33 are outside training support: training positions are 3/7/12 with 10 remaining calls, while the replay states are positions 27/33 with 1,000 remaining calls. Their repository-held-out predictions are {result['teleport']['rows'][0]['teleport_repository_heldout_prediction']:.6f} and {result['teleport']['rows'][1]['teleport_repository_heldout_prediction']:.6f}. Their high values can therefore be explained by extrapolation and must not be treated as calibrated probabilities.

## Controller impact

The real `AdaptiveAllocationController` was replayed on 66 task-seed blocks with identical Step 3/7/12 candidates and the same 10-call, USD 0.025, 1,500-second action budget. Constant cold start uses the frozen 4/9 estimate. Logistic uses the repository-held-out model and then exact empirical evidence only after the selected historical observation completes.

The initial action changes in **{replay['initial_action_changes']} of {replay['blocks']} blocks ({replay['initial_action_change_rate']:.1%})**. Constant selects {replay['initial_step_distribution']['constant_cold_start']}; Logistic selects {replay['initial_step_distribution']['loro_logistic_empirical']}.

| Task / seed | Constant action / probability / score | Logistic action / probability / score |
|---|---:|---:|
{chr(10).join(example_lines)}

Each two-action trace records candidate scores, visible-observation count, selected action, completion timestamp, reward, actual calls, and actual cost. Decision 0 sees zero outcomes. Its selected outcome is appended only after the decision and before decision 1. Generated child `CONTINUE` actions are excluded because complete counterfactual outcomes do not exist.

After that completion-gated update, the two policies' second actions differ in {replay['second_action_changes']} of {replay['blocks']} blocks. The second selected action uses run-local exact evidence in {replay['second_selected_online_exact']['constant_cold_start']} Constant traces and {replay['second_selected_online_exact']['loro_logistic_empirical']} Logistic traces; otherwise the completed checkpoint remains visible among candidate scores even when another checkpoint wins.

Every displayed action is `BRANCH`. The common Controller reason is that posterior value plus uncertainty/cold-start exploration, feature readiness, and the expected-cost penalty produced the highest legal score. The detailed trace preserves each component, estimate source, and the common 10-call / USD 0.025 / 1,500-second budget.

This proves that predictions affect actual Controller choices. It does not prove better success: after policies diverge, the historical table contains sparse sampled outcomes rather than all policy-induced counterfactual trajectories.

## Small real comparison plan

- Strategies: existing Adaptive Controller, Fixed Branching, and Root Uniform.
- Design: 3 reward-blind tasks from distinct repositories, 3 shared seeds, 6 actions per task-strategy-seed.
- Total endpoints: 162 Actions across 27 matched strategy-seed units, plus 9 shared checkpoint-preparation trajectories.
- Action limits: Root 12 calls; Fixed/Adaptive suffix 10 calls; source preparation 12 calls per task-seed.
- Paid-call ceiling: 1,836 physical calls when Fixed and Adaptive share preparation; 1,944 protocol-accounted calls when each strategy is charged its own prefix allowance.
- Model-cost envelope: USD 4.86 under the existing USD 0.54 per three-task strategy-seed unit cap.
- Canary: one complete task-seed block, 18 endpoint Actions, at most 204 physical calls, before authorizing the remaining blocks.
- Reward: identical pristine replay and Verified Reward; infrastructure failures remain null rather than zero.
- Stop: six actions or hard call/USD/token/wall budget per task-strategy-seed; stop the suite on admission/hash/accounting failure. Keep Adaptive `stop_on_success=false` for equal opportunity counts.

The legacy runtime supports all three strategies, but the current formal materializer requires five strategies. A new three-strategy protocol/materialization path must be frozen and locally validated before paid authorization. That is the remaining engineering blocker.

## Conclusions

1. The Estimator has measurable sample-out predictive association: Logistic beats Constant on pooled LORO AUROC, Brier, and log loss. Evidence is exploratory, heterogeneous, and not sufficiently calibrated for literal probability interpretation.
2. The predictions materially change Controller decisions in {replay['initial_action_changes']}/{replay['blocks']} matched blocks under identical budgets.
3. Runtime execution, accounting, verification, and offline policy behavior are ready for a final small comparison. The experiment is not ready to launch until a three-strategy frozen materialization is added and its no-paid-call canary validation passes.
"""


def run(output: Path) -> Path:
    verify_checksums(POSTHOC)
    rows = load_rows()
    audit = read_json(POSTHOC / "audit.json")
    loro = read_json(POSTHOC / "aggregate_metrics.json")
    loro_predictions = {
        (raw["suite_id"], raw["task_id"], int(raw["seed"]), int(raw["step"])): float(
            raw["prediction"]
        )
        for raw in read_csv(POSTHOC / "predictions.csv")
        if raw["model"] == "logistic"
    }
    ordered_loro = [loro_predictions[(row.suite_id, row.task_id, row.seed, row.step)] for row in rows]
    result = {
        "schema_version": "are-estimator-controller-validation-v1",
        "data_provenance": {
            "posthoc_sha256s": sha256(POSTHOC / "SHA256SUMS"),
            "historical_data_modified": False,
            "paid_calls": 0,
            "sandboxes_created": 0,
        },
        "loro_primary": loro,
        "loro_paired_differences": read_json(POSTHOC / "paired_differences.json"),
        "loro_diagnostics": prediction_diagnostics(rows, ordered_loro),
        "loto_sensitivity": task_grouped_validation(rows),
        "teleport": teleport_diagnostic(),
        "controller_replay": controller_validation(rows, audit),
    }
    output = output.expanduser().resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    traces = result["controller_replay"].pop("all_traces")
    write_json(output / "summary.json", result)
    write_jsonl(output / "decision_traces.jsonl", traces)
    (output / "REPORT.md").write_text(report(result), encoding="utf-8")
    checksums = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(output.iterdir())
        if path.name != "SHA256SUMS"
    ]
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(run(args.output))


if __name__ == "__main__":
    main()
