from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION
from adaptive_rollout.features import (
    FEATURE_SCHEMA_VERSION,
    PREFIX_FEATURE_NAMES,
    export_prefix_features,
)


ESTIMATOR_SCHEMA_VERSION = "are-prefix-estimator-v0.1"


class EstimatorUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class PrefixExample:
    task_id: str
    task_group: str
    checkpoint_id: str
    checkpoint_fingerprint: str
    experiment_identity: str | None
    checkpoint_path: Path
    features: dict[str, float]
    success_count: int
    valid_count: int
    empirical_value: float
    continuation_labels: tuple[int, ...]
    uncertainty: dict[str, Any] | None

    @property
    def key(self) -> tuple[str, str, str, str | None]:
        return (
            self.task_id,
            self.checkpoint_id,
            self.checkpoint_fingerprint,
            self.experiment_identity,
        )


class PrefixValuePredictor(Protocol):
    name: str

    def predict(self, example: PrefixExample) -> float: ...

    def to_dict(self) -> dict[str, Any]: ...


def _key(row: dict[str, Any]) -> tuple[str, str, str, str | None]:
    return (
        row["task_id"],
        row["checkpoint_id"],
        row["checkpoint_fingerprint"],
        row.get("experiment_identity"),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_examples(dataset_dir: Path) -> list[PrefixExample]:
    dataset_dir = dataset_dir.expanduser().resolve()
    feature_path = dataset_dir / "prefix_features.jsonl"
    if not feature_path.exists():
        export_prefix_features(dataset_dir, feature_path)
    raw_features = _read_jsonl(feature_path)
    feature_rows: dict[tuple[str, str, str, str | None], dict[str, Any]] = {}
    for row in raw_features:
        if row.get("schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported prefix feature schema")
        key = _key(row)
        if key in feature_rows:
            raise ValueError(f"Duplicate prefix feature key: {key}")
        feature_rows[key] = row
    value_rows = _read_jsonl(dataset_dir / "checkpoint_values.jsonl")
    continuations = _read_jsonl(dataset_dir / "continuations.jsonl")
    seen_values: set[tuple[str, str, str, str | None]] = set()
    for row in value_rows:
        if row.get("schema_version") != DATASET_SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint value schema")
        key = _key(row)
        if key in seen_values:
            raise ValueError(f"Duplicate checkpoint value key: {key}")
        seen_values.add(key)
    labels: dict[tuple[str, str, str, str | None], list[int]] = {}
    for row in continuations:
        if row.get("schema_version") != DATASET_SCHEMA_VERSION:
            raise ValueError("Unsupported continuation schema")
        if row.get("status") != "completed":
            continue
        reward = row.get("value_reward")
        if reward not in (0, 0.0, 1, 1.0):
            raise ValueError("Prefix value evaluation requires binary rewards in {0, 1}")
        labels.setdefault(_key(row), []).append(int(reward))

    examples = []
    for value in value_rows:
        key = _key(value)
        feature = feature_rows.get(key)
        if feature is None:
            raise ValueError(f"Missing prefix features for checkpoint {key}")
        checkpoint_labels = tuple(labels.get(key, []))
        valid_count = int(value.get("valid_continuations") or 0)
        if len(checkpoint_labels) != valid_count:
            raise ValueError(f"Continuation labels do not match valid_count for {key}")
        if not checkpoint_labels:
            continue
        empirical_value = statistics.fmean(checkpoint_labels)
        examples.append(
            PrefixExample(
                task_id=value["task_id"],
                task_group=value.get("task_group", value["task_id"]),
                checkpoint_id=value["checkpoint_id"],
                checkpoint_fingerprint=value["checkpoint_fingerprint"],
                experiment_identity=value.get("experiment_identity"),
                checkpoint_path=Path(feature["checkpoint_path"]),
                features={name: float(feature["features"][name]) for name in PREFIX_FEATURE_NAMES},
                success_count=sum(checkpoint_labels),
                valid_count=valid_count,
                empirical_value=empirical_value,
                continuation_labels=checkpoint_labels,
                uncertainty=value.get("uncertainty"),
            )
        )
    return examples


def split_task_groups(
    examples: list[PrefixExample], *, seed: int, validation_fraction: float
) -> dict[str, str]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups = sorted({example.task_group for example in examples})
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        return {group: "train" for group in groups}
    validation_count = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
    validation = set(groups[:validation_count])
    return {group: "validation" if group in validation else "train" for group in groups}


@dataclass
class ConstantPredictor:
    probability: float
    training_successes: int
    training_continuations: int
    name: str = "constant"

    @classmethod
    def fit(cls, examples: list[PrefixExample]) -> "ConstantPredictor":
        total = sum(example.valid_count for example in examples)
        successes = sum(example.success_count for example in examples)
        if total == 0:
            raise EstimatorUnavailable("Constant baseline has no valid training outcomes")
        return cls(successes / total, successes, total)

    def predict(self, example: PrefixExample) -> float:
        return self.probability

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "probability": self.probability,
            "training_successes": self.training_successes,
            "training_continuations": self.training_continuations,
        }


@dataclass
class LogisticPredictor:
    intercept: float
    coefficients: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]
    l2: float
    iterations: int
    training_successes: int
    training_continuations: int
    name: str = "logistic"

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LogisticPredictor":
        if payload.get("type") != "logistic":
            raise ValueError("Estimator artifact is not a logistic model")
        if payload.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported logistic feature schema")

        def finite_number(name: str, value: Any) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Logistic {name} must be numeric")
            result = float(value)
            if not math.isfinite(result):
                raise ValueError(f"Logistic {name} must be finite")
            return result

        def feature_map(name: str) -> dict[str, float]:
            raw = payload.get(name)
            if not isinstance(raw, dict) or set(raw) != set(PREFIX_FEATURE_NAMES):
                raise ValueError(
                    f"Logistic {name} must exactly match the feature schema"
                )
            return {
                feature: finite_number(f"{name}.{feature}", raw[feature])
                for feature in PREFIX_FEATURE_NAMES
            }

        coefficients = feature_map("coefficients")
        means = feature_map("means")
        scales = feature_map("scales")
        if any(value <= 0 for value in scales.values()):
            raise ValueError("Logistic feature scales must be greater than zero")

        def nonnegative_integer(name: str) -> int:
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Logistic {name} must be a nonnegative integer")
            return value

        iterations = nonnegative_integer("iterations")
        training_successes = nonnegative_integer("training_successes")
        training_continuations = nonnegative_integer("training_continuations")
        if training_successes > training_continuations:
            raise ValueError(
                "Logistic training_successes exceeds training_continuations"
            )
        l2 = finite_number("l2", payload.get("l2"))
        if l2 < 0:
            raise ValueError("Logistic l2 must be nonnegative")
        return cls(
            intercept=finite_number("intercept", payload.get("intercept")),
            coefficients=coefficients,
            means=means,
            scales=scales,
            l2=l2,
            iterations=iterations,
            training_successes=training_successes,
            training_continuations=training_continuations,
        )

    @classmethod
    def fit(
        cls,
        examples: list[PrefixExample],
        *,
        l2: float = 1.0,
        iterations: int = 2000,
        learning_rate: float = 0.1,
    ) -> "LogisticPredictor":
        total = sum(example.valid_count for example in examples)
        successes = sum(example.success_count for example in examples)
        if len(examples) < 2:
            raise EstimatorUnavailable("Logistic estimator requires at least two checkpoints")
        if total == 0 or successes in {0, total}:
            raise EstimatorUnavailable(
                "Logistic estimator requires both successful and failed training outcomes"
            )
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        for name in PREFIX_FEATURE_NAMES:
            mean = sum(
                example.valid_count * example.features[name] for example in examples
            ) / total
            variance = sum(
                example.valid_count * (example.features[name] - mean) ** 2
                for example in examples
            ) / total
            means[name] = mean
            scales[name] = math.sqrt(variance) or 1.0

        coefficients = {name: 0.0 for name in PREFIX_FEATURE_NAMES}
        prevalence = successes / total
        intercept = math.log(prevalence / (1.0 - prevalence))
        for _ in range(iterations):
            intercept_gradient = 0.0
            gradients = {name: 0.0 for name in PREFIX_FEATURE_NAMES}
            for example in examples:
                standardized = {
                    name: (example.features[name] - means[name]) / scales[name]
                    for name in PREFIX_FEATURE_NAMES
                }
                score = intercept + sum(
                    coefficients[name] * standardized[name]
                    for name in PREFIX_FEATURE_NAMES
                )
                error = cls._sigmoid(score) - example.empirical_value
                weight = example.valid_count / total
                intercept_gradient += weight * error
                for name in PREFIX_FEATURE_NAMES:
                    gradients[name] += weight * error * standardized[name]
            intercept -= learning_rate * intercept_gradient
            for name in PREFIX_FEATURE_NAMES:
                coefficients[name] -= learning_rate * (
                    gradients[name] + l2 * coefficients[name] / total
                )

        return cls(
            intercept=intercept,
            coefficients=coefficients,
            means=means,
            scales=scales,
            l2=l2,
            iterations=iterations,
            training_successes=successes,
            training_continuations=total,
        )

    def predict(self, example: PrefixExample) -> float:
        return self.predict_features(example.features)

    def predict_features(self, features: dict[str, float]) -> float:
        if set(features) != set(PREFIX_FEATURE_NAMES):
            raise ValueError("Prediction features must exactly match the feature schema")
        if any(
            isinstance(features[name], bool)
            or not isinstance(features[name], (int, float))
            or not math.isfinite(float(features[name]))
            for name in PREFIX_FEATURE_NAMES
        ):
            raise ValueError("Prediction features must be finite numeric values")
        score = self.intercept + sum(
            self.coefficients[name]
            * (features[name] - self.means[name])
            / self.scales[name]
            for name in PREFIX_FEATURE_NAMES
        )
        return self._sigmoid(score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "means": self.means,
            "scales": self.scales,
            "l2": self.l2,
            "iterations": self.iterations,
            "training_successes": self.training_successes,
            "training_continuations": self.training_continuations,
        }


def _auroc(predictions: list[float], labels: list[int]) -> tuple[float | None, str | None]:
    positives = [(prediction, label) for prediction, label in zip(predictions, labels) if label == 1]
    negatives = [(prediction, label) for prediction, label in zip(predictions, labels) if label == 0]
    if not positives or not negatives:
        return None, "AUROC requires both successful and failed outcomes"
    score = 0.0
    for positive, _ in positives:
        for negative, _ in negatives:
            score += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return score / (len(positives) * len(negatives)), None


def evaluate_predictions(
    examples: list[PrefixExample], predictions: list[float], *, bins: int = 10
) -> dict[str, Any]:
    if len(examples) != len(predictions):
        raise ValueError("Prediction count does not match examples")
    labels: list[int] = []
    expanded_predictions: list[float] = []
    for example, prediction in zip(examples, predictions):
        if not 0 <= prediction <= 1:
            raise ValueError("Predictions must be in [0, 1]")
        labels.extend(example.continuation_labels)
        expanded_predictions.extend([prediction] * example.valid_count)
    if not labels:
        return {"defined": False, "reason": "No valid continuation outcomes"}

    brier = statistics.fmean(
        (prediction - label) ** 2
        for prediction, label in zip(expanded_predictions, labels)
    )
    checkpoint_mse = statistics.fmean(
        (prediction - example.empirical_value) ** 2
        for example, prediction in zip(examples, predictions)
    )
    auroc, auroc_reason = _auroc(expanded_predictions, labels)
    calibration = []
    weighted_gap = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            (prediction, label)
            for prediction, label in zip(expanded_predictions, labels)
            if lower <= prediction <= upper
            and (index == bins - 1 or prediction < upper)
        ]
        if not members:
            continue
        mean_prediction = statistics.fmean(item[0] for item in members)
        empirical_rate = statistics.fmean(item[1] for item in members)
        gap = abs(mean_prediction - empirical_rate)
        weighted_gap += len(members) * gap
        calibration.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "mean_prediction": mean_prediction,
                "empirical_rate": empirical_rate,
                "absolute_gap": gap,
            }
        )

    concordant = pair_count = 0.0
    by_group: dict[str, list[tuple[PrefixExample, float]]] = {}
    for example, prediction in zip(examples, predictions):
        by_group.setdefault(example.task_id, []).append((example, prediction))
    eligible_groups = 0
    for rows in by_group.values():
        group_pairs = 0
        for left_index, (left, left_prediction) in enumerate(rows):
            for right, right_prediction in rows[left_index + 1 :]:
                target_difference = left.empirical_value - right.empirical_value
                if target_difference == 0:
                    continue
                group_pairs += 1
                pair_count += 1
                prediction_difference = left_prediction - right_prediction
                if prediction_difference == 0:
                    concordant += 0.5
                elif prediction_difference * target_difference > 0:
                    concordant += 1.0
        eligible_groups += int(group_pairs > 0)

    return {
        "defined": True,
        "checkpoint_count": len(examples),
        "continuation_count": len(labels),
        "success_count": sum(labels),
        "failure_count": len(labels) - sum(labels),
        "brier_score": brier,
        "checkpoint_mse": checkpoint_mse,
        "auroc": auroc,
        "auroc_undefined_reason": auroc_reason,
        "calibration": {"bins": calibration, "ece": weighted_gap / len(labels)},
        "pairwise_ranking_accuracy": concordant / pair_count if pair_count else None,
        "ranking_eligible_pairs": int(pair_count),
        "ranking_eligible_task_groups": eligible_groups,
        "ranking_undefined_reason": (
            None if pair_count else "No within-task checkpoint pair has different targets"
        ),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def run_evaluation(
    dataset_dir: Path | list[Path],
    output_dir: Path,
    *,
    seed: int = 17,
    validation_fraction: float = 0.34,
    include_llm_critic: bool = False,
    critic_model: str = "deepseek/deepseek-flash",
    critic_cache: Path | None = None,
    critic_max_new_calls: int = 0,
) -> Path:
    dataset_dirs = (
        [dataset_dir] if isinstance(dataset_dir, Path) else list(dataset_dir)
    )
    if not dataset_dirs:
        raise ValueError("At least one dataset directory is required")
    dataset_dirs = [path.expanduser().resolve() for path in dataset_dirs]
    examples = [example for path in dataset_dirs for example in load_examples(path)]
    if not examples:
        raise ValueError("Dataset has no checkpoints with valid continuation outcomes")
    checkpoint_identities = {
        (example.task_id, example.checkpoint_fingerprint) for example in examples
    }
    if len(checkpoint_identities) != len(examples):
        raise ValueError("Dataset inputs contain duplicate checkpoint examples")
    dataset_values = [
        row
        for path in dataset_dirs
        for row in _read_jsonl(path / "checkpoint_values.jsonl")
    ]
    value_by_key = {_key(row): row for row in dataset_values}
    assignments = split_task_groups(
        examples, seed=seed, validation_fraction=validation_fraction
    )
    train = [example for example in examples if assignments[example.task_group] == "train"]
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    predictors: list[PrefixValuePredictor] = [ConstantPredictor.fit(train)]
    unavailable: dict[str, str] = {}
    try:
        predictors.append(LogisticPredictor.fit(train))
    except EstimatorUnavailable as exc:
        unavailable["logistic"] = str(exc)
    if include_llm_critic:
        from adaptive_rollout.critic import LLMCriticPredictor

        predictors.append(
            LLMCriticPredictor(
                model_name=critic_model,
                cache_dir=critic_cache or (output_dir / "critic-cache"),
                max_new_calls=critic_max_new_calls,
            )
        )

    prediction_rows = []
    metrics: dict[str, Any] = {}
    for predictor in predictors:
        metrics[predictor.name] = {}
        for split in ("train", "validation"):
            split_examples = [
                example
                for example in examples
                if assignments[example.task_group] == split
            ]
            split_predictions = [predictor.predict(example) for example in split_examples]
            metrics[predictor.name][split] = evaluate_predictions(
                split_examples, split_predictions
            )
            for example, prediction in zip(split_examples, split_predictions):
                value_row = value_by_key[example.key]
                prediction_rows.append(
                    {
                        "schema_version": ESTIMATOR_SCHEMA_VERSION,
                        "predictor": predictor.name,
                        "split": split,
                        "task_id": example.task_id,
                        "task_group": example.task_group,
                        "checkpoint_id": example.checkpoint_id,
                        "checkpoint_fingerprint": example.checkpoint_fingerprint,
                        "experiment_identity": example.experiment_identity,
                        "prediction": prediction,
                        "success_count": example.success_count,
                        "valid_count": example.valid_count,
                        "empirical_value": example.empirical_value,
                        "uncertainty": example.uncertainty,
                        "checkpoint_position": value_row.get("checkpoint_position"),
                        "remaining_budget": value_row.get("remaining_budget"),
                        "sampling_config": value_row.get("sampling_config"),
                    }
                )
    for name, reason in unavailable.items():
        metrics[name] = {"defined": False, "reason": reason}

    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(
        output_dir / "models.json",
        {predictor.name: predictor.to_dict() for predictor in predictors},
    )
    task_groups = sorted({example.task_group for example in examples})
    limitations = []
    if len(task_groups) == 1:
        limitations.append(
            "No independent task-level validation split is possible with one task group"
        )
    elif len(task_groups) < 5:
        limitations.append(
            "Fewer than five task groups are available; cross-task results are exploratory"
        )
    if any(example.valid_count < 3 for example in examples):
        limitations.append(
            "At least one checkpoint-budget cell has fewer than three independent outcomes"
        )
    exploratory = bool(limitations)
    success_count = sum(example.success_count for example in examples)
    continuation_count = sum(example.valid_count for example in examples)
    depths: dict[str, dict[str, int]] = {}
    budget_configs: dict[str, dict[str, Any]] = {}
    sampling_configs: dict[str, dict[str, Any]] = {}
    for row in dataset_values:
        depth = str(row.get("checkpoint_position"))
        depth_entry = depths.setdefault(
            depth, {"checkpoints": 0, "expected": 0, "valid": 0}
        )
        depth_entry["checkpoints"] += 1
        depth_entry["expected"] += int(row.get("expected_continuations") or 0)
        depth_entry["valid"] += int(row.get("valid_continuations") or 0)
        for field, target in (
            ("remaining_budget", budget_configs),
            ("sampling_config", sampling_configs),
        ):
            value = row.get(field) or {}
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
            entry = target.setdefault(
                encoded,
                {field: value, "checkpoints": 0, "expected": 0, "valid": 0},
            )
            entry["checkpoints"] += 1
            entry["expected"] += int(row.get("expected_continuations") or 0)
            entry["valid"] += int(row.get("valid_continuations") or 0)
    expected_count = sum(
        int(row.get("expected_continuations") or 0) for row in dataset_values
    )
    manifest = {
        "schema_version": ESTIMATOR_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_dir": str(dataset_dirs[0]) if len(dataset_dirs) == 1 else None,
        "dataset_dirs": [str(path) for path in dataset_dirs],
        "seed": seed,
        "validation_fraction": validation_fraction,
        "split_unit": "task_group",
        "split_assignments": assignments,
        "estimand": "P(success under recorded continuation policy and remaining budget)",
        "checkpoint_count": len(examples),
        "dataset_checkpoint_count": len(dataset_values),
        "excluded_checkpoints_without_valid_outcomes": (
            len(dataset_values) - len(examples)
        ),
        "task_count": len({example.task_id for example in examples}),
        "task_group_count": len(task_groups),
        "continuation_count": continuation_count,
        "expected_continuation_count": expected_count,
        "infrastructure_failure_count": sum(
            int(row.get("infrastructure_failures") or 0) for row in dataset_values
        ),
        "budget_truncated_continuation_count": sum(
            int(row.get("budget_truncated_continuations") or 0)
            for row in dataset_values
        ),
        "success_count": success_count,
        "failure_count": continuation_count - success_count,
        "coverage": {
            "valid_continuation_rate": (
                continuation_count / expected_count if expected_count else None
            ),
            "checkpoint_depths": depths,
            "remaining_budget_configs": list(budget_configs.values()),
            "sampling_configs": list(sampling_configs.values()),
        },
        "exploratory": exploratory,
        "limitations": limitations,
        "unavailable_predictors": unavailable,
    }
    _write_json(output_dir / "evaluation_manifest.json", manifest)
    lines = [
        "# Prefix Value Evaluation",
        "",
        f"- Task groups: {manifest['task_group_count']}",
        f"- Checkpoints: {manifest['checkpoint_count']}",
        f"- Dataset checkpoints / excluded: {manifest['dataset_checkpoint_count']} / {manifest['excluded_checkpoints_without_valid_outcomes']}",
        f"- Valid continuations: {manifest['continuation_count']}",
        f"- Expected continuations / infrastructure failures: {manifest['expected_continuation_count']} / {manifest['infrastructure_failure_count']}",
        f"- Budget-truncated valid continuations: {manifest['budget_truncated_continuation_count']}",
        f"- Successes / failures: {success_count} / {continuation_count - success_count}",
        f"- Split seed: {seed}",
        f"- Exploratory: {str(exploratory).lower()}",
        "",
        "## Baselines",
        "",
    ]
    for name, result in metrics.items():
        reported = result.get("validation", result) if isinstance(result, dict) else result
        reported_split = "validation"
        if (
            isinstance(reported, dict)
            and not reported.get("defined")
            and exploratory
            and isinstance(result, dict)
            and (result.get("train") or {}).get("defined")
        ):
            reported = result["train"]
            reported_split = "train (exploratory)"
        if isinstance(reported, dict) and reported.get("defined"):
            lines.append(
                f"- {name}: {reported_split} Brier={reported['brier_score']:.6f}, "
                f"AUROC={reported['auroc']}, "
                f"ECE={reported['calibration']['ece']:.6f}, "
                f"ranking={reported['pairwise_ranking_accuracy']}"
            )
        else:
            reason = reported.get("reason", "undefined") if isinstance(reported, dict) else "undefined"
            lines.append(f"- {name}: undefined ({reason})")
    if exploratory:
        lines.extend(
            [
                "",
                "## Limitations",
                "",
                *manifest["limitations"],
            ]
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prefix value estimators.")
    parser.add_argument("--dataset", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.34)
    parser.add_argument("--include-llm-critic", action="store_true")
    parser.add_argument("--critic-model", default="deepseek/deepseek-flash")
    parser.add_argument("--critic-cache", type=Path)
    parser.add_argument("--critic-max-new-calls", type=int, default=0)
    args = parser.parse_args()
    print(
        "Evaluation created: "
        f"{run_evaluation(args.dataset, args.out, seed=args.seed, validation_fraction=args.validation_fraction, include_llm_critic=args.include_llm_critic, critic_model=args.critic_model, critic_cache=args.critic_cache, critic_max_new_calls=args.critic_max_new_calls)}"
    )


if __name__ == "__main__":
    main()
