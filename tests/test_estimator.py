from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from adaptive_rollout.critic import LLMCriticPredictor
from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION
from adaptive_rollout.estimator import (
    ConstantPredictor,
    EstimatorUnavailable,
    LogisticPredictor,
    PrefixExample,
    evaluate_predictions,
    run_evaluation,
    split_task_groups,
)
from adaptive_rollout.features import (
    FEATURE_SCHEMA_VERSION,
    PREFIX_FEATURE_NAMES,
    extract_prefix_features,
)


def make_example(
    task: str,
    checkpoint: str,
    labels: tuple[int, ...],
    *,
    offset: float = 0.0,
    path: Path = Path("/unused"),
) -> PrefixExample:
    features = {name: 0.0 for name in PREFIX_FEATURE_NAMES}
    features["prefix_api_calls"] = offset
    return PrefixExample(
        task_id=task,
        task_group=task,
        checkpoint_id=checkpoint,
        checkpoint_fingerprint=f"fingerprint-{checkpoint}",
        experiment_identity="experiment",
        checkpoint_path=path,
        features=features,
        success_count=sum(labels),
        valid_count=len(labels),
        empirical_value=sum(labels) / len(labels),
        continuation_labels=labels,
        uncertainty=None,
    )


class FeatureExtractorTest(unittest.TestCase):
    def test_extracts_only_checkpoint_visible_features_and_missingness(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            state = {
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                    {
                        "role": "assistant",
                        "content": "run tests",
                        "extra": {
                            "actions": [
                                {"command": "python -m pytest", "tool_call_id": "call-1"}
                            ],
                            "response": {
                                "usage": {
                                    "prompt_tokens": 10,
                                    "completion_tokens": 2,
                                    "prompt_tokens_details": {"cached_tokens": 4},
                                }
                            },
                        },
                    },
                    {
                        "role": "tool",
                        "content": "failed",
                        "tool_call_id": "call-1",
                        "extra": {
                            "raw_output": "1 failed",
                            "returncode": 1,
                            "exception_info": "",
                        },
                    },
                ]
            }
            files = {
                "agent_state.json": json.dumps(state).encode(),
                "staged.patch": b"prefix patch",
                "unstaged.patch": b"",
                "untracked.tar.gz": b"fixture",
                "git_status.txt": b" M file.py\n",
            }
            for name, content in files.items():
                (checkpoint / name).write_bytes(content)
            manifest = {
                "checkpoint_version": 1,
                "task_id": "task",
                "run_id": "run",
                "step": 1,
                "repo": {"base_commit": "abc", "untracked_files": ["new.py"]},
                "agent": {"api_calls": 1, "cost_usd": 0.01, "message_count": 4},
                "files": {
                    name: hashlib.sha256(content).hexdigest()
                    for name, content in files.items()
                },
            }
            (checkpoint / "manifest.json").write_text(json.dumps(manifest))

            features = extract_prefix_features(
                checkpoint,
                remaining_budget={"remaining_api_calls": 3},
                sampling_config={},
            )
            self.assertEqual(set(features), set(PREFIX_FEATURE_NAMES))
            self.assertEqual(features["test_command_count"], 1)
            self.assertEqual(features["test_failure_count"], 1)
            self.assertEqual(features["tool_error_count"], 1)
            self.assertEqual(features["remaining_cost_usd_missing"], 1)
            self.assertEqual(features["remaining_api_calls_missing"], 0)
            forbidden = {"reward", "regrade", "future_patch", "resolved"}
            self.assertFalse(forbidden.intersection(features))


class EstimatorTest(unittest.TestCase):
    def test_rejects_same_checkpoint_across_experiment_identities(self) -> None:
        example = make_example("task", "step-0003", (1,))
        duplicate = replace(example, experiment_identity="another-experiment")
        with tempfile.TemporaryDirectory() as temporary, patch(
            "adaptive_rollout.estimator.load_examples",
            side_effect=[[example], [duplicate]],
        ):
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
                run_evaluation([root / "one", root / "two"], root / "out")

    def test_task_split_and_training_baselines(self) -> None:
        examples = [
            make_example("task-a", "a-1", (1, 1, 0, 0), offset=1),
            make_example("task-a", "a-2", (1, 0, 0, 0), offset=2),
            make_example("task-b", "b-1", (1, 1, 1, 0), offset=3),
            make_example("task-b", "b-2", (0, 0, 0, 0), offset=4),
        ]
        assignment = split_task_groups(examples, seed=17, validation_fraction=0.5)
        self.assertNotEqual(assignment["task-a"], assignment["task-b"])
        train = [row for row in examples if assignment[row.task_group] == "train"]
        constant = ConstantPredictor.fit(train)
        self.assertEqual(
            constant.probability,
            sum(row.success_count for row in train) / sum(row.valid_count for row in train),
        )
        logistic = LogisticPredictor.fit(examples, iterations=100)
        self.assertTrue(all(0 <= logistic.predict(row) <= 1 for row in examples))
        with self.assertRaises(EstimatorUnavailable):
            LogisticPredictor.fit(
                [
                    make_example("task-a", "only-1", (1, 1), offset=1),
                    make_example("task-a", "only-2", (1, 1), offset=2),
                ]
            )

    def test_logistic_artifact_round_trip_and_validation(self) -> None:
        examples = [
            make_example("task-a", "one", (1, 0), offset=1),
            make_example("task-b", "two", (0, 0), offset=2),
        ]
        predictor = LogisticPredictor.fit(examples, iterations=10)
        loaded = LogisticPredictor.from_dict(predictor.to_dict())
        self.assertAlmostEqual(loaded.predict(examples[0]), predictor.predict(examples[0]))

        invalid = predictor.to_dict()
        invalid["scales"] = {**invalid["scales"], "prefix_api_calls": 0.0}
        with self.assertRaisesRegex(ValueError, "scales"):
            LogisticPredictor.from_dict(invalid)

        invalid = predictor.to_dict()
        invalid["coefficients"] = {"prefix_api_calls": 1.0}
        with self.assertRaisesRegex(ValueError, "feature schema"):
            LogisticPredictor.from_dict(invalid)

    def test_metrics_and_degenerate_auroc(self) -> None:
        examples = [
            make_example("task", "one", (1, 1), offset=1),
            make_example("task", "two", (0, 0), offset=2),
        ]
        metrics = evaluate_predictions(examples, [0.75, 0.25], bins=2)
        self.assertAlmostEqual(metrics["brier_score"], 0.0625)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["pairwise_ranking_accuracy"], 1.0)
        degenerate = evaluate_predictions(
            [make_example("task", "all-success", (1, 1))], [0.8]
        )
        self.assertIsNone(degenerate["auroc"])
        self.assertIn("both", degenerate["auroc_undefined_reason"])

    def test_llm_critic_json_validation_and_cache(self) -> None:
        class FakeModel:
            calls = 0

            def query(self, messages):
                self.calls += 1
                return {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "predicted_success_probability": 0.6,
                            "confidence": 0.7,
                            "reason": "Prefix has a plausible path.",
                        }
                    ),
                    "extra": {"cost": 0.001},
                }

        model = FakeModel()
        with tempfile.TemporaryDirectory() as temporary, patch(
            "adaptive_rollout.critic.visible_prefix", return_value="PREFIX_ONLY"
        ):
            predictor = LLMCriticPredictor(
                model_name="fake",
                cache_dir=Path(temporary),
                max_new_calls=2,
                model_factory=lambda config: model,
            )
            example = make_example("task", "checkpoint", (1, 0))
            self.assertEqual(predictor.predict(example), 0.6)
            self.assertEqual(predictor.predict(example), 0.6)
            self.assertEqual(model.calls, 1)

    def test_evaluation_writes_machine_and_markdown_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = []
            values = []
            continuations = []
            labels_by_checkpoint = {
                ("task-a", "a-1"): (1, 1, 0, 0),
                ("task-a", "a-2"): (0, 0, 0, 0),
                ("task-b", "b-1"): (1, 1, 1, 0),
                ("task-b", "b-2"): (1, 0, 0, 0),
            }
            for index, ((task, checkpoint), labels) in enumerate(
                labels_by_checkpoint.items()
            ):
                fingerprint = f"fingerprint-{checkpoint}"
                experiment = f"experiment-{checkpoint}"
                numeric = {name: 0.0 for name in PREFIX_FEATURE_NAMES}
                numeric["prefix_api_calls"] = float(index + 1)
                features.append(
                    {
                        "schema_version": FEATURE_SCHEMA_VERSION,
                        "task_id": task,
                        "task_group": task,
                        "checkpoint_id": checkpoint,
                        "checkpoint_fingerprint": fingerprint,
                        "experiment_identity": experiment,
                        "checkpoint_path": "/unused",
                        "features": numeric,
                    }
                )
                values.append(
                    {
                        "schema_version": DATASET_SCHEMA_VERSION,
                        "task_id": task,
                        "task_group": task,
                        "checkpoint_id": checkpoint,
                        "checkpoint_fingerprint": fingerprint,
                        "experiment_identity": experiment,
                        "checkpoint_position": index + 1,
                        "remaining_budget": {"remaining_api_calls": 4},
                        "sampling_config": {"temperature": 0.7},
                        "expected_continuations": len(labels),
                        "valid_continuations": len(labels),
                        "uncertainty": {"method": "fixture"},
                    }
                )
                for branch, label in enumerate(labels):
                    continuations.append(
                        {
                            "schema_version": DATASET_SCHEMA_VERSION,
                            "task_id": task,
                            "checkpoint_id": checkpoint,
                            "checkpoint_fingerprint": fingerprint,
                            "experiment_identity": experiment,
                            "branch_id": f"branch-{branch:03d}",
                            "status": "completed",
                            "value_reward": label,
                        }
                    )
            for name, rows in (
                ("prefix_features.jsonl", features),
                ("checkpoint_values.jsonl", values),
                ("continuations.jsonl", continuations),
            ):
                (root / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
            output = run_evaluation(root, root / "evaluation", seed=17)
            self.assertTrue((output / "predictions.jsonl").exists())
            self.assertTrue((output / "metrics.json").exists())
            self.assertTrue((output / "models.json").exists())
            self.assertIn("Prefix Value Evaluation", (output / "summary.md").read_text())
            manifest = json.loads(
                (output / "evaluation_manifest.json").read_text()
            )
            self.assertEqual(manifest["coverage"]["valid_continuation_rate"], 1.0)
            self.assertEqual(
                set(manifest["coverage"]["checkpoint_depths"]),
                {"1", "2", "3", "4"},
            )
            prediction = json.loads(
                (output / "predictions.jsonl").read_text().splitlines()[0]
            )
            self.assertEqual(prediction["remaining_budget"]["remaining_api_calls"], 4)


if __name__ == "__main__":
    unittest.main()
