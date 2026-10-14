from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from adaptive_rollout.budget_estimator import (
    BudgetQuery,
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.controller import RemainingBudget
from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION
from adaptive_rollout.estimator import LogisticPredictor
from adaptive_rollout.features import PREFIX_FEATURE_NAMES


def observation(
    reward: int,
    *,
    role: str = "formal_continuation",
    fingerprint: str = "checkpoint",
    calls: int = 20,
    model: str = "model",
) -> dict:
    return {
        "evidence_role": role,
        "task_id": "task",
        "checkpoint_fingerprint": fingerprint,
        "model": model,
        "sampling_config": {"temperature": 0.7},
        "budget_config": {
            "remaining_api_calls": calls,
            "remaining_cost_usd": 0.02,
            "remaining_wall_seconds": 100,
        },
        "value_reward": reward,
        "incremental": {"api_calls": calls, "cost_usd": 0.01},
    }


class BudgetEstimatorTest(unittest.TestCase):
    @staticmethod
    def predictor(probability: float = 0.8) -> LogisticPredictor:
        import math

        return LogisticPredictor(
            intercept=math.log(probability / (1 - probability)),
            coefficients={name: 0.0 for name in PREFIX_FEATURE_NAMES},
            means={name: 0.0 for name in PREFIX_FEATURE_NAMES},
            scales={name: 1.0 for name in PREFIX_FEATURE_NAMES},
            l2=1.0,
            iterations=1,
            training_successes=8,
            training_continuations=10,
        )

    def test_smooths_single_observation_and_excludes_diagnostics(self) -> None:
        estimator = SmoothedEmpiricalBudgetEstimator(
            [observation(1), observation(0, role="diagnostic_continuation")]
        )
        estimate = estimator.estimate(
            BudgetQuery(
                task_id="task",
                checkpoint_fingerprint="checkpoint",
                model="model",
                sampling_config={"temperature": 0.7},
                budget=RemainingBudget(20, 0.02, 100),
            )
        )
        self.assertEqual(estimate.sample_count, 1)
        self.assertGreater(estimate.success_probability, 0.5)
        self.assertLess(estimate.success_probability, 1.0)
        self.assertEqual(
            estimator.excluded_evidence_counts, {"diagnostic_continuation": 1}
        )

    def test_uses_explicit_cold_start_for_unknown_state(self) -> None:
        estimator = SmoothedEmpiricalBudgetEstimator([observation(0), observation(1)])
        estimate = estimator.estimate(
            BudgetQuery(
                task_id="task",
                checkpoint_fingerprint="unknown",
                model="model",
                sampling_config={"temperature": 0.7},
                budget=RemainingBudget(10, 0.01, 50),
            )
        )
        self.assertEqual(estimate.source, "global_constant_cold_start")
        self.assertEqual(estimate.sample_count, 0)
        self.assertAlmostEqual(estimate.success_probability, 0.5)
        self.assertEqual(estimate.fallback_reason, "logistic_model_not_configured")

    def test_does_not_pool_other_models(self) -> None:
        estimator = SmoothedEmpiricalBudgetEstimator(
            [observation(1, model="model-a"), observation(0, model="model-b")]
        )
        estimate = estimator.estimate(
            BudgetQuery(
                task_id="task",
                checkpoint_fingerprint="checkpoint",
                model="model-a",
                sampling_config={"temperature": 0.7},
                budget=RemainingBudget(20, 0.02, 100),
            )
        )
        self.assertEqual(estimate.sample_count, 1)
        self.assertEqual(estimate.successes, 1)

    def test_uses_features_without_exact_evidence_then_learns_observation(self) -> None:
        estimator = SmoothedEmpiricalBudgetEstimator(
            [observation(0), observation(1)],
            predictor=self.predictor(),
            predictor_version="fixture-v1",
            predictor_sha256="abc",
        )
        exact = estimator.estimate(
            BudgetQuery(
                task_id="task",
                checkpoint_fingerprint="checkpoint",
                model="model",
                sampling_config={"temperature": 0.7},
                budget=RemainingBudget(20, 0.02, 100),
                checkpoint_features={name: 0.0 for name in PREFIX_FEATURE_NAMES},
            )
        )
        self.assertEqual(exact.source, "exact_checkpoint_budget")
        self.assertNotAlmostEqual(exact.success_probability, 0.8)

        query = BudgetQuery(
            task_id="task",
            checkpoint_fingerprint="unseen",
            model="model",
            sampling_config={"temperature": 0.7},
            budget=RemainingBudget(10, 0.01, 50),
            checkpoint_features={name: 0.0 for name in PREFIX_FEATURE_NAMES},
        )
        initial = estimator.estimate(query)
        self.assertEqual(initial.source, "logistic_checkpoint_features")
        self.assertAlmostEqual(initial.success_probability, 0.8)
        self.assertEqual(initial.prediction_model_version, "fixture-v1")
        self.assertIsNone(initial.fallback_reason)

        estimator.observe(
            query,
            reward=0.0,
            incremental_calls=4,
            incremental_cost_usd=0.003,
            observation_id="run:0",
        )
        updated = estimator.estimate(query)
        self.assertEqual(
            updated.source, "exact_checkpoint_budget_with_online_observation"
        )
        self.assertEqual(updated.sample_count, 1)
        self.assertEqual(updated.successes, 0)
        self.assertAlmostEqual(updated.expected_incremental_cost_usd, 0.003)
        self.assertNotEqual(updated.success_probability, initial.success_probability)
        self.assertEqual(estimator.to_dict()["online_observations"], 1)

        estimator.observe(
            query,
            reward=0.0,
            incremental_calls=4,
            incremental_cost_usd=0.003,
            observation_id="run:0",
        )
        self.assertEqual(estimator.to_dict()["online_observations"], 1)

    def test_sources_enforce_hash_and_task_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            row = {
                **observation(1),
                "schema_version": DATASET_SCHEMA_VERSION,
                "status": "completed",
                "experiment_id": "experiment",
                "checkpoint_id": "step-0003",
                "branch_id": "branch",
                "attempt": 1,
            }
            contents = json.dumps(row) + "\n"
            (dataset / "continuations.jsonl").write_text(contents)
            digest = hashlib.sha256(contents.encode()).hexdigest()

            estimator = SmoothedEmpiricalBudgetEstimator.from_sources(
                [EvidenceSource(dataset, "formal_continuation", digest)],
                allowed_task_ids={"task"},
            )
            self.assertEqual(len(estimator.records), 1)
            with self.assertRaisesRegex(ValueError, "outside the allowed"):
                SmoothedEmpiricalBudgetEstimator.from_sources(
                    [EvidenceSource(dataset, "formal_continuation", digest)],
                    allowed_task_ids={"another-task"},
                )
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                SmoothedEmpiricalBudgetEstimator.from_sources(
                    [EvidenceSource(dataset, "formal_continuation", "0" * 64)]
                )
