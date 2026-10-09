from __future__ import annotations

import unittest
import hashlib
import json
import tempfile
from pathlib import Path

from adaptive_rollout.budget_estimator import (
    BudgetQuery,
    EvidenceSource,
    SmoothedEmpiricalBudgetEstimator,
)
from adaptive_rollout.controller import RemainingBudget
from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION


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
