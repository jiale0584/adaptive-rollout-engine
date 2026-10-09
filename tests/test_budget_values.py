from __future__ import annotations

import unittest

from adaptive_rollout.budget_values import aggregate_budget_values


class BudgetValuesTest(unittest.TestCase):
    def test_keeps_call_budgets_separate(self) -> None:
        base = {
            "task_id": "task",
            "checkpoint_id": "step-0003",
            "checkpoint_fingerprint": "fingerprint",
            "checkpoint_position": 3,
            "model": "model",
            "sampling_config": {"temperature": 0.7},
            "status": "completed",
            "outcome": "task_failure",
            "incremental": {
                "api_calls": 15,
                "input_tokens": 100,
                "cached_tokens": 80,
                "output_tokens": 20,
                "cost_usd": 0.01,
            },
            "timing": {"rollout_wall_seconds": 30},
        }
        values = aggregate_budget_values(
            [
                {
                    **base,
                    "experiment_id": "15-call",
                    "budget_config": {"remaining_api_calls": 15},
                    "value_reward": 0.0,
                },
                {
                    **base,
                    "experiment_id": "30-call",
                    "budget_config": {"remaining_api_calls": 30},
                    "value_reward": 1.0,
                },
            ]
        )
        self.assertEqual([value["observations"] for value in values], [1, 1])
        self.assertEqual([value["empirical_success_rate"] for value in values], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
