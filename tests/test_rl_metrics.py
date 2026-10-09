from __future__ import annotations

import unittest

from adaptive_rollout.rl_metrics import compute_rl_oriented_metrics


class RLOrientedMetricsTest(unittest.TestCase):
    def test_counts_only_conditionally_shared_reward_groups(self) -> None:
        observations = [
            {
                "contrast_group_id": "root-a",
                "task_id": "task-a",
                "action": "root",
                "reward": 1.0,
            },
            {
                "contrast_group_id": "root-a",
                "task_id": "task-a",
                "action": "root",
                "reward": 0.0,
            },
            {
                "contrast_group_id": "prefix-b",
                "task_id": "task-b",
                "action": "branch",
                "reward": 1.0,
            },
            {
                "contrast_group_id": "different-prefix",
                "task_id": "task-b",
                "action": "branch",
                "reward": 0.0,
            },
        ]
        metrics = compute_rl_oriented_metrics(
            observations,
            task_ids={"task-a", "task-b"},
            incremental_model_cost_usd=0.02,
            total_model_cost_usd=0.04,
            rollout_wall_clock_seconds=12.0,
            sandbox_estimated_cost_cny=0.01,
        )
        self.assertEqual(metrics["informative_root_groups"], 1)
        self.assertEqual(metrics["informative_prefix_groups"], 0)
        self.assertEqual(metrics["success_failure_pair_count"], 1)
        self.assertEqual(metrics["mixed_reward_group_rate"], 1.0)
        self.assertEqual(metrics["pairs_per_incremental_model_usd"], 50.0)
        self.assertEqual(metrics["pairs_per_sandbox_cny"], 100.0)
        self.assertEqual(metrics["task_success_rate"], 1.0)
        self.assertEqual(metrics["trace_effective_descendant_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main()
