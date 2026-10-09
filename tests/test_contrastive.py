from __future__ import annotations

import unittest

from adaptive_rollout.contrastive import (
    AllocationBudget,
    ContrastiveGroup,
    IncrementalActionCost,
    allocate_contrastive_budget,
    allocate_trace_two_stage,
    posterior_probability,
    prefix_outcome_flip_utility,
    root_mixed_outcome_utility,
)


def group(
    group_id: str,
    probability: float,
    rewards: tuple[float, ...] = (),
    *,
    stage: str = "prefix",
    cost: float = 0.01,
) -> ContrastiveGroup:
    return ContrastiveGroup(
        group_id=group_id,
        stage=stage,  # type: ignore[arg-type]
        success_probability=probability,
        observed_rewards=rewards,
        action_cost=IncrementalActionCost(10, cost, sandbox_seconds=100),
    )


class ContrastiveUtilityTest(unittest.TestCase):
    def test_trace_root_utility_boundaries(self) -> None:
        self.assertEqual(root_mixed_outcome_utility(0.5, 0), 0.0)
        self.assertEqual(root_mixed_outcome_utility(0.5, 1), 0.0)
        self.assertEqual(root_mixed_outcome_utility(0.0, 8), 0.0)
        self.assertEqual(root_mixed_outcome_utility(1.0, 8), 0.0)
        self.assertAlmostEqual(root_mixed_outcome_utility(0.5, 2), 0.5)

    def test_trace_prefix_flip_utility_boundaries(self) -> None:
        self.assertEqual(prefix_outcome_flip_utility(0.9, 1, 0), 0.0)
        self.assertAlmostEqual(prefix_outcome_flip_utility(0.9, 1, 1), 0.1)
        self.assertAlmostEqual(prefix_outcome_flip_utility(0.9, 0, 1), 0.9)
        self.assertEqual(prefix_outcome_flip_utility(1.0, 1, 3), 0.0)
        self.assertEqual(prefix_outcome_flip_utility(1.0, 0, 3), 1.0)

    def test_exact_root_allocation_prefers_mixed_outcome_probability(self) -> None:
        allocation = allocate_contrastive_budget(
            (
                group("uncertain", 0.5, stage="root"),
                group("certain", 0.01, stage="root"),
            ),
            AllocationBudget(actions=2),
        )
        self.assertEqual(allocation.counts, {"uncertain": 2})
        self.assertAlmostEqual(allocation.expected_utility, 0.5)

    def test_root_allocation_never_activates_a_single_fresh_rollout(self) -> None:
        allocation = allocate_contrastive_budget(
            (group("root", 0.5, stage="root"),),
            AllocationBudget(actions=1),
        )
        self.assertEqual(allocation.counts, {})

    def test_greedy_fallback_commits_atomic_two_root_rollouts(self) -> None:
        allocation = allocate_contrastive_budget(
            (group("root", 0.5, stage="root"),),
            AllocationBudget(actions=2),
            exact_enumeration_limit=0,
        )
        self.assertEqual(allocation.counts, {"root": 2})

    def test_observed_mixed_group_has_no_additional_contrast_value(self) -> None:
        allocation = allocate_contrastive_budget(
            (
                group("mixed", 0.5, (0.0, 1.0)),
                group("uniform", 0.5, (1.0,)),
            ),
            AllocationBudget(actions=1),
        )
        self.assertEqual(allocation.counts, {"uniform": 1})

    def test_zero_marginal_groups_do_not_consume_budget(self) -> None:
        allocation = allocate_contrastive_budget(
            (group("mixed", 0.5, (0.0, 1.0)),),
            AllocationBudget(actions=4),
        )
        self.assertEqual(allocation.counts, {})

    def test_cost_aware_allocation_respects_expected_resource_budget(self) -> None:
        allocation = allocate_contrastive_budget(
            (
                group("expensive", 0.9, (0.0,), cost=0.02),
                group("affordable", 0.5, (0.0,), cost=0.005),
            ),
            AllocationBudget(actions=1, model_calls=10, model_cost_usd=0.01),
            cost_aware=True,
        )
        self.assertEqual(allocation.counts, {"affordable": 1})

    def test_tree_backed_probability_uses_observed_rewards_only(self) -> None:
        self.assertAlmostEqual(
            posterior_probability(0.5, (1.0, 1.0), prior_strength=2.0), 0.75
        )
        self.assertEqual(posterior_probability(0.2, (), prior_strength=2.0), 0.2)

    def test_trace_two_stage_keeps_prefix_budget_local_to_active_root(self) -> None:
        roots = (
            group("root-a", 0.5, stage="root"),
            group("root-b", 0.01, stage="root"),
        )
        allocation = allocate_trace_two_stage(
            roots,
            root_budget=2,
            expansion_factor=2,
            prefix_groups_by_root={
                "root-a": (
                    group("a-prefix-1", 0.2, (1.0,)),
                    group("a-prefix-2", 0.8, (1.0,)),
                ),
                "root-b": (group("b-prefix", 0.5, (0.0,)),),
            },
        )
        self.assertEqual(allocation.root.counts, {"root-a": 2})
        self.assertEqual(
            sum(allocation.prefixes_by_root["root-a"].counts.values()), 4
        )
        self.assertNotIn("root-b", allocation.prefixes_by_root)

    def test_trace_two_stage_falls_back_to_roots_without_prefixes(self) -> None:
        allocation = allocate_trace_two_stage(
            (group("root", 0.5, stage="root"),),
            root_budget=2,
            expansion_factor=2,
            prefix_groups_by_root={},
        )
        self.assertEqual(allocation.fallback_root_rollouts, {"root": 4})

    def test_trace_two_stage_rejects_noncanonical_observation_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "fresh unobserved roots"):
            allocate_trace_two_stage(
                (group("root", 0.5, (1.0,), stage="root"),),
                root_budget=2,
                expansion_factor=1,
                prefix_groups_by_root={},
            )
        with self.assertRaisesRegex(ValueError, "exactly one factual reward"):
            allocate_trace_two_stage(
                (group("root", 0.5, stage="root"),),
                root_budget=2,
                expansion_factor=1,
                prefix_groups_by_root={
                    "root": (group("prefix", 0.5, (0.0, 1.0)),)
                },
            )


if __name__ == "__main__":
    unittest.main()
