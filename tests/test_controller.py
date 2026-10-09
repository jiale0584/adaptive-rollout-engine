from __future__ import annotations

import unittest

from adaptive_rollout.controller import (
    AdaptiveAllocationController,
    BudgetValueEstimate,
    CostAwareContrastiveController,
    ControllerCandidate,
    ControllerContext,
    FixedAllocationController,
    RemainingBudget,
    TraceContrastiveController,
)
from adaptive_rollout.contrastive import IncrementalActionCost


def candidate(
    *,
    action="branch",
    rewards=(),
    samples=1,
    candidate_id="candidate",
    probability=0.5,
    expected_cost=0.005,
) -> ControllerCandidate:
    budget = RemainingBudget(10, 0.01, 100)
    return ControllerCandidate(
        candidate_id=candidate_id,
        task_id="task",
        checkpoint_fingerprint="fingerprint",
        checkpoint_features={"test_success_count": 0, "git_status_line_count": 0},
        estimate=BudgetValueEstimate(
            success_probability=probability,
            sample_count=samples,
            expected_incremental_cost_usd=expected_cost,
            budget=budget,
            uncertainty_lower=0.2,
            uncertainty_upper=0.8,
            source="fixture",
        ),
        branch_count=1 if action == "continue" else 0,
        continuation_count=0,
        observed_rewards=tuple(rewards),
        action=action,
        shared_prefix_cost_usd=0.01,
        contrast_group_id=f"group-{candidate_id}",
        expected_action_cost=IncrementalActionCost(
            10, expected_cost, sandbox_seconds=100
        ),
    )


def context(row: ControllerCandidate, *, completed=0) -> ControllerContext:
    return ControllerContext(
        candidates=(row,),
        remaining_budget=RemainingBudget(20, 0.03, 1000),
        action_budget=RemainingBudget(10, 0.01, 100),
        completed_actions=completed,
        max_actions=2,
        verified_rewards=row.observed_rewards,
    )


class ControllerTest(unittest.TestCase):
    def test_adaptive_branches_then_continues_at_segment_boundaries(self) -> None:
        controller = AdaptiveAllocationController(stop_on_success=True)
        self.assertEqual(controller.decide(context(candidate())).action, "branch")
        self.assertEqual(
            controller.decide(context(candidate(action="continue", rewards=(0,)), completed=1)).action,
            "continue",
        )

    def test_adaptive_stops_after_verified_success(self) -> None:
        decision = AdaptiveAllocationController().decide(
            context(candidate(action="continue", rewards=(1,)), completed=1)
        )
        self.assertEqual(decision.action, "stop")
        self.assertIn("successful", decision.reason)

    def test_fixed_follows_predeclared_plan(self) -> None:
        controller = FixedAllocationController(
            [{"candidate_id": "candidate", "action": "branch"}]
        )
        self.assertEqual(controller.decide(context(candidate())).action, "branch")
        self.assertEqual(controller.decide(context(candidate())).action, "stop")

    def test_fixed_stops_when_remaining_budget_cannot_fund_plan(self) -> None:
        controller = FixedAllocationController(
            [{"candidate_id": "candidate", "action": "branch"}]
        )
        value = context(candidate())
        value = ControllerContext(
            **{
                **value.__dict__,
                "remaining_budget": RemainingBudget(5, 0.03, 1000),
            }
        )
        decision = controller.decide(value)
        self.assertEqual(decision.action, "stop")
        self.assertIn("aggregate budget", decision.reason)

    def test_fixed_stops_when_planned_dependency_is_unavailable(self) -> None:
        controller = FixedAllocationController(
            [{"candidate_id": "candidate", "action": "continue"}]
        )
        decision = controller.decide(context(candidate()))
        self.assertEqual(decision.action, "stop")
        self.assertIn("unavailable", decision.reason)

    def test_success_stops_after_successful_candidate_has_no_options(self) -> None:
        value = ControllerContext(
            candidates=(candidate(),),
            remaining_budget=RemainingBudget(20, 0.03, 1000),
            action_budget=RemainingBudget(10, 0.01, 100),
            completed_actions=1,
            max_actions=2,
            verified_rewards=(1.0,),
        )
        self.assertEqual(AdaptiveAllocationController().decide(value).action, "stop")

    def test_disallowed_action_is_not_selected(self) -> None:
        value = context(candidate())
        value = ControllerContext(**{**value.__dict__, "allowed_actions": ("stop",)})
        self.assertEqual(AdaptiveAllocationController().decide(value).action, "stop")

    def test_trace_contrastive_prefers_likely_reward_flip(self) -> None:
        value = ControllerContext(
            candidates=(
                candidate(
                    candidate_id="same-outcome",
                    probability=0.9,
                    rewards=(1.0,),
                ),
                candidate(
                    candidate_id="likely-flip",
                    probability=0.2,
                    rewards=(1.0,),
                ),
            ),
            remaining_budget=RemainingBudget(20, 0.03, 1000),
            action_budget=RemainingBudget(10, 0.01, 100),
            completed_actions=0,
            max_actions=1,
        )
        decision = TraceContrastiveController(
            update_probability_from_observations=False
        ).decide(value)
        self.assertEqual(decision.candidate_id, "likely-flip")
        self.assertEqual(decision.inputs["objective"], "trace_outcome_contrast")

    def test_trace_contrastive_allocates_fresh_root_as_a_group(self) -> None:
        value = ControllerContext(
            candidates=(candidate(action="root", probability=0.5),),
            remaining_budget=RemainingBudget(20, 0.03, 1000),
            action_budget=RemainingBudget(10, 0.01, 100),
            completed_actions=0,
            max_actions=2,
        )
        decision = TraceContrastiveController(
            update_probability_from_observations=False
        ).decide(value)
        self.assertEqual(decision.action, "root")
        self.assertEqual(decision.inputs["allocated_future_actions"], 2)

    def test_trace_contrastive_respects_per_root_capacity(self) -> None:
        row = candidate(action="root", probability=0.5)
        row = ControllerCandidate(
            **{**row.__dict__, "remaining_group_capacity": 1}
        )
        decision = TraceContrastiveController(
            update_probability_from_observations=False
        ).decide(
            ControllerContext(
                candidates=(row,),
                remaining_budget=RemainingBudget(20, 0.03, 1000),
                action_budget=RemainingBudget(10, 0.01, 100),
                completed_actions=0,
                max_actions=2,
            )
        )
        self.assertEqual(decision.action, "stop")

    def test_cost_aware_contrastive_rejects_unaffordable_high_utility(self) -> None:
        value = ControllerContext(
            candidates=(
                candidate(
                    candidate_id="expensive",
                    probability=0.9,
                    rewards=(0.0,),
                    expected_cost=0.02,
                ),
                candidate(
                    candidate_id="affordable",
                    probability=0.5,
                    rewards=(0.0,),
                    expected_cost=0.005,
                ),
            ),
            remaining_budget=RemainingBudget(10, 0.01, 100),
            action_budget=RemainingBudget(10, 0.01, 100),
            completed_actions=0,
            max_actions=1,
        )
        decision = CostAwareContrastiveController(
            update_probability_from_observations=False
        ).decide(value)
        self.assertEqual(decision.candidate_id, "affordable")

    def test_contrastive_counts_failed_action_slots_and_stops_zero_marginal(self) -> None:
        value = ControllerContext(
            candidates=(candidate(rewards=(0.0, 1.0)),),
            remaining_budget=RemainingBudget(10, 0.01, 100),
            action_budget=RemainingBudget(10, 0.01, 100),
            completed_actions=0,
            max_actions=1,
            consumed_action_slots=1,
        )
        decision = TraceContrastiveController().decide(value)
        self.assertEqual(decision.action, "stop")
        self.assertIn("maximum action", decision.reason)

        zero_value = ControllerContext(
            **{**value.__dict__, "max_actions": 2, "consumed_action_slots": 0}
        )
        zero_decision = TraceContrastiveController().decide(zero_value)
        self.assertEqual(zero_decision.action, "stop")
        self.assertIn("zero marginal", zero_decision.reason)
