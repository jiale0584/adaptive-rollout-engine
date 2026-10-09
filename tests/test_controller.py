from __future__ import annotations

import unittest

from adaptive_rollout.controller import (
    AdaptiveAllocationController,
    BudgetValueEstimate,
    ControllerCandidate,
    ControllerContext,
    FixedAllocationController,
    RemainingBudget,
)


def candidate(*, action="branch", rewards=(), samples=1) -> ControllerCandidate:
    budget = RemainingBudget(10, 0.01, 100)
    return ControllerCandidate(
        candidate_id="candidate",
        task_id="task",
        checkpoint_fingerprint="fingerprint",
        checkpoint_features={"test_success_count": 0, "git_status_line_count": 0},
        estimate=BudgetValueEstimate(
            success_probability=0.5,
            sample_count=samples,
            expected_incremental_cost_usd=0.005,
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
