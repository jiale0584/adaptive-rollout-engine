from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

from adaptive_rollout.contrastive import (
    AllocationBudget,
    ContrastiveGroup,
    IncrementalActionCost,
    allocate_contrastive_budget,
    posterior_probability,
)


ControllerAction = Literal["continue", "branch", "root", "stop"]


@dataclass(frozen=True)
class RemainingBudget:
    model_calls: int
    cost_usd: float
    wall_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    max_output_tokens_per_call: int | None = None


@dataclass(frozen=True)
class BudgetValueEstimate:
    success_probability: float
    sample_count: int
    expected_incremental_cost_usd: float
    budget: RemainingBudget
    uncertainty_lower: float
    uncertainty_upper: float
    source: str
    successes: float = 0.0
    borrowed_sample_count: int = 0
    applicable_call_range: tuple[int, int] | None = None
    prediction_model_version: str | None = None
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ControllerCandidate:
    candidate_id: str
    task_id: str
    checkpoint_fingerprint: str
    checkpoint_features: dict[str, float]
    estimate: BudgetValueEstimate | None
    branch_count: int
    continuation_count: int
    observed_rewards: tuple[float, ...]
    action: Literal["continue", "branch", "root"]
    shared_prefix_cost_usd: float
    contrast_group_id: str = ""
    parent_node_id: str | None = None
    expected_action_cost: IncrementalActionCost | None = None
    in_flight_group_actions: int = 0
    remaining_group_capacity: int | None = None
    contrast_reference_kind: str = "terminal_factual_reward"


@dataclass(frozen=True)
class ControllerContext:
    candidates: tuple[ControllerCandidate, ...]
    remaining_budget: RemainingBudget
    action_budget: RemainingBudget
    completed_actions: int
    max_actions: int
    in_flight_actions: int = 0
    allowed_actions: tuple[ControllerAction, ...] = (
        "continue",
        "branch",
        "root",
        "stop",
    )
    verified_rewards: tuple[float, ...] = ()
    consumed_action_slots: int | None = None


def _budget_stop_reason(context: ControllerContext) -> str | None:
    used_slots = (
        context.consumed_action_slots
        if context.consumed_action_slots is not None
        else context.completed_actions + context.in_flight_actions
    )
    if used_slots >= context.max_actions:
        return "maximum action count reached"
    if (
        context.action_budget.model_calls > context.remaining_budget.model_calls
        or context.action_budget.cost_usd > context.remaining_budget.cost_usd
        or context.action_budget.wall_seconds > context.remaining_budget.wall_seconds
    ):
        return "remaining aggregate budget cannot fund another segment"
    if context.remaining_budget.input_tokens is not None and context.remaining_budget.input_tokens <= 0:
        return "aggregate input-token budget is exhausted"
    if context.remaining_budget.output_tokens is not None and context.remaining_budget.output_tokens <= 0:
        return "aggregate output-token budget is exhausted"
    if (
        context.action_budget.input_tokens is not None
        and context.remaining_budget.input_tokens is not None
        and context.action_budget.input_tokens > context.remaining_budget.input_tokens
    ):
        return "remaining aggregate input-token budget cannot fund another segment"
    if (
        context.action_budget.output_tokens is not None
        and context.remaining_budget.output_tokens is not None
        and context.action_budget.output_tokens > context.remaining_budget.output_tokens
    ):
        return "remaining aggregate output-token budget cannot fund another segment"
    return None


def _stop(reason: str, context: ControllerContext) -> ControllerDecision:
    if "stop" not in context.allowed_actions:
        raise ValueError(f"Controller must stop but stop is not allowed: {reason}")
    return ControllerDecision(
        action="stop",
        candidate_id=None,
        budget=None,
        score=None,
        reason=reason,
        estimate=None,
        inputs={
            "completed_actions": context.completed_actions,
            "in_flight_actions": context.in_flight_actions,
            "remaining_budget": asdict(context.remaining_budget),
        },
    )


@dataclass(frozen=True)
class ControllerDecision:
    action: ControllerAction
    candidate_id: str | None
    budget: RemainingBudget | None
    score: float | None
    reason: str
    estimate: BudgetValueEstimate | None
    inputs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetAwareController(Protocol):
    def decide(self, context: ControllerContext) -> ControllerDecision: ...


@dataclass
class FixedAllocationController:
    plan: list[dict[str, Any]]
    position: int = 0

    def decide(self, context: ControllerContext) -> ControllerDecision:
        if self.position >= len(self.plan) or self.position >= context.max_actions:
            return _stop("fixed allocation plan completed", context)
        budget_reason = _budget_stop_reason(context)
        if budget_reason is not None:
            return _stop(budget_reason, context)
        item = self.plan[self.position]
        candidate_id = str(item["candidate_id"])
        action = str(item.get("action", "branch"))
        if action not in {"branch", "continue", "root"}:
            raise ValueError(f"Unsupported fixed action: {action}")
        if action not in context.allowed_actions:
            raise ValueError(f"Fixed action is not allowed: {action}")
        candidate = next(
            (
                row
                for row in context.candidates
                if row.candidate_id == candidate_id and row.action == action
            ),
            None,
        )
        if candidate is None:
            return _stop(
                f"fixed plan action is unavailable: {action} for {candidate_id}",
                context,
            )
        self.position += 1
        return ControllerDecision(
            action=action,  # type: ignore[arg-type]
            candidate_id=candidate_id,
            budget=context.action_budget,
            score=None,
            reason=f"fixed plan selected {action} for {candidate_id}",
            estimate=candidate.estimate,
            inputs={"plan_position": self.position - 1},
        )


@dataclass
class AdaptiveAllocationController:
    exploration_weight: float = 0.25
    cold_start_bonus: float = 0.15
    continue_bonus: float = 0.05
    feature_weight: float = 0.05
    cost_weight: float = 0.1
    minimum_score: float = 0.0
    stop_on_success: bool = True

    def decide(self, context: ControllerContext) -> ControllerDecision:
        budget_reason = _budget_stop_reason(context)
        if budget_reason is not None:
            return _stop(budget_reason, context)
        if self.stop_on_success and any(reward > 0 for reward in context.verified_rewards):
            return _stop("a verified successful branch already exists", context)

        options: list[tuple[float, ControllerAction, ControllerCandidate, dict[str, Any]]] = []
        for candidate in context.candidates:
            if candidate.action not in context.allowed_actions:
                continue
            estimate = candidate.estimate
            if estimate is None:
                continue
            uncertainty = estimate.uncertainty_upper - estimate.uncertainty_lower
            executions = candidate.branch_count + candidate.continuation_count
            exploration = self.exploration_weight * uncertainty / math.sqrt(1 + executions)
            cold = self.cold_start_bonus if estimate.sample_count == 0 else 0.0
            readiness = min(
                1.0,
                0.5 * candidate.checkpoint_features.get("test_success_count", 0.0)
                + 0.25
                * candidate.checkpoint_features.get("git_status_line_count", 0.0)
                + 0.1
                * min(
                    1.0,
                    candidate.checkpoint_features.get("tool_call_count", 0.0) / 10.0,
                ),
            )
            feature_bonus = self.feature_weight * readiness
            denominator = max(context.action_budget.cost_usd, 1e-12)
            cost_penalty = self.cost_weight * min(
                1.0, estimate.expected_incremental_cost_usd / denominator
            )
            base = (
                estimate.success_probability
                + exploration
                + cold
                + feature_bonus
                - cost_penalty
            )
            action = candidate.action
            action_bonus = self.continue_bonus if action == "continue" else 0.0
            options.append(
                (
                    base + action_bonus,
                    action,
                    candidate,
                    {
                        "posterior_mean": estimate.success_probability,
                        "uncertainty_width": uncertainty,
                        "exploration_bonus": exploration,
                        "cold_start_bonus": cold,
                        "feature_readiness": readiness,
                        "feature_bonus": feature_bonus,
                        "continue_bonus": action_bonus,
                        "cost_penalty": cost_penalty,
                        "shared_prefix_cost_usd": candidate.shared_prefix_cost_usd,
                    },
                )
            )
        if not options:
            return _stop("no legal branch or continuation action remains", context)
        score, action, candidate, inputs = max(
            options, key=lambda item: (item[0], item[1] == "continue", item[2].candidate_id)
        )
        if score < self.minimum_score:
            return _stop(
                f"best marginal score {score:.6f} is below threshold", context
            )
        return ControllerDecision(
            action=action,
            candidate_id=candidate.candidate_id,
            budget=context.action_budget,
            score=score,
            reason=(
                f"selected {action} for {candidate.candidate_id}: posterior value plus "
                "uncertainty/cold-start exploration minus expected-cost penalty"
            ),
            estimate=candidate.estimate,
            inputs=inputs,
        )


@dataclass
class TraceContrastiveController:
    online_prior_strength: float = 2.0
    update_probability_from_observations: bool = True
    allow_continue: bool = True
    exact_enumeration_limit: int = 250_000
    cost_aware: bool = False
    bootstrap_unobserved_prefix: bool = True

    def _allocation_budget(self, context: ControllerContext) -> AllocationBudget:
        used_slots = (
            context.consumed_action_slots
            if context.consumed_action_slots is not None
            else context.completed_actions + context.in_flight_actions
        )
        remaining_actions = max(0, context.max_actions - used_slots)
        if not self.cost_aware:
            return AllocationBudget(actions=remaining_actions)
        return AllocationBudget(
            actions=remaining_actions,
            model_calls=context.remaining_budget.model_calls,
            model_cost_usd=context.remaining_budget.cost_usd,
            input_tokens=context.remaining_budget.input_tokens,
            output_tokens=context.remaining_budget.output_tokens,
            wall_seconds=context.remaining_budget.wall_seconds,
        )

    def decide(self, context: ControllerContext) -> ControllerDecision:
        budget_reason = _budget_stop_reason(context)
        if budget_reason is not None:
            return _stop(budget_reason, context)

        options: dict[str, ControllerCandidate] = {}
        groups = []
        for candidate in context.candidates:
            if candidate.action not in context.allowed_actions:
                continue
            if candidate.action == "continue" and not self.allow_continue:
                continue
            if candidate.estimate is None:
                continue
            group_id = candidate.contrast_group_id or candidate.checkpoint_fingerprint
            if group_id in options:
                # One executable option per conditional anchor. Prefer branching from
                # that anchor over a deeper continuation when both are projected.
                if options[group_id].action == "branch":
                    continue
            probability = candidate.estimate.success_probability
            if self.update_probability_from_observations:
                probability = posterior_probability(
                    probability,
                    candidate.observed_rewards,
                    prior_strength=self.online_prior_strength,
                )
            action_cost = candidate.expected_action_cost or IncrementalActionCost(
                model_calls=context.action_budget.model_calls,
                model_cost_usd=candidate.estimate.expected_incremental_cost_usd,
                input_tokens=context.action_budget.input_tokens or 0,
                output_tokens=context.action_budget.output_tokens or 0,
                sandbox_seconds=context.action_budget.wall_seconds,
                shared_prefix_cost_usd=candidate.shared_prefix_cost_usd,
            )
            options[group_id] = candidate
            groups.append(
                ContrastiveGroup(
                    group_id=group_id,
                    stage="root" if candidate.action == "root" else "prefix",
                    success_probability=probability,
                    observed_rewards=candidate.observed_rewards,
                    action_cost=action_cost,
                    pending_rollouts=candidate.in_flight_group_actions,
                    max_additional_rollouts=(
                        min(1, candidate.remaining_group_capacity)
                        if candidate.action == "continue"
                        and candidate.remaining_group_capacity is not None
                        else (
                            1
                            if candidate.action == "continue"
                            else candidate.remaining_group_capacity
                        )
                    ),
                )
            )
        if not groups:
            return _stop("no contrastive root or prefix action remains", context)

        allocation = allocate_contrastive_budget(
            tuple(groups),
            self._allocation_budget(context),
            cost_aware=self.cost_aware,
            exact_enumeration_limit=self.exact_enumeration_limit,
        )
        allocated = [
            (count, group_id, options[group_id])
            for group_id, count in allocation.counts.items()
            if count > 0
        ]
        if not allocated:
            bootstrap = [
                (group, options[group.group_id])
                for group in groups
                if group.stage == "prefix"
                and not group.observed_rewards
                and group.pending_rollouts == 0
            ]
            if self.bootstrap_unobserved_prefix and bootstrap:
                group, candidate = min(bootstrap, key=lambda item: item[0].group_id)
                if group.action_cost.model_calls <= context.remaining_budget.model_calls:
                    return ControllerDecision(
                        action=candidate.action,
                        candidate_id=candidate.candidate_id,
                        budget=context.action_budget,
                        score=0.0,
                        reason="bootstrapped one real factual outcome for an unobserved prefix",
                        estimate=candidate.estimate,
                        inputs={
                            "objective": "prefix_factual_bootstrap",
                            "contrast_group_id": group.group_id,
                            "parent_node_id": candidate.parent_node_id,
                            "observed_rewards": [],
                            "selected_incremental_action_cost": group.action_cost.to_dict(),
                            "shared_prefix_cost_treatment": "sunk_not_recounted",
                        },
                    )
            return _stop(
                "remaining budget cannot fund positive contrastive utility; all feasible groups have zero marginal utility",
                context,
            )
        if allocation.expected_utility <= 0:
            return _stop("all contrastive groups have zero marginal utility", context)
        count, group_id, candidate = max(
            allocated,
            key=lambda item: (
                item[0],
                item[2].action == "continue",
                item[1],
            ),
        )
        group = next(row for row in groups if row.group_id == group_id)
        current_utility = group.activation_utility(0)
        selected_utility = group.activation_utility(count)
        return ControllerDecision(
            action=candidate.action,
            candidate_id=candidate.candidate_id,
            budget=context.action_budget,
            score=selected_utility - current_utility,
            reason=(
                f"selected {candidate.action} for {candidate.candidate_id} to maximize "
                + ("cost-feasible " if self.cost_aware else "")
                + "expected reward contrast"
            ),
            estimate=candidate.estimate,
            inputs={
                "objective": (
                    "trace_outcome_contrast_with_incremental_cost"
                    if self.cost_aware
                    else "trace_outcome_contrast"
                ),
                "contrast_group_id": group_id,
                "parent_node_id": candidate.parent_node_id,
                "observed_rewards": list(candidate.observed_rewards),
                "contrast_reference_kind": candidate.contrast_reference_kind,
                "in_flight_group_actions": candidate.in_flight_group_actions,
                "prior_success_probability": candidate.estimate.success_probability,
                "allocation_success_probability": group.success_probability,
                "allocated_future_actions": count,
                "current_activation_utility": current_utility,
                "allocated_activation_utility": selected_utility,
                "allocation": allocation.counts,
                "allocation_expected_utility": allocation.expected_utility,
                "allocation_expected_incremental_cost": allocation.expected_incremental_cost,
                "solver": allocation.solver,
                "selected_incremental_action_cost": group.action_cost.to_dict(),
                "shared_prefix_cost_treatment": "sunk_not_recounted",
            },
        )


@dataclass
class CostAwareContrastiveController(TraceContrastiveController):
    cost_aware: bool = True
