from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Literal


ContrastiveStage = Literal["root", "prefix"]


def _probability(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("success probability must be in [0, 1]")
    return float(value)


def root_mixed_outcome_utility(success_probability: float, rollouts: int) -> float:
    """TRACE Eq. (12): probability that fresh root rollouts have both outcomes."""
    probability = _probability(success_probability)
    if rollouts < 0:
        raise ValueError("rollouts cannot be negative")
    if rollouts < 2:
        return 0.0
    return 1.0 - probability**rollouts - (1.0 - probability) ** rollouts


def prefix_outcome_flip_utility(
    success_probability: float, factual_reward: float, continuations: int
) -> float:
    """TRACE Eq. (15): probability that a suffix flips the factual reward."""
    probability = _probability(success_probability)
    if factual_reward not in (0, 0.0, 1, 1.0):
        raise ValueError("factual_reward must be binary")
    if continuations < 0:
        raise ValueError("continuations cannot be negative")
    same_outcome_probability = (
        probability if factual_reward == 1 else 1.0 - probability
    )
    return 1.0 - same_outcome_probability**continuations


@dataclass(frozen=True)
class IncrementalActionCost:
    model_calls: int
    model_cost_usd: float
    input_tokens: int = 0
    output_tokens: int = 0
    checkpoint_creation_seconds: float = 0.0
    checkpoint_restore_seconds: float = 0.0
    sandbox_seconds: float = 0.0
    verifier_regrade_seconds: float = 0.0
    shared_prefix_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.model_calls < 0:
            raise ValueError("model_calls cannot be negative")
        for field_name, value in asdict(self).items():
            if field_name != "model_calls" and float(value) < 0:
                raise ValueError(f"{field_name} cannot be negative")

    @property
    def wall_seconds(self) -> float:
        return (
            self.checkpoint_creation_seconds
            + self.checkpoint_restore_seconds
            + self.sandbox_seconds
            + self.verifier_regrade_seconds
        )

    def to_dict(self) -> dict[str, float | int]:
        return {**asdict(self), "wall_seconds": self.wall_seconds}


@dataclass(frozen=True)
class ContrastiveGroup:
    group_id: str
    stage: ContrastiveStage
    success_probability: float
    observed_rewards: tuple[float, ...]
    action_cost: IncrementalActionCost
    pending_rollouts: int = 0
    max_additional_rollouts: int | None = None

    def __post_init__(self) -> None:
        _probability(self.success_probability)
        if any(reward not in (0, 0.0, 1, 1.0) for reward in self.observed_rewards):
            raise ValueError("contrastive rewards must be binary")
        if self.pending_rollouts < 0:
            raise ValueError("pending_rollouts cannot be negative")
        if self.max_additional_rollouts is not None and self.max_additional_rollouts < 0:
            raise ValueError("max_additional_rollouts cannot be negative")

    @property
    def is_mixed(self) -> bool:
        return 0.0 in self.observed_rewards and 1.0 in self.observed_rewards

    def activation_utility(self, additional_rollouts: int) -> float:
        if additional_rollouts < 0:
            raise ValueError("additional_rollouts cannot be negative")
        total_future = self.pending_rollouts + additional_rollouts
        if self.is_mixed:
            return 1.0
        if self.observed_rewards:
            return prefix_outcome_flip_utility(
                self.success_probability,
                self.observed_rewards[0],
                total_future,
            )
        if self.stage == "root":
            return root_mixed_outcome_utility(
                self.success_probability, total_future
            )
        # Coding-agent checkpoints may not have a free factual suffix. Bootstrapping
        # one observed branch is therefore treated as a fresh local group.
        return root_mixed_outcome_utility(
            self.success_probability, total_future
        )

    def incremental_utility(self, additional_rollouts: int) -> float:
        return self.activation_utility(additional_rollouts) - self.activation_utility(0)


@dataclass(frozen=True)
class AllocationBudget:
    actions: int
    model_calls: int | None = None
    model_cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    wall_seconds: float | None = None


@dataclass(frozen=True)
class ContrastiveAllocation:
    counts: dict[str, int]
    expected_utility: float
    expected_incremental_cost: dict[str, float | int]
    solver: str


@dataclass(frozen=True)
class TraceTwoStageAllocation:
    root: ContrastiveAllocation
    prefixes_by_root: dict[str, ContrastiveAllocation]
    fallback_root_rollouts: dict[str, int]


def _allocation_cost(
    groups: tuple[ContrastiveGroup, ...], counts: tuple[int, ...]
) -> dict[str, float | int]:
    return {
        "actions": sum(counts),
        "model_calls": sum(
            count * group.action_cost.model_calls
            for group, count in zip(groups, counts)
        ),
        "model_cost_usd": sum(
            count * group.action_cost.model_cost_usd
            for group, count in zip(groups, counts)
        ),
        "input_tokens": sum(
            count * group.action_cost.input_tokens
            for group, count in zip(groups, counts)
        ),
        "output_tokens": sum(
            count * group.action_cost.output_tokens
            for group, count in zip(groups, counts)
        ),
        "wall_seconds": sum(
            count * group.action_cost.wall_seconds
            for group, count in zip(groups, counts)
        ),
    }


def _fits(cost: dict[str, float | int], budget: AllocationBudget) -> bool:
    for cost_name, budget_name in (
        ("actions", "actions"),
        ("model_calls", "model_calls"),
        ("model_cost_usd", "model_cost_usd"),
        ("input_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"),
        ("wall_seconds", "wall_seconds"),
    ):
        limit = getattr(budget, budget_name)
        if limit is not None and float(cost[cost_name]) > float(limit) + 1e-12:
            return False
    return True


def allocate_contrastive_budget(
    groups: tuple[ContrastiveGroup, ...],
    budget: AllocationBudget,
    *,
    cost_aware: bool = False,
    exact_enumeration_limit: int = 250_000,
    require_full_budget: bool = False,
) -> ContrastiveAllocation:
    """Exactly enumerate small integer allocations, then use marginal greedy fallback."""
    if budget.actions < 0:
        raise ValueError("action budget cannot be negative")
    if not groups or budget.actions == 0:
        return ContrastiveAllocation({}, 0.0, _allocation_cost((), ()), "exact")
    if len({group.group_id for group in groups}) != len(groups):
        raise ValueError("contrastive group IDs must be unique")

    search_size = (budget.actions + 1) ** len(groups)
    best_score: tuple[float, float, float, tuple[int, ...]] | None = None
    best_counts: tuple[int, ...] | None = None
    best_cost: dict[str, float | int] | None = None
    if search_size <= exact_enumeration_limit:
        for counts in itertools.product(range(budget.actions + 1), repeat=len(groups)):
            if sum(counts) > budget.actions:
                continue
            if require_full_budget and sum(counts) != budget.actions:
                continue
            if any(
                group.max_additional_rollouts is not None
                and count > group.max_additional_rollouts
                for group, count in zip(groups, counts)
            ):
                continue
            if any(
                group.stage == "root"
                and not group.observed_rewards
                and group.pending_rollouts == 0
                and count == 1
                for group, count in zip(groups, counts)
            ):
                continue
            cost = _allocation_cost(groups, counts)
            if cost_aware and not _fits(cost, budget):
                continue
            utility = sum(
                group.incremental_utility(count)
                for group, count in zip(groups, counts)
            )
            # Prefer higher utility, then less work/cost and a stable count vector.
            score = (
                utility,
                -float(cost["actions"]),
                -float(cost["model_cost_usd"]),
                counts,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_counts = counts
                best_cost = cost
        if best_score is None or best_counts is None or best_cost is None:
            return ContrastiveAllocation({}, 0.0, _allocation_cost((), ()), "exact")
        return ContrastiveAllocation(
            counts={
                group.group_id: count
                for group, count in zip(groups, best_counts)
                if count
            },
            expected_utility=best_score[0],
            expected_incremental_cost=best_cost,
            solver="exact_enumeration",
        )

    counts = [0] * len(groups)
    while sum(counts) < budget.actions:
        choices = []
        for index, group in enumerate(groups):
            proposal = list(counts)
            increment = (
                2
                if group.stage == "root"
                and not group.observed_rewards
                and group.pending_rollouts == 0
                and proposal[index] == 0
                else 1
            )
            proposal[index] += increment
            if (
                group.max_additional_rollouts is not None
                and proposal[index] > group.max_additional_rollouts
            ):
                continue
            if sum(proposal) > budget.actions:
                continue
            cost = _allocation_cost(groups, tuple(proposal))
            if cost_aware and not _fits(cost, budget):
                continue
            marginal = group.incremental_utility(proposal[index]) - group.incremental_utility(
                counts[index]
            )
            if marginal <= 0 and not require_full_budget:
                continue
            denominator = max(group.action_cost.model_cost_usd, 1e-12)
            score = marginal / denominator if cost_aware else marginal
            choices.append((score, -index, index))
        if not choices:
            break
        selected = max(choices)[2]
        selected_group = groups[selected]
        increment = (
            2
            if selected_group.stage == "root"
            and not selected_group.observed_rewards
            and selected_group.pending_rollouts == 0
            and counts[selected] == 0
            else 1
        )
        counts[selected] += increment
    result_counts = tuple(counts)
    return ContrastiveAllocation(
        counts={
            group.group_id: count
            for group, count in zip(groups, result_counts)
            if count
        },
        expected_utility=sum(
            group.incremental_utility(count)
            for group, count in zip(groups, result_counts)
        ),
        expected_incremental_cost=_allocation_cost(groups, result_counts),
        solver="marginal_greedy",
    )


def posterior_probability(
    prior_probability: float,
    observed_rewards: tuple[float, ...],
    *,
    prior_strength: float,
) -> float:
    """Tree-backed Beta update used by the coding-agent online extension."""
    probability = _probability(prior_probability)
    if prior_strength < 0:
        raise ValueError("prior_strength cannot be negative")
    if not observed_rewards:
        return probability
    if any(reward not in (0, 0.0, 1, 1.0) for reward in observed_rewards):
        raise ValueError("observed rewards must be binary")
    denominator = prior_strength + len(observed_rewards)
    if denominator == 0:
        return probability
    return (
        prior_strength * probability + math.fsum(observed_rewards)
    ) / denominator


def allocate_trace_two_stage(
    root_groups: tuple[ContrastiveGroup, ...],
    *,
    root_budget: int,
    expansion_factor: int,
    prefix_groups_by_root: dict[str, tuple[ContrastiveGroup, ...]],
    exact_enumeration_limit: int = 250_000,
) -> TraceTwoStageAllocation:
    """TRACE Algorithm 1 allocation: global roots, then local m_i*N prefixes."""
    if any(group.stage != "root" for group in root_groups):
        raise ValueError("root_groups must contain only root-stage groups")
    if any(group.observed_rewards or group.pending_rollouts for group in root_groups):
        raise ValueError("TRACE root allocation requires fresh unobserved roots")
    if expansion_factor < 0:
        raise ValueError("expansion_factor cannot be negative")
    root = allocate_contrastive_budget(
        root_groups,
        AllocationBudget(actions=root_budget),
        exact_enumeration_limit=exact_enumeration_limit,
        require_full_budget=True,
    )
    if sum(root.counts.values()) != root_budget:
        raise ValueError("TRACE root budget is infeasible under the no-singleton constraint")
    prefixes: dict[str, ContrastiveAllocation] = {}
    fallback_root_rollouts: dict[str, int] = {}
    for root_id, root_count in root.counts.items():
        groups = prefix_groups_by_root.get(root_id, ())
        if any(group.stage != "prefix" for group in groups):
            raise ValueError("prefix groups must contain only prefix-stage groups")
        if any(
            len(group.observed_rewards) != 1 or group.pending_rollouts
            for group in groups
        ):
            raise ValueError(
                "TRACE prefix allocation requires exactly one factual reward per prefix"
            )
        local_budget = root_count * expansion_factor
        if not groups:
            fallback_root_rollouts[root_id] = local_budget
            continue
        prefixes[root_id] = allocate_contrastive_budget(
            groups,
            AllocationBudget(actions=local_budget),
            exact_enumeration_limit=exact_enumeration_limit,
            require_full_budget=True,
        )
        if sum(prefixes[root_id].counts.values()) != local_budget:
            raise ValueError("TRACE prefix budget could not be fully allocated")
    return TraceTwoStageAllocation(
        root=root,
        prefixes_by_root=prefixes,
        fallback_root_rollouts=fallback_root_rollouts,
    )
