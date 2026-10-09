from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


ControllerAction = Literal["continue", "branch", "stop"]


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


@dataclass(frozen=True)
class ControllerContext:
    checkpoint_fingerprint: str
    checkpoint_features: dict[str, float]
    remaining_budget: RemainingBudget
    value_estimates: tuple[BudgetValueEstimate, ...]
    allowed_actions: tuple[ControllerAction, ...] = ("continue", "branch", "stop")


class BudgetAwareController(Protocol):
    def decide(self, context: ControllerContext) -> ControllerAction: ...
