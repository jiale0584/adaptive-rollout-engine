from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adaptive_rollout.controller import BudgetValueEstimate, RemainingBudget
from adaptive_rollout.dataset import DATASET_SCHEMA_VERSION
from adaptive_rollout.estimator import (
    ConstantPredictor,
    EstimatorUnavailable,
    LogisticPredictor,
)


FORMAL_EVIDENCE_ROLE = "formal_continuation"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EvidenceSource:
    path: Path
    role: str
    sha256: str | None = None


@dataclass(frozen=True)
class BudgetQuery:
    task_id: str
    checkpoint_fingerprint: str
    model: str
    sampling_config: dict[str, Any]
    budget: RemainingBudget
    checkpoint_features: dict[str, float] | None = None


class SmoothedEmpiricalBudgetEstimator:
    """Beta-smoothed checkpoint/budget estimator using formal outcomes only."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        prior_strength: float = 2.0,
        admitted_roles: tuple[str, ...] = (FORMAL_EVIDENCE_ROLE,),
        predictor: LogisticPredictor | None = None,
        predictor_version: str | None = None,
        predictor_sha256: str | None = None,
    ) -> None:
        if prior_strength <= 0:
            raise ValueError("prior_strength must be greater than zero")
        admitted = [row for row in records if row["evidence_role"] in admitted_roles]
        if not admitted:
            raise EstimatorUnavailable("No admitted formal continuation observations")
        successes = sum(int(row["value_reward"]) for row in admitted)
        self.constant = ConstantPredictor(
            probability=successes / len(admitted),
            training_successes=successes,
            training_continuations=len(admitted),
        )
        self.prior_strength = prior_strength
        # Jeffreys pseudo-counts keep degenerate pilot data away from 0/1.
        self.prior_alpha = 0.5 + self.constant.probability * prior_strength
        self.prior_beta = 0.5 + (1.0 - self.constant.probability) * prior_strength
        self.records = admitted
        self.initial_observation_count = len(admitted)
        self.predictor = predictor
        self.predictor_version = predictor_version
        self.predictor_sha256 = predictor_sha256
        self._online_observation_ids: set[str] = set()
        self.excluded_evidence_counts: dict[str, int] = {}
        for row in records:
            role = row["evidence_role"]
            if role not in admitted_roles:
                self.excluded_evidence_counts[role] = (
                    self.excluded_evidence_counts.get(role, 0) + 1
                )

    @classmethod
    def from_sources(
        cls,
        sources: Iterable[EvidenceSource],
        *,
        prior_strength: float = 2.0,
        allowed_task_ids: set[str] | None = None,
        predictor: LogisticPredictor | None = None,
        predictor_version: str | None = None,
        predictor_sha256: str | None = None,
    ) -> "SmoothedEmpiricalBudgetEstimator":
        records: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for source in sources:
            path = source.path.expanduser().resolve() / "continuations.jsonl"
            if source.sha256 is not None:
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_hash != source.sha256:
                    raise ValueError(f"Evidence hash mismatch for {path}")
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("schema_version") != DATASET_SCHEMA_VERSION:
                    raise ValueError(f"Unsupported continuation schema in {path}")
                if row.get("status") != "completed":
                    continue
                if allowed_task_ids is not None and row.get("task_id") not in allowed_task_ids:
                    raise ValueError(
                        f"Evidence task is outside the allowed development set: {row.get('task_id')}"
                    )
                reward = row.get("value_reward")
                if reward not in (0, 0.0, 1, 1.0):
                    raise ValueError("Budget estimator requires binary rewards in {0, 1}")
                identity = (
                    row.get("experiment_id"),
                    row.get("task_id"),
                    row.get("checkpoint_id"),
                    row.get("branch_id"),
                    row.get("attempt"),
                )
                if identity in seen:
                    raise ValueError(f"Duplicate continuation observation: {identity}")
                seen.add(identity)
                records.append({**row, "evidence_role": source.role})
        return cls(
            records,
            prior_strength=prior_strength,
            predictor=predictor,
            predictor_version=predictor_version,
            predictor_sha256=predictor_sha256,
        )

    def observe(
        self,
        query: BudgetQuery,
        *,
        reward: float,
        incremental_calls: int,
        incremental_cost_usd: float,
        observation_id: str,
    ) -> None:
        if reward not in (0, 0.0, 1, 1.0):
            raise ValueError("Budget estimator requires binary rewards in {0, 1}")
        if incremental_calls < 0 or incremental_cost_usd < 0:
            raise ValueError("Observed continuation usage must be nonnegative")
        if observation_id in self._online_observation_ids:
            return
        self._online_observation_ids.add(observation_id)
        self.records.append(
            {
                "evidence_role": FORMAL_EVIDENCE_ROLE,
                "evidence_origin": "online_controller_observation",
                "observation_id": observation_id,
                "task_id": query.task_id,
                "checkpoint_fingerprint": query.checkpoint_fingerprint,
                "model": query.model,
                "sampling_config": query.sampling_config,
                "budget_config": {
                    "remaining_api_calls": query.budget.model_calls,
                    "remaining_cost_usd": query.budget.cost_usd,
                    "remaining_wall_seconds": query.budget.wall_seconds,
                },
                "value_reward": reward,
                "incremental": {
                    "api_calls": incremental_calls,
                    "cost_usd": incremental_cost_usd,
                },
            }
        )

    @staticmethod
    def _policy_matches(row: dict[str, Any], query: BudgetQuery) -> bool:
        return (
            row["task_id"] == query.task_id
            and row["checkpoint_fingerprint"] == query.checkpoint_fingerprint
            and row["model"] == query.model
            and _canonical(row.get("sampling_config") or {})
            == _canonical(query.sampling_config)
        )

    @staticmethod
    def _budget_matches(row: dict[str, Any], budget: RemainingBudget) -> bool:
        configured = row.get("budget_config") or {}
        return (
            configured.get("remaining_api_calls") == budget.model_calls
            and configured.get("remaining_cost_usd") == budget.cost_usd
            and configured.get("remaining_wall_seconds") == budget.wall_seconds
        )

    def estimate(self, query: BudgetQuery) -> BudgetValueEstimate:
        checkpoint_rows = [
            row for row in self.records if self._policy_matches(row, query)
        ]
        exact = [
            row for row in checkpoint_rows if self._budget_matches(row, query.budget)
        ]
        fallback_reason = None
        prediction_model_version = None
        if exact:
            evidence = exact
            evidence_weight = 1.0
            source = (
                "exact_checkpoint_budget_with_online_observation"
                if any(
                    row.get("evidence_origin") == "online_controller_observation"
                    for row in exact
                )
                else "exact_checkpoint_budget"
            )
            direct_count = len(exact)
            borrowed_count = 0
        elif checkpoint_rows:
            evidence = checkpoint_rows
            evidence_weight = 0.25
            source = "checkpoint_other_budget_fallback"
            direct_count = 0
            borrowed_count = len(checkpoint_rows)
        else:
            evidence = []
            evidence_weight = 0.0
            source = "global_constant_cold_start"
            direct_count = borrowed_count = 0
        weighted_successes = evidence_weight * sum(
            float(row["value_reward"]) for row in evidence
        )
        weighted_count = evidence_weight * len(evidence)
        alpha = self.prior_alpha + weighted_successes
        beta = self.prior_beta + weighted_count - weighted_successes
        mean = alpha / (alpha + beta)
        variance = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1))
        margin = 1.959963984540054 * math.sqrt(variance)
        if not exact and self.predictor is not None and query.checkpoint_features is not None:
            mean = self.predictor.predict_features(query.checkpoint_features)
            margin = 1.0
            source = "logistic_checkpoint_features"
            prediction_model_version = self.predictor_version
        elif not exact:
            fallback_reason = (
                "checkpoint_features_unavailable"
                if self.predictor is not None
                else "logistic_model_not_configured"
            )

        supported_calls = sorted(
            {
                int((row.get("budget_config") or {})["remaining_api_calls"])
                for row in checkpoint_rows
                if (row.get("budget_config") or {}).get("remaining_api_calls")
                is not None
            }
        )
        costs = [float(row["incremental"]["cost_usd"]) for row in evidence]
        if costs:
            expected_cost = statistics.fmean(costs)
        else:
            per_call = [
                float(row["incremental"]["cost_usd"])
                / max(1, int(row["incremental"]["api_calls"]))
                for row in self.records
            ]
            expected_cost = statistics.fmean(per_call) * query.budget.model_calls
        return BudgetValueEstimate(
            success_probability=mean,
            sample_count=direct_count,
            expected_incremental_cost_usd=expected_cost,
            budget=query.budget,
            uncertainty_lower=max(0.0, mean - margin),
            uncertainty_upper=min(1.0, mean + margin),
            source=source,
            successes=sum(float(row["value_reward"]) for row in exact),
            borrowed_sample_count=borrowed_count,
            applicable_call_range=(supported_calls[0], supported_calls[-1])
            if supported_calls
            else None,
            prediction_model_version=prediction_model_version,
            fallback_reason=fallback_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "smoothed_empirical_budget",
            "estimand": "V(s,b) = P(success | checkpoint state s, remaining budget b)",
            "prior_strength": self.prior_strength,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "constant_baseline": self.constant.to_dict(),
            "formal_observations": self.initial_observation_count,
            "online_observations": len(self.records) - self.initial_observation_count,
            "excluded_evidence_counts": self.excluded_evidence_counts,
            "feature_predictor": (
                {
                    "type": self.predictor.name,
                    "version": self.predictor_version,
                    "sha256": self.predictor_sha256,
                    "feature_schema_version": self.predictor.to_dict()[
                        "feature_schema_version"
                    ],
                }
                if self.predictor is not None
                else None
            ),
        }
