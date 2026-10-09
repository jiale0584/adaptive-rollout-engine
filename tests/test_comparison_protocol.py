from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from adaptive_rollout.budget_estimator import EvidenceSource, SmoothedEmpiricalBudgetEstimator


class ComparisonProtocolTest(unittest.TestCase):
    def test_frozen_protocol_has_matched_reservations_and_evidence(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = json.loads(
            (root / "configs" / "algorithm-comparison-suite.json").read_text()
        )
        shared = config["shared"]
        prefix = shared["prefix_budget"]
        action = shared["action_budget"]
        root_action = shared["root_action_budget"]
        total = shared["total_budget"]
        dimensions = (
            "model_calls",
            "cost_usd",
            "wall_seconds",
            "input_tokens",
            "output_tokens",
        )
        for dimension in dimensions:
            self.assertGreaterEqual(
                total[dimension] + (1e-12 if dimension == "cost_usd" else 0),
                prefix[dimension] + 6 * action[dimension],
            )
            self.assertGreaterEqual(total[dimension], 6 * root_action[dimension])
        for budget in (prefix, action, root_action):
            self.assertGreaterEqual(
                budget["output_tokens"],
                budget["model_calls"] * budget["max_output_tokens_per_call"],
            )

        strategies = config["strategies"]
        self.assertEqual(
            sum(strategies["fixed_branching"]["actions_per_checkpoint"].values()),
            6,
        )
        self.assertFalse(
            strategies["adaptive_allocation"]["strategy_config"]["stop_on_success"]
        )
        self.assertEqual(config["runtime_materialization"]["unit_count"], 27)

        sources = []
        for raw in config["adaptive_estimator"]["evidence_sources"]:
            path = (root / "configs" / raw["path"]).resolve()
            evidence_file = path / "continuations.jsonl"
            self.assertEqual(
                hashlib.sha256(evidence_file.read_bytes()).hexdigest(),
                raw["continuations_sha256"],
            )
            sources.append(
                EvidenceSource(
                    path, raw["role"], raw["continuations_sha256"]
                )
            )
        estimator = SmoothedEmpiricalBudgetEstimator.from_sources(
            sources,
            prior_strength=config["adaptive_estimator"]["prior_strength"],
            allowed_task_ids=set(config["development_task_ids"]),
        )
        self.assertEqual(len(estimator.records), 12)


if __name__ == "__main__":
    unittest.main()
