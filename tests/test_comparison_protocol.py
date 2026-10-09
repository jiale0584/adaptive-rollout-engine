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

    def test_trace_protocol_preserves_split_and_adds_five_matched_strategies(self) -> None:
        root = Path(__file__).resolve().parents[1]
        old = json.loads(
            (root / "configs" / "algorithm-comparison-suite.json").read_text()
        )
        trace = json.loads(
            (
                root
                / "configs"
                / "algorithm-comparison-suite-trace-v0.4.json"
            ).read_text()
        )
        self.assertEqual(trace["development_task_ids"], old["development_task_ids"])
        self.assertEqual(trace["evaluation_task_ids"], old["evaluation_task_ids"])
        self.assertEqual(len(trace["strategies"]), 5)
        self.assertEqual(trace["formal_unit_count"], 15)
        self.assertIn("trace_contrastive", trace["strategies"])
        self.assertIn("cost_aware_contrastive", trace["strategies"])
        shared = trace["shared"]
        prefix = shared["prefix_budget"]
        suffix = shared["checkpoint_action_budget"]
        root_action = shared["root_action_budget"]
        total = shared["total_budget"]
        for dimension in (
            "model_calls",
            "cost_usd",
            "wall_seconds",
            "input_tokens",
            "output_tokens",
        ):
            epsilon = 1e-12 if dimension == "cost_usd" else 0
            self.assertGreaterEqual(
                total[dimension] + epsilon,
                prefix[dimension] + 18 * suffix[dimension],
            )
            self.assertGreaterEqual(
                total[dimension] + epsilon, 18 * root_action[dimension]
            )
        self.assertIn(
            "no guaranteed deterministic sampling seed",
            trace["leakage_and_randomness"]["api_randomness_limit"],
        )

    def test_v05_uses_online_two_stage_trace_without_overwriting_v04(self) -> None:
        root = Path(__file__).resolve().parents[1]
        old = root / "configs" / "algorithm-comparison-suite-trace-v0.4.json"
        path = root / "configs" / "algorithm-comparison-suite-trace-v0.5.json"
        self.assertTrue(old.is_file())
        protocol = json.loads(path.read_text())
        self.assertEqual(protocol["supersedes"], old.name)
        self.assertEqual(len(protocol["strategies"]), 5)
        self.assertEqual(protocol["two_stage"]["root_budget"], 6)
        self.assertEqual(protocol["two_stage"]["expansion_factor"], 2)
        self.assertTrue(protocol["two_stage"]["root_barrier"])
        for name in ("trace_contrastive", "cost_aware_contrastive"):
            self.assertEqual(protocol["strategies"][name]["candidate_origin"], "root")
            self.assertEqual(protocol["strategies"][name]["trace_two_stage"], "two_stage")
        self.assertTrue(protocol["comparison_rules"]["same_tasks_model_verifier_global_budget"])
        self.assertTrue(protocol["metrics"]["report_separately"])


if __name__ == "__main__":
    unittest.main()
