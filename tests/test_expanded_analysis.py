from __future__ import annotations

import xml.etree.ElementTree as ET
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.analyze_expanded_comparison import (
    _validated_trace_prefix_groups,
    cluster_bootstrap_ci,
    exact_sign_permutation_pvalue,
    holm_adjust,
    quantile_type7,
    repository_id,
    success_failure_pairs,
    write_bar_svg,
)


class ExpandedAnalysisTests(unittest.TestCase):
    def test_trace_factual_reward_must_match_referenced_root(self) -> None:
        observations = [
            {
                "action": "root",
                "decision_index": 0,
                "stage_decision_index": 3,
                "trace_stage": "root",
                "task_id": "task-a",
                "reward": 1.0,
            },
            {
                "action": "root",
                "decision_index": 8,
                "stage_decision_index": 3,
                "trace_stage": "prefix",
                "task_id": "task-a",
                "reward": 0.0,
            },
        ]
        extracted = [
            {
                "source_root_decision_index": 3,
                "root_action_id": "root-action-003",
                "task_id": "task-a",
                "factual_terminal_reward": 1.0,
                "prefix_occurrence_id": "occurrence-a",
            }
        ]
        self.assertEqual(
            _validated_trace_prefix_groups(extracted, observations),
            ({"prefix:occurrence-a": [1.0]}, {"prefix:occurrence-a": "task-a"}),
        )
        extracted[0]["factual_terminal_reward"] = 0.0
        with self.assertRaisesRegex(ValueError, "factual reward"):
            _validated_trace_prefix_groups(extracted, observations)

    def test_repository_identity_is_parsed_from_task_id(self) -> None:
        self.assertEqual(
            repository_id("instance_protonmail-webclients-0123456789abcdef0123456789abcdef01234567-v1"),
            "protonmail-webclients",
        )
        with self.assertRaisesRegex(ValueError, "Cannot parse repository identity"):
            repository_id("not-a-frozen-task-id")

    def test_pair_definition_is_successes_times_failures(self) -> None:
        self.assertEqual(success_failure_pairs([1, 0, 1, 0, 0]), 6)
        self.assertEqual(success_failure_pairs([1, 1]), 0)
        with self.assertRaisesRegex(ValueError, "binary"):
            success_failure_pairs([0, 0.5, 1])

    def test_exact_sign_permutation_pvalue_uses_cluster_level_signs(self) -> None:
        self.assertEqual(exact_sign_permutation_pvalue([]), 1.0)
        self.assertEqual(exact_sign_permutation_pvalue([0, 0]), 1.0)
        self.assertEqual(exact_sign_permutation_pvalue([1, 1, 1]), 0.25)
        self.assertEqual(exact_sign_permutation_pvalue([1, -1]), 1.0)

    def test_holm_adjustment_is_monotone_in_rank(self) -> None:
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_type7_quantile_and_cluster_bootstrap_are_deterministic(self) -> None:
        self.assertEqual(quantile_type7([0, 10, 20, 30], 0.25), 7.5)
        data = {"task-b": [3, 4, 5], "task-a": [0, 1, 2]}
        first = cluster_bootstrap_ci(data, repetitions=500, seed=20261011)
        second = cluster_bootstrap_ci(dict(reversed(list(data.items()))), repetitions=500, seed=20261011)
        self.assertEqual(first, second)
        self.assertEqual(first, (1.0, 4.0))

    def test_svg_escapes_text_and_emits_basic_chart(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "chart.svg"
            write_bar_svg(path, "A < B & C", ["x&y", "z"], [("one < two", [1, 2])], "pairs & cost")
            text = path.read_text(encoding="utf-8")
            self.assertIn("A &lt; B &amp; C", text)
            self.assertIn("x&amp;y", text)
            self.assertGreaterEqual(text.count("<rect"), 4)
            self.assertTrue(ET.parse(path).getroot().tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
