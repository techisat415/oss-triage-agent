from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ds_modeling.abstention import isotonic_risk_coverage
from ds_modeling.features import build_features, select_target, temporal_split
from ds_modeling.stats_eval import retrieval_score_report


def issue_rows(count: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "github_id": f"issue-{index}",
                "repo_full_name": f"owner/repo-{index % 2}",
                "title": "Fix parser bug",
                "body": "See src/parser.py\n```python\nraise RuntimeError()\n```",
                "labels": ["bug", "priority: high"] if index % 2 else ["good first issue"],
                "state": "OPEN",
                "has_linked_pr": index == 0,
                "comment_count": index % 4,
                "maintainer_replied": index % 3 == 0,
                "created_at": pd.Timestamp("2024-01-01", tz="UTC")
                + pd.Timedelta(days=index),
            }
            for index in range(count)
        ]
    )


class ModelingTests(unittest.TestCase):
    def test_feature_engineering_fallback_and_chronological_quantiles(self) -> None:
        rows = issue_rows()
        selection = select_target(rows)
        self.assertEqual(selection["selected_target"], "maintainer_replied")

        dataset = build_features(rows, str(selection["selected_target"]))
        splits = temporal_split(dataset)

        self.assertEqual(len(dataset.features.columns), 15)
        self.assertEqual(
            set(dataset.features.columns),
            {
                "title_chars", "body_chars", "title_words", "body_words",
                "has_code_block", "has_stack_trace", "has_url",
                "file_path_mentions_count", "label_count", "has_bug_label",
                "has_enhancement_label", "has_priority_label",
                "has_good_first_issue_label", "repo_historical_issue_count",
                "repo_historical_pr_rate",
            },
        )
        self.assertEqual(
            (len(splits.train.target), len(splits.validation.target), len(splits.test.target)),
            (70, 15, 15),
        )
        self.assertEqual(dataset.features.iloc[0]["repo_historical_issue_count"], 0)
        self.assertEqual(dataset.features.iloc[2]["repo_historical_issue_count"], 1)
        self.assertAlmostEqual(dataset.features.iloc[2]["repo_historical_pr_rate"], 3.5 / 6)
        self.assertEqual(dataset.features.iloc[0]["has_code_block"], 1)
        self.assertEqual(dataset.features.iloc[1]["has_bug_label"], 1)

    def test_retrieval_statistics_and_isotonic_risk_coverage(self) -> None:
        per_query = pd.DataFrame(
            {
                "dense_score": np.linspace(0.1, 0.8, 8),
                "bm25_score": [0, 0, 1, 1, 2, 2, 3, 3],
                "rrf_score": np.linspace(0.01, 0.08, 8),
                "dense_hit@5": [0, 0, 0, 1, 1, 1, 1, 1],
                "bm25_hit@5": [0, 0, 1, 1, 1, 1, 1, 1],
                "rrf_hit@5": [0, 0, 0, 1, 1, 1, 1, 1],
                "dense_hit@10": [0, 0, 1, 1, 1, 1, 1, 1],
                "bm25_hit@10": [0, 1, 1, 1, 1, 1, 1, 1],
                "rrf_hit@10": [0, 0, 1, 1, 1, 1, 1, 1],
            }
        )
        report = retrieval_score_report(per_query, 200, 200, 42)
        curve = isotonic_risk_coverage(
            per_query["rrf_score"][:5],
            per_query["rrf_hit@5"][:5],
            per_query["rrf_score"][5:],
            per_query["rrf_hit@5"][5:],
        )

        self.assertEqual(report["n_queries"], 8)
        self.assertIn("rrf_vs_dense_hit@5", report["paired_comparisons"])
        self.assertEqual(curve["status"], "complete")
        self.assertEqual(len(curve["risk_coverage"]["coverage"]), 3)


if __name__ == "__main__":
    unittest.main()
