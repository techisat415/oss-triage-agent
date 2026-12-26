import unittest
from unittest.mock import patch

from src.agent.loop import ChatRequest, recommend, rejection
from src.agent.verification import Verification
from src.ingestion.live import plan_search


class Reliability(unittest.TestCase):
    def test_focus(self):
        skills = ["Howler", "Vercel", "analytics", "React"]
        for tier in ["small", "medium", "large"]:
            plan = plan_search("Beginner issues in React.", skills, repo_size=tier)
            self.assertEqual(plan.domains, ["react"])
            self.assertEqual(plan.repo_size, tier)
            self.assertTrue(
                all("react label:" in q and "howler" not in q for q in plan.queries)
            )
        self.assertIn(
            "howler", plan_search("recommend issues for me", skills).queries[0]
        )
        self.assertTrue(
            all(
                "python" in q
                for q in plan_search(
                    "Python issues involving machine learning", skills
                ).queries
            )
        )

    def test_rejection(self):
        plan = plan_search("beginner issues in react", repo_size="medium")
        row = dict(
            title="react-router",
            body="",
            labels=["easy"],
            repo_full_name="a/b",
            primary_language="JavaScript",
            stars=2000,
            channels={"bm25": {}},
        )
        self.assertIsNone(rejection(row, plan))
        for change, reason in [
            ({"stars": 5}, "repository_size"),
            ({"labels": []}, "difficulty"),
            ({"title": "django"}, "low_relevance"),
        ]:
            self.assertEqual(rejection(row | change, plan), reason)
        self.assertEqual(
            rejection(row, plan_search("React", language="Python")), "technology"
        )
        self.assertEqual(
            rejection(row, plan_search("React", required=["django"])),
            "explicit_constraint",
        )

    @patch("src.agent.loop.profile", return_value=(["Howler"], None))
    @patch("src.agent.loop.discover", return_value=[])
    @patch("src.agent.loop.hybrid_search")
    @patch("src.agent.loop.verify")
    def test_rounds(self, verify, search, discover, profile):
        from datetime import datetime, timezone

        rows = []

        def query(q, *a, diagnostics, **kw):
            self.assertNotIn("Howler", q)
            diagnostics.update(counts={"bm25": len(rows)})
            return rows

        search.side_effect = query
        req = ChatRequest(message="Beginner issues in React")
        self.assertNotIn("verification", recommend(req).reply)
        rows.append(
            dict(
                title="React",
                body="",
                labels=[],
                repo_full_name="a/b",
                primary_language="JavaScript",
                stars=50000,
                channels={"bm25": {}},
                github_id="a",
                issue_number=5,
                rrf_score=1,
                profile_similarity=0,
                created_at=datetime.now(timezone.utc),
                maintainer_replied=False,
            )
        )
        result = recommend(req)
        self.assertEqual(
            result.diagnostics["rejections"], {"difficulty": 1, "duplicate": 1}
        )
        self.assertFalse(result.diagnostics["verification"])
        rows[0]["labels"] = ["easy"]
        verify.return_value = Verification(status="blocked", issue_id="a"), None
        result = recommend(req)
        self.assertIn("none passed live verification", result.reply)
        verify.assert_called_once()
        self.assertEqual(
            [r["sent"] for r in result.diagnostics["retrieval_rounds"]], [1, 0]
        )
