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

    @patch("src.agent.loop.profile", return_value=([], None))
    @patch("src.agent.loop.index_nodes", return_value=1)
    @patch("src.agent.loop.connection")
    def test_extra_page_and_exclusion(self, connection, index, profile):
        from datetime import datetime, timezone

        from src.ingestion.live import SEARCH, Github

        calls = []

        def fetch(api, path, params, query, ttl):
            self.assertEqual(query, SEARCH)
            cursor = params["after"]
            calls.append(cursor)
            node = {
                "id": "new",
                "repository": {
                    "stargazerCount": 2000,
                    "isArchived": False,
                    "isPrivate": False,
                },
            }
            return {
                "search": {
                    "pageInfo": {
                        "hasNextPage": cursor != "two",
                        "endCursor": "one" if cursor is None else "two",
                    },
                    "nodes": [node] if cursor == "two" else [],
                }
            }

        def search(*args, diagnostics, **kwargs):
            diagnostics.update(counts={"dense": 1})
            return [
                dict(
                    github_id=key,
                    repo_full_name="o/r",
                    primary_language="Python",
                    stars=2000,
                    title="React",
                    body="",
                    labels=[],
                    channels={"dense": {"score": 0.8}},
                    rrf_score=1,
                    profile_similarity=0,
                    updated_at=datetime.now(timezone.utc),
                    created_at=datetime.now(timezone.utc),
                    issue_number=i,
                    maintainer_replied=False,
                    comment_count=0,
                )
                for i, key in enumerate(["old", "new"] if index.called else ["old"], 1)
            ]

        def check(api, s):
            self.assertEqual(s.issue_number, 2)
            return Verification(issue_id="new", status="verified_actionable"), dict(
                repository=dict(
                    stargazerCount=2000, primaryLanguage={"name": "Python"}
                ),
                title="React",
                body="",
                state="OPEN",
                labels={"nodes": []},
                assignees={"nodes": []},
                comments={"totalCount": 0, "nodes": []},
                url="https://github.com/o/r/issues/2",
                updatedAt=None,
            )

        with (
            patch.object(Github, "request", fetch),
            patch("src.agent.loop.hybrid_search", search),
            patch("src.agent.loop.verify", check),
        ):
            result = recommend(
                ChatRequest(
                    message="React", repo_full_name="o/r", exclude_issue_ids=["old"]
                )
            )
        self.assertIn("two", calls)
        self.assertEqual([r.github_id for r in result.recommendations], ["new"])
        self.assertTrue(result.diagnostics["shortfall"])
        self.assertEqual(len(result.diagnostics["verification"]), 1)
