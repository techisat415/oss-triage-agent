import json
from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import patch

from src.agent import planning
from src.agent.loop import rejection
from src.agent.verification import Selection, Verification
from src.ingestion.live import plan_search
from src.retrieval.reranker import explanation, rerank_candidates


def candidate(title, body="", **kwargs):
    return (
        dict(
            title=title,
            body=body,
            repo_full_name="react/backend",
            primary_language="Go",
            stars=2500,
            labels=["bug"],
            maintainer_replied=False,
            created_at=datetime.now(timezone.utc),
            channels={"dense": {"score": 0.9}, "skill": {"score": 0.95}},
            profile_similarity=0.95,
            rrf_score=0.04,
        )
        | kwargs
    )


class Context(TestCase):
    def test_metadata_and_profile_cannot_substitute_for_concepts(self):
        p = plan_search("Backend issues related to concurrency", ["React", "Vercel"])
        for title in (
            "Concurrent compiler backend optimization",
            "Desktop window recovery",
            "CUDA backend graph concurrency",
            "Backend branding",
            "Cross-source read concurrency and join DB backend",
        ):
            self.assertIsNotNone(rejection(candidate(title), p), title)
        c = candidate("Race condition in background workers")
        self.assertIsNone(rejection(c, p))
        self.assertEqual(set(c["relevance"]["matches"]), {"backend", "concurrency"})
        self.assertIsNone(
            rejection(
                candidate("Concurrent compiler backend optimization"),
                plan_search("Compiler backend"),
            )
        )
        self.assertIsNotNone(
            rejection(candidate("React to concurrent requests"), plan_search("React"))
        )
        self.assertIsNotNone(
            rejection(candidate("React user state"), plan_search("React hooks"))
        )

    def test_filters(self):
        p = plan_search(
            "Beginner-friendly issues in React in large repositories", ["Redis"]
        )
        self.assertEqual(
            (p.difficulty, p.repo_size, p.domains), ("beginner", "large", ["react"])
        )
        self.assertIsNotNone(rejection(candidate("React state", stars=30000), p))
        self.assertIsNone(
            rejection(candidate("React state", stars=30000, labels=["easy"]), p)
        )
        self.assertIsNone(
            rejection(
                candidate("Unrelated title", body="Fix Python timeout"),
                plan_search("Recommend issues for me", ["Python"]),
            )
        )

    def test_actionability(self):
        tracking = candidate("React tracking issue", "Awaiting decision")
        concrete = candidate(
            "React crash",
            "Steps to reproduce: click the login button twice. Expected result: stay signed in.",
            comments=[
                dict(authorAssociation="MEMBER", body="Please add a regression test.")
            ],
        )
        p = plan_search("React")
        for c in (tracking, concrete):
            self.assertIsNone(rejection(c, p))
        self.assertIs(
            rerank_candidates([tracking, concrete], difficulty="beginner")[0], concrete
        )
        self.assertIn("maintainer guidance", concrete["actionability"]["positive"])
        self.assertIn("broad scope", explanation(tracking, []))
        self.assertNotIn("experience", explanation(concrete, []))
        self.assertAlmostEqual(
            sum(concrete["contributions"].values()), concrete["final_score"]
        )

    def test_refinement(self):
        sha = "a" * 40
        selection = Selection(
            repo_full_name="o/r",
            issue_number=1,
            clarification="parallel copy",
            previous_analysis="Which operation?",
            previous_sha=sha,
        )
        issue = dict(
            title="Performance",
            body="slow API",
            comments={"nodes": []},
            repository={"defaultBranchRef": {"target": {"oid": sha}}},
        )
        v = Verification(issue_id="i", status="verified_actionable")
        evidence = planning.parse("o/r", sha, "a.py", "def copy(): pass")[0]
        with (
            patch.object(planning, "verify", return_value=(v, issue)),
            patch.object(
                planning, "retrieve", return_value=([evidence], {}, set(), False)
            ) as retrieve,
            patch.object(
                planning, "draft", side_effect=planning.Clarify("Which operation?")
            ) as draft,
        ):
            result = planning.patch_plan(selection)
            self.assertEqual(result["status"], "needs_clarification")
            self.assertIn("parallel copy", retrieve.call_args.args[-1])
            data = json.loads(draft.call_args.args[0])
            self.assertEqual(data["issue"], "Performance\nslow API")
            self.assertEqual(data["clarification"], "parallel copy")
            self.assertEqual(data["previous_analysis"], "Which operation?")
            self.assertNotIn("parallel copy", str(data["evidence"]))
            planning.patch_plan(selection.model_copy(update={"previous_sha": "b" * 40}))
            self.assertNotIn("previous_analysis", json.loads(draft.call_args.args[0]))

    def test_close_to_limit_verifies_existing_candidates_first(self):
        from src.agent.loop import ChatRequest, recommend

        rows = [
            candidate(
                "React state",
                repo_full_name=f"o/r{i}",
                github_id=str(i),
                issue_number=i + 1,
                comment_count=0,
            )
            for i in range(12)
        ]

        def retrieve(*args, diagnostics, **kwargs):
            diagnostics.update(counts={"dense": 12})
            return rows

        def check(api, selection):
            i = selection.issue_number - 1
            c = rows[i]
            if i in (0, 2, 4, 6, 8):
                return Verification(issue_id=str(i), status="blocked"), None
            return Verification(issue_id=str(i), status="verified_actionable"), dict(
                state="OPEN",
                title=c["title"],
                body="",
                labels={"nodes": [{"name": "bug"}]},
                assignees={"nodes": []},
                comments={"totalCount": 0, "nodes": []},
                repository={"stargazerCount": 3000, "primaryLanguage": {"name": "Go"}},
                url="https://github.com/o/r",
                updatedAt=None,
            )

        with (
            patch("src.agent.loop.discover", return_value=[]) as discover,
            patch("src.agent.loop.profile", return_value=([], None)),
            patch("src.agent.loop.hybrid_search", retrieve),
            patch("src.agent.loop.verify", check),
            patch("src.agent.loop.connection"),
        ):
            d = recommend(ChatRequest(message="React"))
        self.assertEqual(len(d.recommendations), 5)
        self.assertEqual(len(d.diagnostics["verification"]), 10)
        discover.assert_called_once()
