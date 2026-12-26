import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psycopg

from src.agent.schemas import ChatRequest
from src.embeddings import dimensions, identity
from src.ingestion.sync_worker import index_nodes


def node():
    return dict(
        id="unique",
        repository=dict(
            nameWithOwner="outside/new",
            primaryLanguage={"name": "Python"},
            stargazerCount=42,
            isPrivate=False,
            isArchived=False,
        ),
        title="asyncio HTTP_429",
        body="src/main.py",
        number=7,
        labels=dict(nodes=[]),
        assignees=dict(nodes=[]),
        comments=dict(nodes=[], totalCount=0),
        timelineItems=dict(nodes=[]),
        state="OPEN",
        createdAt="2025-01-01",
        updatedAt="2025-01-02",
    )


@unittest.skipUnless(os.getenv("TRIAGE_TEST_DB"), "requires disposable database")
class Database(unittest.TestCase):
    def setUp(self):
        self.c = psycopg.connect(os.environ["DATABASE_URL"])
        self.addCleanup(self.c.close)
        self.c.execute("CREATE SCHEMA fixture; SET search_path=fixture, public")
        for f in ["init", "v2"]:
            self.c.execute(Path("db/" + f + ".sql").read_text())
        self.embed = patch("src.ingestion.sync_worker.get_embedder").start()
        self.addCleanup(patch.stopall)
        self.embed.return_value.encode_documents.return_value = np.ones(
            (1, dimensions())
        )

    def test_sync(self):
        n = node()
        index_nodes(self.c, [n, n])
        events = []
        self.assertEqual(
            index_nodes(self.c, [n], lambda stage, **counts: events.append(counts)), 0
        )
        self.assertIn({"skipped": 1}, events)
        n.update(state="CLOSED", assignees={"nodes": [{"login": "dev"}]})
        index_nodes(self.c, [n])
        self.assertEqual(
            self.c.execute("select state,assignees from issues").fetchall(),
            [("CLOSED", ["dev"])],
        )
        self.embed.return_value.encode_documents.assert_called_once()
        self.assertEqual(ChatRequest(message="test", repo_size="any").repo_size, "any")


class Discovery(unittest.TestCase):
    def test_live(self):
        from src.ingestion.live import Github, discover, plan_search

        p = plan_search("asyncio", ["redis"], repo_size="any")
        api = Github()
        with patch.object(api, "request", return_value={"search": {"nodes": [node()]}}):
            self.assertEqual(discover(api, p, 0), [node()])
            p.repo_size = "large"
            self.assertFalse(discover(api, p, 0))
        with patch.object(api, "request", side_effect=TimeoutError):
            self.assertFalse(discover(api, p, 0))
            self.assertTrue(api.errors)


class Retrieval(Database):
    def test_search(self):
        from src.retrieval.hybrid_search import fuse, hybrid_search

        n = node()
        n["body"] = "C++ C# useEffect src/main.py v1.2"
        index_nodes(self.c, [n])

        def search(q, **kw):
            return hybrid_search(
                q,
                query_vec=[1.0] * dimensions(),
                vector_version=identity(),
                conn=self.c,
                **kw,
            )

        for term in n["body"].split() + ["HTTP_429"]:
            self.assertIn("bm25", search(term, repo_size="any")[0]["channels"])
        self.assertTrue(search("asyncio"))
        self.assertFalse(search("asyncio", exclude_issue_ids=[n["id"]]))
        self.assertFalse(search("asyncio", repo_size="medium"))
        self.assertTrue(
            search("asyncio", repo_size="large", repo_full_name="outside/new")
        )
        import math

        hit = search("asyncio", repo_size="any", profile_vec=[1.0] * dimensions())[0]
        self.assertAlmostEqual(
            hit["channels"]["bm25"]["score"], math.log(4 / 3) * 3 * 2.2 / 4.2
        )
        self.assertIn("skill", hit["channels"])
        self.assertFalse(search("asyncio", repo_size="any", language="Rust"))
        self.assertFalse(
            search("asyncio", repo_size="any", exclude_repos=["outside/new"])
        )
        self.assertIn(
            "fts", search("asyncio", repo_size="small", baseline=True)[0]["channels"]
        )
        self.assertEqual(
            fuse({"a": [(1, 3)], "b": [(2, 4)]})[1][1]["rrf_score"], 1 / 61
        )


class Skills(unittest.TestCase):
    def test_select(self):
        from src.ingestion.skills import clusters, select

        repos = [
            dict(
                nameWithOwner=x,
                primaryLanguage={"name": x},
                repositoryTopics={"nodes": []},
            )
            for x in ["React", "Python"]
        ]
        with patch("src.ingestion.skills.get_embedder") as e:
            e.return_value.encode_documents.return_value = np.eye(2)
            data = dict(repositories=dict(nodes=repos), pullRequests=dict(nodes=[]))
            items = clusters(data)
            self.assertEqual(select(items, "python")[0]["vector"], [0.0, 1.0])
            self.assertEqual(len(select(clusters(data, items), "recommend")), 2)
            e.return_value.encode_documents.assert_called_once()
            self.assertFalse(select([], "backend"))


def available():
    n = node()
    r = n.pop("repository")
    n.update(locked=False, url="issue")
    n["timelineItems"]["pageInfo"] = dict(hasPreviousPage=False)
    return dict(r, issue=n, defaultBranchRef=dict(target=dict(oid="a" * 40)))


class Verify(unittest.TestCase):
    def test_blockers(self):
        from unittest.mock import Mock

        from src.agent.verification import Selection, verify

        s = Selection(repo_full_name="outside/new", issue_number=7)
        for field, val in [
            ("state", "CLOSED"),
            ("assignees", dict(nodes=[1])),
            ("body", "I'm working on this"),
            ("body", "No AI contributions"),
            (
                "timelineItems",
                dict(
                    nodes=[dict(source=dict(state="OPEN"))],
                    pageInfo=dict(hasPreviousPage=False),
                ),
            ),
            ("state", "OPEN"),
        ]:
            r = available()
            r["issue"][field] = val
            api = Mock()
            api.request.side_effect = [
                dict(repository=r),
                dict(files=dict(contributing=None)),
            ]
            self.assertEqual(
                verify(api, s)[0].status,
                "verified_actionable" if val == "OPEN" else "blocked",
            )
            self.assertEqual(verify(api, s)[0].status, "unverified")


class Code(unittest.TestCase):
    def test_languages(self):
        from src.retrieval.code import parse

        for ext, body in dict(
            py="def restore(): pass",
            js="function restore(){}",
            ts="function restore():void{}",
            go="func restore() {}",
            java="class A {void restore(){}}",
            c="void restore(){}",
            cpp="void restore(){}",
            rs="fn restore(){}",
        ).items():
            chunks = parse("o/r", "a" * 40, "a." + ext, "\n" * 500 + body)
            self.assertTrue(
                any(c.symbol == "restore" and c.start == 501 for c in chunks), ext
            )

    def test_lazy(self):
        import base64
        from unittest.mock import Mock

        from src.retrieval.code import retrieve

        api = Mock()
        paths = [f"x{i}.py" for i in range(500)] + [
            "src/cache.py",
            "tests/test_cache.py",
            "pytest.ini",
        ]

        def call(path, *a, **kw):
            if "trees" in path:
                return dict(
                    truncated=False,
                    tree=[dict(path=p, sha=p, type="blob") for p in paths],
                )
            return dict(content=base64.b64encode(b"def restore(): pass"))

        api.request.side_effect = call
        with patch("src.retrieval.code.semantic", return_value=[]):
            evidence, *_ = retrieve(api, "o/r", "a" * 40, "src/cache.py restore")
        self.assertTrue(
            {"src/cache.py", "tests/test_cache.py"} <= {e.path for e in evidence}
        )
        self.assertLess(api.request.call_count, 16)


class Grounding(unittest.TestCase):
    def test_validation(self):
        from src.agent.planning import (
            GroundedPlan,
            Selection,
            commands,
            parse,
            patch_plan,
            validate,
        )

        s = Selection(repo_full_name="outside/new", issue_number=7)
        sha = "a" * 40
        source = "def restore(): pass"
        e = parse(s.repo_full_name, sha, "a.py", source)[0].model_copy(
            update={"id": "E1"}
        )
        claim = dict(text="proposal", evidence=["E1"])
        p = GroundedPlan(
            **s.model_dump(),
            sha=sha,
            issue_summary="test",
            observed=claim,
            expected="x",
            hypothesis=claim,
            target_files=[
                dict(
                    file_path="a.py",
                    action="edit",
                    symbol="restore",
                    reason="x",
                    expected_change="x",
                    evidence=["E1"],
                )
            ],
            implementation_steps=[claim],
            existing_tests=[],
            regression_tests=[],
            risks=[],
            unresolved_questions=[],
            edge_cases=[],
        )
        ctx = [{"a.py": source}, {"a.py"}, False]
        validate(p, s, sha, [e], *ctx)
        for field, value in [
            ("file_path", "b.py"),
            ("symbol", "fake"),
            ("evidence", ["E9"]),
            ("action", "create"),
        ]:
            bad = p.model_copy(deep=True)
            setattr(bad.target_files[0], field, value)
            with self.assertRaises(ValueError):
                validate(bad, s, sha, [e], *ctx)
        for change in [dict(start=0), dict(sha="fake"), dict(snippet="other")]:
            with self.assertRaises(ValueError):
                validate(p, s, sha, [e.model_copy(update=change)], *ctx)
        self.assertIn(
            "unverified",
            commands([e.model_copy(update=dict(path="pytest.ini"))])[0]["status"],
        )
        from src.agent.verification import Verification

        r = available()
        with (
            patch(
                "src.agent.planning.verify",
                return_value=(
                    Verification(issue_id="x", status="verified_actionable"),
                    dict(r["issue"], repository=r),
                ),
            ) as verified,
            patch("src.agent.planning.retrieve", return_value=([e], *ctx)),
            patch("src.agent.planning.draft", return_value=bad) as mock,
        ):
            self.assertEqual(patch_plan(s)["status"], "insufficient_evidence")
            self.assertEqual(mock.call_count, 2)
            mock.return_value = p
            self.assertEqual(patch_plan(s)["status"], "insufficient_evidence")
            verified.return_value[1]["title"] = "restore returns no state"
            p.observed.text = "restore is empty"
            p.implementation_steps[0].text = "Return saved state from restore"
            p.target_files[0].expected_change = "Return the saved state"
            p.regression_tests = ["Assert restore returns saved state"]
            mock.side_effect = [bad, p]
            self.assertEqual(patch_plan(s)["status"], "grounded")
            mock.side_effect = None
            p.implementation_steps[0].text = "Review compatibility"
            self.assertEqual(patch_plan(s)["status"], "partially_grounded")
            for text in ("Call `invented()`", "Run npm test", "Change missing.py"):
                p.implementation_steps[0].text = text
                with self.assertRaises(ValueError):
                    validate(p, s, sha, [e], *ctx)


@unittest.skipUnless(os.getenv("TRIAGE_TEST_DB"), "requires disposable database")
class Workflow(unittest.TestCase):
    def test_current_request(self):
        from uuid import uuid4

        from fastapi.testclient import TestClient

        from src.agent.verification import CHECK
        from src.api.main import app
        from src.config import settings
        from src.ingestion.live import SEARCH

        schema = "test_" + uuid4().hex
        url = os.environ["DATABASE_URL"]
        with psycopg.connect(url) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                "CREATE SCHEMA " + schema + "; SET search_path=" + schema + ",public"
            )
            conn.execute(Path("db/init.sql").read_text())
        mode = ["live"]

        def request(api, path, params=None, query=None, ttl=0):
            if query == SEARCH:
                if mode[0] == "offline":
                    raise TimeoutError()
                return dict(
                    search=dict(
                        nodes=[node(), node()], pageInfo=dict(hasNextPage=False)
                    )
                )
            if query == CHECK:
                return dict(repository=available())
            if query:
                return dict(search=dict(nodes=[]))
            return dict(files=dict(contributing=None))

        with (
            patch("src.ingestion.profile_ingestor.redis_client.get", return_value=None),
            patch.object(
                settings,
                "database_url",
                url + "?options=-csearch_path%3D" + schema + ",public",
            ),
            patch("src.ingestion.live.Github.request", request),
            patch("src.ingestion.sync_worker.get_embedder") as e,
            patch(
                "src.retrieval.hybrid_search.embed_query",
                return_value=[1.0] * dimensions(),
            ),
        ):
            e.return_value.encode_documents.return_value = np.ones((1, dimensions()))
            client = TestClient(app)
            for current in ["live", "both", "offline"]:
                mode[0] = current
                data = client.post(
                    "/chat", json=dict(message="asyncio", repo_size="any")
                ).json()
                self.assertEqual(len(data["recommendations"]), 1, data)
                self.assertEqual(data["diagnostics"]["rounds"], 1)
                self.assertEqual(data["diagnostics"]["unique"], 1)
                self.assertEqual(
                    bool(data["diagnostics"]["api_errors"]), current == "offline"
                )
                self.assertEqual(
                    len(data["recommendations"][0]["provenance"]),
                    2 if current == "both" else 1,
                )
            e.return_value.encode_documents.assert_called_once()


class Rank(unittest.TestCase):
    def test_comments_and_diversity(self):
        from datetime import datetime, timezone

        from src.retrieval.reranker import rerank_candidates

        c = dict(
            rrf_score=1,
            profile_similarity=0.3,
            repo_full_name="o/r",
            labels=[],
            body="test steps",
            maintainer_replied=True,
            created_at=datetime.now(timezone.utc),
        )
        other = dict(c, comment_count=100)
        self.assertEqual(len(rerank_candidates([c, other])), 1)
        self.assertEqual(c["final_score"], other["final_score"])
        self.assertEqual(len(c["dimensions"]), 7)


class ModelDraft(unittest.TestCase):
    def test_target_resolution(self):
        import json

        from src.agent.planning import draft

        claim = dict(text="proposal", evidence=["E1"])
        data = dict(
            repo_full_name="o/r",
            issue_number=1,
            sha="a" * 40,
            issue_summary="test",
            observed=claim,
            expected="x",
            hypothesis=claim,
            target_files=[
                dict(
                    new_path="",
                    action="edit",
                    reason="x",
                    expected_change="x",
                    evidence=["E1"],
                )
            ],
            implementation_steps=[claim],
            existing_tests=[],
            regression_tests=[],
            risks=[],
            unresolved_questions=[],
            edge_cases=[],
        )
        with (
            patch("src.agent.planning.get_gemini_client"),
            patch("src.agent.planning.generate_with_fallback") as model,
        ):
            model.return_value.text = json.dumps(data)
            result = draft(
                json.dumps(
                    dict(
                        evidence=[dict(id="E1", path="src/a.py", symbol="restore")],
                        test_ids=[],
                    )
                )
            )
            self.assertEqual(result.target_files[0].symbol, "restore")

    def test_policy(self):
        import base64
        from unittest.mock import Mock

        from src.agent.verification import Selection, verify

        api = Mock()
        guide = dict(
            url="https://api.github.com/repos/o/r/contents/CONTRIBUTING.md",
            html_url="guide",
        )
        api.request.side_effect = [
            dict(repository=available()),
            dict(files=dict(contributing=guide)),
            dict(content=base64.b64encode(b"No AI contributions.")),
        ]
        self.assertEqual(
            verify(api, Selection(repo_full_name="outside/new", issue_number=7))[
                0
            ].status,
            "blocked",
        )


class Constraints(unittest.TestCase):
    def test_size_and_technology(self):
        from src.agent.loop import eligible
        from src.ingestion.live import fits, plan_search

        self.assertTrue(
            fits(1500, "medium") and not fits(1500, "small") and fits(0, "any")
        )
        plan = plan_search("asyncio", required=["Python"], excluded=["C++"])
        row = dict(
            title="asyncio",
            body="C++",
            primary_language="Python",
            labels=[],
            repo_full_name="o/r",
            stars=5,
            channels={"bm25": {}},
        )
        self.assertFalse(eligible(row, plan))
        row["body"] = "Python"
        self.assertTrue(eligible(row, plan))

    def test_cached_search(self):
        from unittest.mock import Mock

        from src.ingestion.live import SEARCH, Github

        response = Mock(status_code=200, headers={})
        response.json.return_value = dict(data=dict(search=dict(nodes=[node()])))
        with patch(
            "src.ingestion.live.client.request", return_value=response
        ) as request:
            api = Github()
            for _ in range(2):
                api.request("graphql", dict(q="cache test"), SEARCH, 10)
            self.assertEqual(request.call_count, 1)
            self.assertIn("unique", api.cached_ids)


@unittest.skipUnless(os.getenv("TRIAGE_TEST_DB"), "requires disposable database")
class Cursor(unittest.TestCase):
    def test_resume(self):
        from uuid import uuid4

        from src.config import settings
        from src.ingestion.sync_worker import sync_repo

        schema = "sync_" + uuid4().hex
        url = os.environ["DATABASE_URL"]
        with psycopg.connect(url) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(
                "CREATE SCHEMA " + schema + "; SET search_path=" + schema + ",public"
            )
            c.execute(Path("db/init.sql").read_text())
        with (
            patch.object(
                settings,
                "database_url",
                url + "?options=-csearch_path%3D" + schema + ",public",
            ),
            patch("src.ingestion.live.client.request") as post,
        ):
            for more in [True, False, False]:
                post.return_value.status_code = 200
                post.return_value.headers = {}
                post.return_value.json.return_value = dict(
                    data=dict(
                        repository=dict(
                            issues=dict(
                                nodes=[],
                                pageInfo=dict(hasNextPage=more, endCursor="next"),
                            )
                        )
                    )
                )
                sync_repo("o", "r", 1)
            args = [x.kwargs["json"]["variables"] for x in post.call_args_list]
            self.assertEqual([x["cursor"] for x in args], [None, "next", None])
            self.assertTrue(args[-1]["since"])


class TierDiscovery(unittest.TestCase):
    def test_any(self):
        from src.ingestion.discovery import discover_and_register_repos

        with (
            patch("src.ingestion.discovery.httpx.Client") as client,
            patch("src.ingestion.discovery.psycopg.connect"),
        ):
            post = client.return_value.__enter__.return_value.post
            post.return_value.json.return_value = {"data": {"search": {"nodes": []}}}
            discover_and_register_repos(["Python"], tiers=["any"])
            self.assertEqual(post.call_count, 3)


class DiscoveryFilters(unittest.TestCase):
    def test_independent_filters(self):
        from src.agent.loop import eligible
        from src.ingestion.live import plan_search

        self.assertEqual(ChatRequest(message="issues").top_k, 5)
        self.assertEqual(ChatRequest(message="issues").repo_size, "any")
        row = dict(
            title="parser",
            body="",
            labels=["easy"],
            primary_language="Go",
            repo_full_name="o/r",
            channels={"bm25": {}},
        )
        for size, stars in [("small", 50), ("medium", 2000), ("large", 50000)]:
            row["stars"] = stars
            self.assertTrue(
                eligible(
                    row, plan_search("parser", difficulty="beginner", repo_size=size)
                )
            )
            self.assertFalse(
                eligible(row, plan_search("parser", difficulty="advanced"))
            )
        self.assertFalse(eligible(row, plan_search("parser", repo_size="small")))
        self.assertTrue(
            eligible(row, plan_search("parser", repo="o/r", repo_size="small"))
        )
        row["labels"] = []
        self.assertFalse(eligible(row, plan_search("parser", difficulty="beginner")))
