import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import psycopg

from src.config import settings
from src.embeddings import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    LocalEmbeddingProvider,
    Unavailable,
    dimensions,
    identity,
)
from src.retrieval.hybrid_search import hybrid_search


class Fake(EmbeddingProvider):
    def __init__(self):
        super().__init__(identity(), dimensions(), 2)
        self.calls = []

    def infer(self, texts, role):
        self.calls.append((texts, role))
        return np.ones((len(texts), self.dims))


class Providers(unittest.TestCase):
    def test_cache(self):
        m = Fake()
        x = m.encode_documents(["a", "a", "b", "c"])
        self.assertEqual(x.shape, (4, dimensions()))
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, rtol=1e-5)
        m.encode_documents(["a"])
        m.encode_query("a")
        self.assertEqual(
            m.calls, [(["a", "b"], "document"), (["c"], "document"), (["a"], "query")]
        )
        k = identity("local")
        with patch.object(settings, "embedding_max_length", 512):
            self.assertNotEqual(identity("local"), k)
        with self.assertRaises(ValueError):
            hybrid_search("test", query_vec=x[0], vector_version="wrong-same-size")

    def test_daily_and_transient(self):
        for msg, reason in [
            ("GenerateEmbeddingsRequestsPerDayPerProject", "daily_quota_exhausted"),
            ("per minute", "transient_rate_limit"),
        ]:
            m = GeminiEmbeddingProvider()
            m.client = Mock()
            err = Exception(msg)
            err.code = 429
            m.client.models.embed_content.side_effect = err
            for _ in range(2):
                with self.assertRaisesRegex(Unavailable, reason):
                    m.encode_query("x")
            m.client.models.embed_content.assert_called_once()

    def test_concurrency(self):
        m = Fake()
        started = threading.Event()
        release = threading.Event()

        def infer(texts, role):
            if not started.is_set():
                started.set()
                release.wait(2)
            return Fake.infer(m, texts, role)

        m.infer = infer
        with ThreadPoolExecutor(3) as pool:
            bg = pool.submit(m.encode_documents, ["a", "b", "c", "d"], background=True)
            self.assertTrue(started.wait(1))
            q = pool.submit(m.encode_query, "x")
            duplicate = pool.submit(m.encode_query, "x")
            for _ in range(100):
                if m.waiters == 2:
                    break
                time.sleep(0.005)
            release.set()
            bg.result()
            np.testing.assert_equal(q.result(), duplicate.result())
        self.assertEqual(
            [role for _, role in m.calls], ["document", "query", "document"]
        )

    def test_mps_fallback(self):
        m = LocalEmbeddingProvider()
        m.device = "mps"
        m.model = Mock()
        m.model.encode.side_effect = [RuntimeError("unsupported"), np.ones((1, 1024))]
        self.assertEqual(len(m.encode_query("test")), 1024)
        self.assertEqual(m.device, "cpu")
        m.model.cpu.assert_called_once()


@unittest.skipUnless(os.getenv("TRIAGE_TEST_DB"), "requires disposable pgvector")
class Migration(unittest.TestCase):
    def setUp(self):
        url = os.environ["DATABASE_URL"]
        schema = "vec_" + uuid4().hex
        with psycopg.connect(url) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(
                "CREATE SCHEMA " + schema + ";SET search_path=" + schema + ",public"
            )
            migration = Path("db/embeddings.sql").read_text()
            c.execute(Path("db/init.sql").read_text().removesuffix(migration))
            c.execute(
                "INSERT INTO repositories(owner,name,full_name) VALUES('o','r','o/r')"
            )
            c.execute("""INSERT INTO issues(github_id,repo_full_name,issue_number,title,state,embedding,content_hash,created_at,updated_at)
            SELECT x::text,'o/r',x,'asyncio','OPEN',array_fill(1::real,ARRAY[768])::vector,'legacy',now(),now() FROM generate_series(1,6)x""")
            c.execute("""INSERT INTO developer_profiles(username,skills,preferences_json,profile_embedding)
            VALUES ('dev','{Python}', '{"clusters":[{"text":"Python","id":"abc","vector":[1,0],"domain":"python","confidence":1,"technologies":["Python"],"recent":null}]}',array_fill(1::real,ARRAY[768])::vector)""")
            c.execute(migration)
            c.execute(migration)
        self.enterContext(
            patch.object(
                settings,
                "database_url",
                url + "?options=-csearch_path%3D" + schema + ",public",
            )
        )
        self.enterContext(patch.object(settings, "embedding_provider", "local"))
        self.enterContext(patch("src.ingestion.profile_ingestor.redis_client"))
        self.db = self.enterContext(
            psycopg.connect(settings.database_url, autocommit=True)
        )

    def test_resume_isolate_and_degrade(self):
        from src.ingestion.reembed import backfill
        from src.ingestion.skills import persist_profile, profile

        m = Fake()
        with (
            patch("src.ingestion.reembed.get_embedder", return_value=m),
            patch("src.ingestion.skills.get_embedder", return_value=m),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(backfill(1)["written"], 4)
            self.assertEqual(backfill()["written"], 3)
            self.assertEqual(backfill()["skipped"], 7)
            self.assertEqual(len(profile("dev", "python")[1]), 1024)
            with patch.object(settings, "embedding_revision", "f" * 40):
                self.assertIsNone(profile("dev", "python")[1])
                result = hybrid_search(
                    "asyncio",
                    repo_size="any",
                    query_vec=[1.0] * 1024,
                    vector_version=identity(),
                )
                self.assertEqual(set(result[0]["channels"]), {"bm25"})
            self.db.execute(
                "UPDATE issues SET title='different',content_hash='other' WHERE github_id='1'"
            )
            self.assertEqual(backfill()["written"], 1)
            with patch.object(
                m, "encode_documents", side_effect=Unavailable("daily_quota_exhausted")
            ):
                self.assertEqual(
                    persist_profile("dev", ["Rust"], {"summary": "new"}),
                    "daily_quota_exhausted",
                )
                self.assertEqual(profile("dev", "Rust"), (["Rust"], None))
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM issues WHERE vector_dims(embedding)=768"
            ).fetchone()[0],
            6,
        )
        self.assertEqual(
            self.db.execute(
                "SELECT vector_dims(profile_embedding),legacy_clusters->0->'vector' FROM developer_profiles"
            ).fetchone(),
            (768, [1, 0]),
        )
        diag = {}
        with patch(
            "src.retrieval.hybrid_search.embed_query",
            side_effect=Unavailable("daily_quota_exhausted"),
        ):
            rows = hybrid_search("asyncio", repo_size="any", diagnostics=diag)
            self.assertEqual(diag["mode"], "bm25_only")
            self.assertEqual(len(rows), 5)

    def test_mixed_spaces(self):
        from src.ingestion.reembed import backfill

        for provider in ("local", "gemini"):
            with patch.object(settings, "embedding_provider", provider):
                model = Fake()
                with (
                    patch("src.ingestion.reembed.get_embedder", return_value=model),
                    patch("src.ingestion.skills.get_embedder", return_value=model),
                    redirect_stdout(StringIO()),
                ):
                    backfill()
        self.assertEqual(
            self.db.execute(
                "select count(distinct model_key) from issue_vectors"
            ).fetchone()[0],
            2,
        )
        for provider in ("local", "gemini"):
            with patch.object(settings, "embedding_provider", provider):
                rows = hybrid_search(
                    "asyncio",
                    query_vec=[1.0] * dimensions(),
                    vector_version=identity(),
                    repo_size="any",
                )
                self.assertEqual(len(rows), 6)
                self.assertTrue(all("dense" in row["channels"] for row in rows))

    def test_quota_still_discovers_and_verifies(self):
        from src.agent.loop import ChatRequest, recommend
        from src.agent.verification import CHECK
        from src.ingestion.live import SEARCH
        from tests.test_v2 import available, node

        provider = GeminiEmbeddingProvider()
        provider.client = Mock()
        quota = Exception("requests per day")
        quota.code = 429
        provider.client.models.embed_content.side_effect = quota

        def request(api, path, params=None, query=None, ttl=0):
            if query == CHECK:
                return dict(repository=available())
            if query == SEARCH:
                return dict(
                    search=dict(nodes=[node()], pageInfo=dict(hasNextPage=False))
                )
            return dict(files=dict(contributing=None))

        with (
            patch.object(settings, "embedding_provider", "gemini"),
            patch("src.ingestion.live.Github.request", request),
            patch("src.retrieval.hybrid_search.get_embedder", return_value=provider),
            patch("src.ingestion.sync_worker.get_embedder", return_value=provider),
        ):
            response = recommend(
                ChatRequest(message="HTTP_429", repo_size="any", top_k=1)
            )
            self.assertEqual(response.diagnostics["degraded"], "bm25_only")
            self.assertEqual(
                response.recommendations[0].verification["status"],
                "verified_actionable",
            )
            provider.client.models.embed_content.assert_called_once()


@unittest.skipUnless(os.getenv("TRIAGE_LOCAL_MODEL"), "requires downloaded model")
class LocalHardware(unittest.TestCase):
    def test_local(self):
        from src.embeddings import get_embedder

        model = get_embedder("local")
        self.assertIs(model, get_embedder("local"))
        vectors = model.encode_documents(
            ["asyncio timeout", "handle a connection failure"]
        )
        self.assertEqual(vectors.shape, (2, 1024))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        self.assertEqual(model.device, os.environ["TRIAGE_LOCAL_MODEL"])
        if model.device == "mps":
            self.assertEqual(str(next(model.model.parameters()).dtype), "torch.float16")
