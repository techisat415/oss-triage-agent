import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
from fastapi.testclient import TestClient

from src.api.main import app
from src.ingestion import jobs
from src.ingestion.live import Github
from src.performance import Workers, stage, tracing


class Diagnostics(unittest.TestCase):
    def test_worker_stages(self):
        with tracing() as trace, Workers(1) as workers:

            def run():
                with stage("fetch"):
                    pass

            workers.submit(run).result()
            self.assertIn("fetch", trace.snapshot()["stage_ms"])

    def test_rate_limit(self):
        response = httpx.Response(
            429,
            headers={"retry-after": "60"},
            request=httpx.Request("GET", "https://api.github.com"),
        )
        with patch(
            "src.ingestion.live.client.request", return_value=response
        ) as request:
            with self.assertRaises(httpx.HTTPStatusError):
                Github().request("repos/o/r")
            request.assert_called_once()

    def test_http_deduplication(self):
        started = Event()
        release = Event()

        def send(*a, **kw):
            started.set()
            release.wait(3)
            return httpx.Response(
                200,
                json={"tree": []},
                request=httpx.Request("GET", "https://api.github.com"),
            )

        path = "repos/o/r/git/trees/" + uuid4().hex
        with (
            patch("src.ingestion.live.client.request", side_effect=send) as request,
            ThreadPoolExecutor(2) as pool,
        ):
            a = pool.submit(Github().request, path, ttl=600)
            self.assertTrue(started.wait(2))
            b = pool.submit(Github().request, path, ttl=600)
            release.set()
            self.assertEqual(a.result(), b.result())
            request.assert_called_once()

    def test_db_unavailable(self):
        with (
            patch(
                "src.agent.loop.profile",
                side_effect=psycopg.OperationalError("sensitive"),
            ),
            patch("logging.Logger.exception"),
        ):
            r = TestClient(app).post("/chat", json={"message": "test"})
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("sensitive", r.text)


@unittest.skipUnless(os.getenv("TRIAGE_TEST_REDIS"), "requires test Redis")
class Jobs(unittest.TestCase):
    def test_retry(self):
        client = TestClient(app)
        data = {"owner": "test", "name": uuid4().hex}
        release = Event()
        started = Event()

        def fail(*a, progress):
            progress("fetch", fetched=2)
            started.set()
            release.wait(2)
            raise psycopg.OperationalError("secret")

        def terminal(job):
            for _ in range(100):
                result = client.get("/repos/jobs/" + job["job_id"]).json()
                if result["status"] not in jobs.ACTIVE:
                    return result
                time.sleep(0.03)
            self.fail("No terminal status")

        with patch.object(jobs, "sync_repo", side_effect=fail):
            j = client.post("/repos/sync", json=data).json()
            self.assertTrue(started.wait(2))
            dup = client.post("/repos/sync", json=data).json()
            self.assertTrue(dup["duplicate"])
            self.assertEqual(dup["job_id"], j["job_id"])
            self.assertEqual(dup["fetched"], 2)
            release.set()
            result = terminal(j)
            self.assertEqual(result["status"], "failed")
            self.assertNotIn("secret", str(result))
        with patch.object(jobs, "sync_repo", return_value=False):
            retry = client.post("/repos/jobs/" + j["job_id"] + "/retry").json()
            self.assertNotEqual(j["job_id"], retry["job_id"])
            self.assertEqual(terminal(retry)["status"], "completed")


class ProfileCache(unittest.TestCase):
    def test_cold_then_warm(self):
        from src.ingestion.skills import profile

        with (
            patch("src.ingestion.profile_ingestor.redis_client.get", return_value=None),
            patch("src.ingestion.skills.connection") as connect,
        ):
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            name = uuid4().hex
            with patch("src.ingestion.skills.monotonic", return_value=0):
                for _ in range(2):
                    self.assertEqual(profile(name, "example"), ([], None))
            self.assertEqual(connect.call_count, 1)
