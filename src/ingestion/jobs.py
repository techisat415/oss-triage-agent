"""Local bounded workers. Redis owns the cross-process repository lease and job record."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

import httpx
import psycopg
import redis

from src.config import settings
from src.ingestion.sync_worker import EmbeddingFailure, index_nodes, sync_repo
from src.performance import tracing

store = redis.from_url(
    settings.redis_url,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=3,
)
workers = ThreadPoolExecutor(2, thread_name_prefix="index")
capacity = threading.BoundedSemaphore(32)
LEASE = 600
TTL = 86400
ACTIVE = {"queued", "running"}


class Busy(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def record(job_id):
    return "triage:v2:job:" + job_id


def lease(repo):
    return "triage:v2:active:" + repo.lower()


def status(job_id):
    raw = store.get(record(job_id))
    if not raw:
        return None
    job = json.loads(raw)
    if job["status"] in ACTIVE and store.get(lease(job["repo"])) != job_id:
        # Reread to distinguish a completed transaction from an expired lease.
        job = json.loads(store.get(record(job_id)) or raw)
        if job["status"] in ACTIVE:
            job.update(
                status="failed",
                stage="interrupted",
                error="Worker lease expired. Retry indexing.",
                completed_at=now(),
            )
    start = job["started_at"] or job["queued_at"]
    job["elapsed_seconds"] = round(
        (
            datetime.fromisoformat(job["completed_at"] or now())
            - datetime.fromisoformat(start)
        ).total_seconds(),
        1,
    )
    return job


def submit(owner, name, max_pages=2):
    repo = owner + "/" + name
    key = lease(repo)
    job_id = uuid4().hex
    job = dict(
        job_id=job_id,
        repo=repo,
        max_pages=max_pages,
        status="queued",
        stage="queued",
        queued_at=now(),
        started_at=None,
        completed_at=None,
        fetched=0,
        processed=0,
        skipped=0,
        embedded=0,
        error=None,
    )
    for _ in range(4):
        with store.pipeline() as pipe:
            try:
                pipe.watch(key)
                active = pipe.get(key)
                if active:
                    current = status(active)
                    if current and current["status"] in ACTIVE:
                        return dict(current, duplicate=True)
                    continue
                if not capacity.acquire(False):
                    raise Busy()
                try:
                    pipe.multi()
                    pipe.set(key, job_id, ex=LEASE)
                    pipe.set(record(job_id), json.dumps(job), ex=TTL)
                    pipe.execute()
                except Exception:
                    capacity.release()
                    raise
                break
            except redis.WatchError:
                continue
    else:
        raise Busy()
    workers.submit(run, job.copy())
    return job


def failure(exc):
    if isinstance(exc, EmbeddingFailure):
        if str(exc) == "daily_quota_exhausted":
            return "Gemini daily embedding quota exhausted. Text saved. Retry after the reset."
        if str(exc) == "transient_rate_limit":
            return "Gemini embedding rate limit. Text saved. Retry later."
        if str(exc) == "local_model_unavailable":
            return "Local embedding model unavailable. Text saved. Check dependencies and model cache."
        return (
            "Embedding service unavailable. Text saved. Retry to complete embeddings."
        )
    if isinstance(exc, psycopg.Error):
        return "Database unavailable. Retry indexing."
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
        403,
        429,
    ):
        return "GitHub access or rate limit. Retry later."
    if isinstance(exc, (httpx.HTTPError, TimeoutError)):
        return "GitHub timeout or request failure. Retry later."
    if isinstance(exc, ValueError):
        return "GitHub could not return this public repository. Check owner and name."
    return "Indexing interrupted. Retry indexing."


def run(job):
    key = lease(job["repo"])
    with tracing() as trace:

        def update(stage, **increments):
            job["stage"] = stage
            job["performance"] = trace.snapshot()
            for field, delta in increments.items():
                job[field] += delta
            with store.pipeline() as pipe:
                pipe.watch(key)
                if pipe.get(key) != job["job_id"]:
                    raise TimeoutError()
                pipe.multi()
                pipe.set(record(job["job_id"]), json.dumps(job), ex=TTL)
                if job["status"] in ACTIVE:
                    pipe.expire(key, LEASE)
                else:
                    pipe.delete(key)
                pipe.execute()

        try:
            job.update(status="running", started_at=now())
            update("loading cursor")
            more = sync_repo(*job["repo"].split("/"), job["max_pages"], progress=update)
            job.update(status="completed", has_more=bool(more))
        except Exception as exc:
            job.update(status="failed", error=failure(exc))
        finally:
            try:
                job["completed_at"] = now()
                update(job["status"])
            finally:
                capacity.release()


def enrich_verified(nodes):
    """Best effort refresh of changed metadata after the HTTP response."""
    import logging

    try:
        with tracing():
            index_nodes(None, nodes, background=True)
    except Exception as exc:
        logging.warning("Metadata refresh failed (%s)", type(exc).__name__)
