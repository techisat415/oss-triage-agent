from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import List, Optional

import httpx
import psycopg
import redis
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.loop import recommend
from src.agent.planning import Selection, patch_plan
from src.agent.schemas import ChatRequest, ChatResponse
from src.database import close_pools
from src.ingestion import jobs
from src.ingestion.discovery import (
    discover_and_register_repos,
    discover_and_sync_for_languages,
    refresh_stale_repos,
)
from src.ingestion.profile_ingestor import ingest_github_profile
from src.performance import Trace, tracing
from src.retrieval.hybrid_search import get_embedder

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Configuring embedding provider...")
    get_embedder()
    print("Provider ready. Model loads on first use.")
    try:
        yield
    finally:
        close_pools()


app = FastAPI(title="Live GitHub Issue & Open-Source Triage Agent", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory="static/assets"), name="assets")


class RepoSyncRequest(BaseModel):
    owner: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}$")
    max_pages: int = Field(2, ge=1, le=20)


class GitHubProfileRequest(BaseModel):
    github_username: str
    auto_sync_repos: bool = True


class DiscoverRequest(BaseModel):
    languages: Optional[List[str]] = None
    per_language: int = 2
    tiers: Optional[List[str]] = None
    sync_batch_size: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/profile/github")
def onboard_github_profile(
    req: GitHubProfileRequest, background_tasks: BackgroundTasks
):
    try:
        result = ingest_github_profile(req.github_username)
    except ValueError as e:
        if "not found" in str(e):
            raise HTTPException(status_code=404, detail=str(e)) from e
        raise HTTPException(
            502, "GitHub returned an incomplete profile. Retry shortly."
        ) from e
    except (httpx.HTTPError, TimeoutError) as e:
        raise HTTPException(
            502, "GitHub profile request failed. Check API access or retry shortly."
        ) from e
    except psycopg.Error as e:
        raise HTTPException(503, "Could not save the profile. Retry shortly.") from e

    queued_repos = []
    discovered_langs = []
    if req.auto_sync_repos:
        for owner, name in result["repos_to_enqueue"]:
            background_tasks.add_task(jobs.submit, owner, name, 1)
            queued_repos.append(f"{owner}/{name}")

        known_langs = {
            "Go",
            "Python",
            "Rust",
            "TypeScript",
            "JavaScript",
            "C++",
            "C",
            "Java",
            "C#",
            "Ruby",
            "Swift",
            "Kotlin",
        }
        discovered_langs = [s for s in result["inferred_skills"] if s in known_langs][
            :3
        ]
        if discovered_langs:
            background_tasks.add_task(
                discover_and_sync_for_languages,
                discovered_langs,
                2,
                ["small", "medium", "large"],
                1,
            )

    return {
        "status": "onboarded",
        "embedding_error": result.get("embedding_error"),
        "username": result["username"],
        "inferred_skills": result["inferred_skills"],
        "skill_groups": result.get("skill_groups") or result.get("groups", {}),
        "bio": result.get("bio"),
        "synced_at": result.get("synced_at"),
        "projects": result.get("projects", []),
        "contributions": result.get("contributions", []),
        "interests": result.get("interests", []),
        "warnings": result.get("warnings", []),
        "preferences_summary": result["preferences_summary"],
        "background_synced_repos": queued_repos,
        "discovering_repos_for_languages": discovered_langs,
    }


@app.post("/repos/sync")
def trigger_repo_sync(req: RepoSyncRequest):
    try:
        return jobs.submit(req.owner, req.name, req.max_pages)
    except (redis.RedisError, jobs.Busy):
        raise HTTPException(503, "Index queue unavailable or full. Retry shortly.")


@app.get("/repos/jobs/{job_id}")
def job_status(job_id: str):
    try:
        job = jobs.status(job_id)
    except redis.RedisError:
        raise HTTPException(503, "Job status temporarily unavailable.")
    if not job:
        raise HTTPException(404, "Job expired or unknown.")
    return job


@app.post("/repos/jobs/{job_id}/retry")
def retry_job(job_id: str):
    job = job_status(job_id)
    if job["status"] != "failed":
        raise HTTPException(409, "Only failed jobs can be retried.")
    owner, name = job["repo"].split("/")
    return trigger_repo_sync(
        RepoSyncRequest(owner=owner, name=name, max_pages=job["max_pages"])
    )


_active = {}


@app.get("/progress/{request_id}")
async def progress(request_id: str):
    trace = _active.get(request_id)
    return trace.snapshot() if trace else {"active": []}


def execute(fn, req, key):
    trace = Trace()
    if key:
        _active[key] = trace
    try:
        with tracing(trace):
            return fn(req)
    finally:
        if key:
            _active.pop(key, None)


@app.post("/repos/discover")
def trigger_repo_discovery(req: DiscoverRequest, background_tasks: BackgroundTasks):
    discovered = discover_and_register_repos(
        languages=req.languages,
        per_language=req.per_language,
        tiers=req.tiers,
    )
    background_tasks.add_task(refresh_stale_repos, req.sync_batch_size, 2)
    return {
        "status": "discovered_and_queued",
        "discovered_count": len(discovered),
        "sample_repos": [f"{o}/{n}" for o, n in discovered[:10]],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    background_tasks: BackgroundTasks,
    x_request_id: Optional[str] = Header(None, max_length=64),
):
    try:
        return execute(
            lambda request: recommend(request, background_tasks), req, x_request_id
        )
    except psycopg.Error as exc:
        logger.exception("Issue retrieval database failure")

        raise HTTPException(
            status_code=503,
            detail="Issue index unavailable. Check database connectivity and migrations."
        ) from exc


@app.post("/patch-plan")
def selected_plan(
    req: Selection, x_request_id: Optional[str] = Header(None, max_length=64)
):
    return execute(patch_plan, req, x_request_id)
