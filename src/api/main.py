from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

import psycopg
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.agent.loop import recommend
from src.agent.planning import Selection, patch_plan
from src.agent.schemas import ChatRequest, ChatResponse
from src.ingestion.discovery import (
    discover_and_register_repos,
    discover_and_sync_for_languages,
    refresh_stale_repos,
)
from src.ingestion.profile_ingestor import ingest_github_profile
from src.ingestion.sync_worker import sync_repo
from src.retrieval.hybrid_search import get_embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Warming up embedding model...")
    get_embedder()
    print("Embedder ready.")
    yield


app = FastAPI(title="Live GitHub Issue & Open-Source Triage Agent", lifespan=lifespan)


class RepoSyncRequest(BaseModel):
    owner: str
    name: str
    max_pages: int = 2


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
        raise HTTPException(status_code=404, detail=str(e))

    queued_repos = []
    discovered_langs = []
    if req.auto_sync_repos:
        for owner, name in result["repos_to_enqueue"]:
            background_tasks.add_task(sync_repo, owner, name, 1)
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
                ["small", "medium"],
                1,
            )

    return {
        "status": "onboarded",
        "username": result["username"],
        "inferred_skills": result["inferred_skills"],
        "preferences_summary": result["preferences_summary"],
        "background_synced_repos": queued_repos,
        "discovering_repos_for_languages": discovered_langs,
    }


@app.post("/repos/sync")
def trigger_repo_sync(req: RepoSyncRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(sync_repo, req.owner, req.name, req.max_pages)
    return {"status": "queued", "repo": f"{req.owner}/{req.name}"}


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
def chat(req: ChatRequest):
    try:
        return recommend(req)
    except psycopg.Error:
        raise HTTPException(
            503, "Issue index unavailable. Check database connectivity and migrations."
        )


@app.post("/patch-plan")
def selected_plan(req: Selection):
    return patch_plan(req)
