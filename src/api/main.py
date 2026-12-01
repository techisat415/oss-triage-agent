from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from src.agent.schemas import ChatRequest, ChatResponse
from src.agent.loop import run_agent_turn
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

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/repos/sync")
def trigger_repo_sync(req: RepoSyncRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(sync_repo, req.owner, req.name, req.max_pages)
    return {"status": "queued", "repo": f"{req.owner}/{req.name}"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    reply, tools_used = run_agent_turn(req.username, req.message)
    return ChatResponse(reply=reply, tool_calls_executed=tools_used)