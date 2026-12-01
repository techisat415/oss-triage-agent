from __future__ import annotations
import json
import base64
from typing import List, Optional
import httpx
import psycopg
import redis
from pgvector.psycopg import register_vector
from google.genai import types

from src.config import settings
from src.retrieval.hybrid_search import hybrid_search, get_embedder
from src.retrieval.reranker import rerank_candidates
from src.agent.schemas import PatchPlan
from src.agent.llm import get_gemini_client, generate_with_fallback

redis_client = redis.from_url(settings.redis_url, decode_responses=True)


def update_developer_memory(
    username: str,
    skills: List[str],
    preferences_summary: str,
) -> str:
    """Stores or updates the developer's tech stack, preferred languages, and issue preferences in Redis and PostgreSQL.

    Args:
        username: Developer identifier or GitHub handle.
        skills: List of languages, frameworks, or domains (e.g. ['Go', 'PostgreSQL', 'concurrency']).
        preferences_summary: Natural language summary of what issues they want or want to avoid.
    """
    embedder = get_embedder()
    profile_text = f"Skills: {', '.join(skills)}. Preferences: {preferences_summary}"
    profile_vec = embedder.encode(profile_text, normalize_embeddings=True).tolist()

    prefs_obj = {"skills": skills, "summary": preferences_summary}
    redis_client.setex(f"dev_profile:{username}", 86400 * 7, json.dumps(prefs_obj))

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO developer_profiles (username, skills, preferences_json, profile_embedding, updated_at)
                VALUES (%s, %s, %s::jsonb, %s, NOW())
                ON CONFLICT (username) DO UPDATE SET
                    skills = EXCLUDED.skills,
                    preferences_json = EXCLUDED.preferences_json,
                    profile_embedding = EXCLUDED.profile_embedding,
                    updated_at = NOW()
                """,
                (username, skills, json.dumps(prefs_obj), profile_vec),
            )
        conn.commit()

    return json.dumps({"status": "saved", "username": username, "profile": prefs_obj})


def search_live_issues(
    query: str,
    username: str = "default_dev",
    language: Optional[str] = None,
    max_age_days: Optional[int] = None,
    top_k: int = 5,
) -> str:
    """Runs two-stage hybrid retrieval (pgvector + BM25 RRF) and personalized reranking for open, unblocked GitHub issues.

    Args:
        query: Technical description, error message, or subsystem keywords to search for.
        username: Developer username to load personalized profile embedding.
        language: Optional primary programming language filter (e.g. 'Go', 'Python', 'Rust').
        max_age_days: Optional maximum age of the issue in days.
        top_k: Number of top reranked issues to return (default 5).
    """
    profile_vec = None
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT profile_embedding FROM developer_profiles WHERE username = %s", (username,))
            row = cur.fetchone()
            if row and row[0] is not None:
                profile_vec = row[0].tolist()

    candidates = hybrid_search(
        query=query,
        profile_vec=profile_vec,
        language=language,
        max_age_days=max_age_days,
        limit=50,
    )
    ranked = rerank_candidates(candidates, top_k=top_k)

    # Compact payload for the LLM context window
    results = [
        {
            "repo_full_name": r["repo_full_name"],
            "issue_number": r["issue_number"],
            "title": r["title"],
            "labels": r["labels"],
            "comment_count": r["comment_count"],
            "maintainer_replied": r["maintainer_replied"],
            "final_score": r["final_score"],
            "body_snippet": (r["body"] or "")[:700],
        }
        for r in ranked
    ]
    return json.dumps(results)


def inspect_repo_context(
    repo_full_name: str,
    issue_number: int,
    candidate_paths: Optional[List[str]] = None,
) -> str:
    """Fetches live issue comments, open PR checks, repository file tree, and relevant source files from GitHub to verify feasibility.

    Args:
        repo_full_name: Repository in 'owner/name' format (e.g. 'prometheus/prometheus').
        issue_number: GitHub issue number.
        candidate_paths: Optional list of 1-3 relative file paths mentioned in the issue to read directly.
    """
    headers = {
        "Authorization": f"Bearer {settings.github_token}",
        "Accept": "application/vnd.github+json",
    }
    base_url = f"https://api.github.com/repos/{repo_full_name}"

    with httpx.Client(headers=headers, timeout=20.0) as client:
        # 1. Fetch live issue + recent comments
        issue_resp = client.get(f"{base_url}/issues/{issue_number}")
        issue_resp.raise_for_status()
        issue_json = issue_resp.json()

        comments_resp = client.get(f"{base_url}/issues/{issue_number}/comments", params={"per_page": 10})
        comments = [
            {"author": c["user"]["login"], "role": c["author_association"], "body": c["body"][:500]}
            for c in (comments_resp.json() if comments_resp.status_code == 200 else [])
        ]

        # 2. Fetch repository file tree (default branch)
        repo_info = client.get(base_url).json()
        default_branch = repo_info.get("default_branch", "main")
        tree_resp = client.get(f"{base_url}/git/trees/{default_branch}", params={"recursive": "1"})
        all_paths = []
        if tree_resp.status_code == 200:
            all_paths = [
                item["path"]
                for item in tree_resp.json().get("tree", [])
                if item.get("type") == "blob"
            ][:400]  # Cap at 400 paths for context efficiency

        # 3. Read requested candidate files (if valid)
        file_snippets = {}
        for path in (candidate_paths or [])[:3]:
            f_resp = client.get(f"{base_url}/contents/{path}", params={"ref": default_branch})
            if f_resp.status_code == 200 and f_resp.json().get("encoding") == "base64":
                decoded = base64.b64decode(f_resp.json()["content"]).decode("utf-8", errors="replace")
                file_snippets[path] = decoded[:3500]

    return json.dumps({
        "repo_full_name": repo_full_name,
        "issue_number": issue_number,
        "live_state": issue_json.get("state"),
        "title": issue_json.get("title"),
        "body": (issue_json.get("body") or "")[:2000],
        "recent_comments": comments,
        "repo_tree_sample": all_paths,
        "inspected_files": file_snippets,
    })


def generate_patch_plan(
    repo_full_name: str,
    issue_number: int,
    verified_context_summary: str,
) -> str:
    """Generates a strictly schema-validated JSON PatchPlan grounded in inspected repository files.

    Args:
        repo_full_name: Repository in 'owner/name' format.
        issue_number: GitHub issue number.
        verified_context_summary: Summary of issue details, comments, valid repo file paths, and code snippets from inspect_repo_context.
    """
    # client = genai.Client(api_key=settings.gemini_api_key)
    client = get_gemini_client()
    prompt = f"""
    Create a concrete, accurate engineering patch plan for {repo_full_name}#{issue_number}.
    Every file_path in target_files MUST come strictly from the verified repository tree provided below.

    Verified Context:
    {verified_context_summary}
    """
    resp = generate_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PatchPlan,
        ),
    )
    # Validate with Pydantic before returning
    plan = PatchPlan.model_validate_json(resp.text)
    return plan.model_dump_json(indent=2)