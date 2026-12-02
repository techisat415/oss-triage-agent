from __future__ import annotations
import json
import base64
from concurrent.futures import ThreadPoolExecutor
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
    repo_full_name: Optional[str] = None,
    repo_size: str = "medium",
    exclude_repos: Optional[List[str]] = None,
    max_age_days: Optional[int] = None,
    top_k: int = 3,
) -> str:
    profile_vec = None
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT profile_embedding FROM developer_profiles WHERE username = %s", (username,))
            row = cur.fetchone()
            if row and row[0] is not None:
                val = row[0]
                if hasattr(val, "to_list"):
                    profile_vec = val.to_list()
                elif hasattr(val, "tolist"):
                    profile_vec = val.tolist()
                else:
                    profile_vec = list(val)

    candidates = hybrid_search(
        query=query,
        profile_vec=profile_vec,
        language=language,
        repo_full_name=repo_full_name,
        repo_size=repo_size,
        exclude_repos=exclude_repos,
        max_age_days=max_age_days,
        limit=50,
    )

    # Graceful fallback to 'any' size if 'medium' has 0 indexed matches for a niche query
    if not candidates and not repo_full_name and repo_size == "medium":
        candidates = hybrid_search(
            query=query,
            profile_vec=profile_vec,
            language=language,
            repo_full_name=None,
            repo_size="any",
            exclude_repos=exclude_repos,
            max_age_days=max_age_days,
            limit=50,
        )

    ranked = rerank_candidates(candidates, top_k=top_k, max_per_repo=1)

    if not ranked and repo_full_name:
        return json.dumps({
            "results": [],
            "note": f"No indexed open issues found for {repo_full_name}. It may not be synced yet via /repos/sync.",
        })

    results = [
        {
            "repo_full_name": r["repo_full_name"],
            "repo_url": f"https://github.com/{r['repo_full_name']}",
            "repo_stars": r["stars"],
            "issue_number": r["issue_number"],
            "issue_url": f"https://github.com/{r['repo_full_name']}/issues/{r['issue_number']}",
            "title": r["title"],
            "labels": r["labels"],
            "comment_count": r["comment_count"],
            "maintainer_replied": r["maintainer_replied"],
            "final_score": r["final_score"],
            "body_snippet": (r["body"] or "")[:700],
        }
        for r in ranked
    ]
    if not ranked:
        return json.dumps({
            "results": [],
            "note": "Database returned 0 matching indexed issues for this filter. Do NOT invent or guess repositories like octocat/Hello-World. Tell the user to click 'Sync GitHub Profile' or run POST /repos/discover to index repositories first.",
        })
    return json.dumps(results)


def _fetch_git_tree_cached(repo_full_name: str, headers: dict) -> tuple[str, list[str]]:
    cache_key = f"repo_tree:{repo_full_name}"
    cached = redis_client.get(cache_key)
    if cached:
        data = json.loads(cached)
        return data["branch"], data["paths"]

    base_url = f"https://api.github.com/repos/{repo_full_name}"
    with httpx.Client(headers=headers, timeout=15.0) as client:
        repo_info = client.get(base_url).json()
        default_branch = repo_info.get("default_branch", "main")
        tree_resp = client.get(f"{base_url}/git/trees/{default_branch}", params={"recursive": "1"})
        all_paths = []
        if tree_resp.status_code == 200:
            all_paths = [
                item["path"]
                for item in tree_resp.json().get("tree", [])
                if item.get("type") == "blob"
            ][:400]

    redis_client.setex(cache_key, 3600, json.dumps({"branch": default_branch, "paths": all_paths}))
    return default_branch, all_paths


def inspect_repo_context(
    repo_full_name: str,
    issue_number: int,
    candidate_paths: Optional[List[str]] = None,
) -> str:
    if repo_full_name.lower() == "octocat/hello-world":
        return json.dumps({
            "error": "octocat/Hello-World is a dummy placeholder repo and is forbidden. Call search_live_issues first to retrieve real indexed repositories from PostgreSQL."
        })

    headers = {
        "Authorization": f"Bearer {settings.github_token}",
        "Accept": "application/vnd.github+json",
    }
    base_url = f"https://api.github.com/repos/{repo_full_name}"

    def get_issue():
        r = httpx.get(f"{base_url}/issues/{issue_number}", headers=headers, timeout=15.0)
        r.raise_for_status()
        return r.json()

    def get_comments():
        r = httpx.get(f"{base_url}/issues/{issue_number}/comments", headers=headers, params={"per_page": 10}, timeout=15.0)
        if r.status_code != 200:
            return []
        return [
            {"author": c["user"]["login"], "role": c["author_association"], "body": c["body"][:500]}
            for c in r.json()
        ]

    def get_file(path: str, branch: str) -> tuple[str, str | None]:
        r = httpx.get(f"{base_url}/contents/{path}", headers=headers, params={"ref": branch}, timeout=15.0)
        if r.status_code == 200 and r.json().get("encoding") == "base64":
            decoded = base64.b64decode(r.json()["content"]).decode("utf-8", errors="replace")
            return path, decoded[:3500]
        return path, None

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_issue = pool.submit(get_issue)
        f_comments = pool.submit(get_comments)
        f_tree = pool.submit(_fetch_git_tree_cached, repo_full_name, headers)

        issue_json = f_issue.result()
        comments = f_comments.result()
        default_branch, all_paths = f_tree.result()

        file_futures = [pool.submit(get_file, p, default_branch) for p in (candidate_paths or [])[:3]]
        file_snippets = {p: content for fut in file_futures for p, content in [fut.result()] if content is not None}

    return json.dumps({
        "repo_full_name": repo_full_name,
        "repo_url": f"https://github.com/{repo_full_name}",
        "issue_number": issue_number,
        "issue_url": f"https://github.com/{repo_full_name}/issues/{issue_number}",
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
    text_parts = [p.text for p in resp.candidates[0].content.parts if getattr(p, "text", None)]
    plan = PatchPlan.model_validate_json("\n".join(text_parts))
    return json.dumps({
        "status": "success",
        "instruction": "Patch plan generated. Present the top matched repositories/issues, blocker check, and this complete JSON patch plan clearly to the developer.",
        "patch_plan": plan.model_dump(),
    }, indent=2)