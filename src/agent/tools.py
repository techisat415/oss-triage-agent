from __future__ import annotations

import json
from typing import List

import psycopg
import redis
from google.genai import types
from pgvector.psycopg import register_vector

from src.agent.llm import generate_with_fallback, get_gemini_client
from src.agent.schemas import PatchPlan
from src.config import settings
from src.retrieval.hybrid_search import get_embedder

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
    from src.ingestion.skills import load_profile

    load_profile.cache_clear()

    return json.dumps({"status": "saved", "username": username, "profile": prefs_obj})


def search_live_issues(
    query,
    username="default_dev",
    language=None,
    repo_full_name=None,
    repo_size="medium",
    exclude_repos=None,
    max_age_days=None,
    top_k=3,
):
    from src.agent.loop import recommend
    from src.agent.schemas import ChatRequest

    return recommend(
        ChatRequest(
            message=query,
            username=username,
            language=language,
            repo_full_name=repo_full_name,
            repo_size=repo_size,
            exclude_repos=exclude_repos or [],
            max_age_days=max_age_days,
            top_k=top_k,
        )
    ).model_dump_json()


# Historical evaluator only. Never exposed to the live workflow.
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
    text_parts = [
        p.text for p in resp.candidates[0].content.parts if getattr(p, "text", None)
    ]
    plan = PatchPlan.model_validate_json("\n".join(text_parts))
    return plan.model_dump_json()
