from __future__ import annotations

import json
from typing import List

from google.genai import types

from src.agent.llm import generate_with_fallback, get_gemini_client
from src.agent.schemas import PatchPlan


def update_developer_memory(
    username: str,
    skills: List[str],
    preferences_summary: str,
) -> str:
    from src.ingestion.skills import persist_profile

    prefs_obj = {"skills": skills, "summary": preferences_summary}
    error = persist_profile(username, skills, prefs_obj)
    return json.dumps(
        dict(
            status="saved", username=username, profile=prefs_obj, embedding_error=error
        )
    )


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
