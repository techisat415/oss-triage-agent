from __future__ import annotations
import json
from typing import Tuple, List
import redis
from google import genai
from google.genai import types

from src.config import settings
from src.agent.llm import get_gemini_client, generate_with_fallback
from src.agent.tools import (
    update_developer_memory,
    search_live_issues,
    inspect_repo_context,
    generate_patch_plan,
)

redis_client = redis.from_url(settings.redis_url, decode_responses=True)

SYSTEM_INSTRUCTION = """
You are the Live GitHub Issue & Open-Source Triage Agent.
Your job is to match developers with real, unblocked, actionable open-source issues and produce verified patch plans.

Workflow rules:
1. If the user shares their tech stack, skills, or preferences, call `update_developer_memory` first.
2. Call `search_live_issues` to retrieve ranked open issues matching their request and profile (omit `max_age_days` unless the user explicitly asks for recent issues).
3. Before recommending any issue as ready to work on, call `inspect_repo_context` on the top 1-2 candidates to check recent maintainer comments, verify no unmerged PR or design hold blocks it, and inspect real file paths in the repository tree.
4. For the best verified issue(s), call `generate_patch_plan` ONCE passing the exact valid file paths and context you inspected.
5. As soon as `generate_patch_plan` returns a valid JSON plan, immediately present a crisp, structured final response with the verified issue, blocker checks, and patch plan. Never invent file paths or call `generate_patch_plan` twice for the same issue.
"""

AGENT_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="update_developer_memory",
            description="Stores or updates the developer's tech stack, preferred languages, and issue preferences in Redis and PostgreSQL.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "username": types.Schema(type=types.Type.STRING),
                    "skills": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "preferences_summary": types.Schema(type=types.Type.STRING),
                },
                required=["username", "skills", "preferences_summary"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_live_issues",
            description="Runs two-stage hybrid retrieval (pgvector + BM25 RRF) and personalized reranking for open, unblocked GitHub issues.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING),
                    "username": types.Schema(type=types.Type.STRING),
                    "language": types.Schema(type=types.Type.STRING),
                    "max_age_days": types.Schema(type=types.Type.INTEGER),
                    "top_k": types.Schema(type=types.Type.INTEGER),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="inspect_repo_context",
            description="Fetches live issue comments, repository file tree, and relevant source files from GitHub to verify feasibility.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "repo_full_name": types.Schema(type=types.Type.STRING),
                    "issue_number": types.Schema(type=types.Type.INTEGER),
                    "candidate_paths": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                },
                required=["repo_full_name", "issue_number"],
            ),
        ),
        types.FunctionDeclaration(
            name="generate_patch_plan",
            description="Generates a strictly schema-validated JSON PatchPlan grounded in inspected repository files.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "repo_full_name": types.Schema(type=types.Type.STRING),
                    "issue_number": types.Schema(type=types.Type.INTEGER),
                    "verified_context_summary": types.Schema(type=types.Type.STRING),
                },
                required=["repo_full_name", "issue_number", "verified_context_summary"],
            ),
        ),
    ]
)

TOOL_DISPATCH = {
    "update_developer_memory": update_developer_memory,
    "search_live_issues": search_live_issues,
    "inspect_repo_context": inspect_repo_context,
    "generate_patch_plan": generate_patch_plan,
}


def run_agent_turn(username: str, user_message: str) -> Tuple[str, List[str]]:
    client = get_gemini_client()
    session_key = f"chat_history:{username}"

    raw_history = redis_client.lrange(session_key, -10, -1)
    contents: List[types.Content] = []
    for item in raw_history:
        msg = json.loads(item)
        contents.append(
            types.Content(role=msg["role"], parts=[types.Part.from_text(text=msg["text"])])
        )

    user_prompt = f"[Developer username: {username}]\n{user_message}"
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

    executed_tools: List[str] = []

    for step in range(10):
        print(f"[Agent] Step {step + 1}...", flush=True)
        response = generate_with_fallback(
            client=client,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[AGENT_TOOLS],
            ),
        )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        fn_calls = [part.function_call for part in candidate.content.parts if part.function_call]
        if not fn_calls:
            text_parts = [p.text for p in candidate.content.parts if getattr(p, "text", None)]
            final_text = "\n".join(text_parts)
            redis_client.rpush(session_key, json.dumps({"role": "user", "text": user_prompt}))
            redis_client.rpush(session_key, json.dumps({"role": "model", "text": final_text}))
            redis_client.expire(session_key, 86400)
            return final_text, executed_tools

        response_parts = []
        for fc in fn_calls:
            fn_name = fc.name
            fn_args = dict(fc.args or {})
            print(f"[Tool] Executing {fn_name}({fn_args})", flush=True)
            executed_tools.append(f"{fn_name}({fn_args})")
            try:
                result_str = TOOL_DISPATCH[fn_name](**fn_args)
            except Exception as e:
                result_str = json.dumps({"error": str(e)})

            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result_str},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    return "Reached maximum reasoning steps without finalizing a response.", executed_tools