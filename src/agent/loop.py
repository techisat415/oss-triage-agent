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

Fast Execution Rules (3 Hops):
1. Hop 1 (Parallel): Only call `update_developer_memory` if the user explicitly provides new skills/preferences in their message (do NOT overwrite an existing GitHub-ingested profile when they say 'based on my GitHub profile'). Call `search_live_issues` once, passing `repo_size='small'`, `'medium'`, or `'large'` based on user preference (defaulting to `'medium'`).
2. Hop 2: Call `inspect_repo_context` on the single best candidate issue to verify comments, check for hidden blockers, and inspect real repository files.
3. Hop 3: Call `generate_patch_plan` ONCE passing the verified file paths and code context. Once `generate_patch_plan` returns `status: "success"`, write the final response using clean Markdown with each field on its own separate bullet line (always include clickable links for both the repository and the issue):
   - **Repository:** [owner/repo](https://github.com/owner/repo) (stars & stack)
   - **Actionable Issue:** [#num: Title](https://github.com/owner/repo/issues/num)
   - **Maintainer Status:** ...
   - **Blocker Check:** ...
   Followed by the `### Verified JSON Patch Plan` fenced `json` code block.

- Strict Grounding Rule: ONLY recommend repositories and issues actually returned by `search_live_issues` or verified via `inspect_repo_context`. NEVER invent or fall back to placeholder repositories (such as `octocat/Hello-World`). If `search_live_issues` returns 0 results, tell the user that no matching issues are indexed yet and prompt them to sync their GitHub profile or index a repository.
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
                    "repo_full_name": types.Schema(type=types.Type.STRING),
                    "repo_size": types.Schema(
                        type=types.Type.STRING,
                        enum=["small", "medium", "large", "any"],
                        description="Target repository size tier based on GitHub stars. Defaults to 'medium' (1.5k-15k stars).",
                    ),
                    "exclude_repos": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                    ),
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


def run_agent_turn(
    username: str,
    user_message: str,
    reset_history: bool = False,
) -> Tuple[str, List[str]]:
    session_key = f"chat_history:{username}"
    if reset_history:
        redis_client.delete(session_key)

    client = get_gemini_client()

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
    search_calls = 0
    search_candidates: list[dict] = []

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
            if fn_name == "search_live_issues":
                search_calls += 1
                if search_calls > 2:
                    result_str = json.dumps({
                        "error": "Search limit reached for this turn. Pick the best issue already returned and call inspect_repo_context immediately."
                    })
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fn_name,
                            response={"result": result_str},
                        )
                    )
                    continue

            print(f"[Tool] Executing {fn_name}({fn_args})", flush=True)
            executed_tools.append(f"{fn_name}({fn_args})")
            try:
                result_str = TOOL_DISPATCH[fn_name](**fn_args)
            except Exception as e:
                result_str = json.dumps({"error": str(e)})

            if fn_name == "search_live_issues":
                parsed_search = json.loads(result_str)
                if isinstance(parsed_search, list):
                    search_candidates = parsed_search

            if fn_name == "generate_patch_plan":
                parsed = json.loads(result_str)
                if parsed.get("status") == "success" and "patch_plan" in parsed:
                    plan = parsed["patch_plan"]
                    repo = plan.get("repo_full_name", "")
                    num = plan.get("issue_number", "")
                    title = plan.get("issue_title", "")
                    blockers = ", ".join(plan.get("blocker_warnings") or []) or "No hidden blockers detected."
                    other_matches = [
                        candidate for candidate in search_candidates
                        if not (
                            candidate.get("repo_full_name") == repo
                            and candidate.get("issue_number") == num
                        )
                    ][:2]

                    other_section = ""
                    if other_matches:
                        lines = ["### Other Top Matches"]
                        for idx, match in enumerate(other_matches, start=2):
                            match_repo = match.get("repo_full_name", "")
                            match_number = match.get("issue_number", "")
                            match_title = match.get("title", "")
                            match_stars = match.get("repo_stars", "")
                            lines.append(
                                f"- **#{idx}:** [{match_repo}](https://github.com/{match_repo}) "
                                f"(★ {match_stars}) — "
                                f"[#{match_number}: {match_title}]"
                                f"(https://github.com/{match_repo}/issues/{match_number})"
                            )
                        other_section = "\n".join(lines) + "\n\n"

                    final_text = (
                        f"### Top Match Overview\n"
                        f"- **Repository:** [{repo}](https://github.com/{repo})\n"
                        f"- **Actionable Issue:** [#{num}: {title}](https://github.com/{repo}/issues/{num})\n"
                        f"- **Feasibility Score:** {plan.get('feasibility_score', 'N/A')}/10\n"
                        f"- **Blocker Check:** {blockers}\n\n"
                        f"{other_section}"
                        f"### Verified JSON Patch Plan\n"
                        f"```json\n{json.dumps(parsed, indent=2)}\n```"
                    )
                    redis_client.rpush(session_key, json.dumps({"role": "user", "text": user_prompt}))
                    redis_client.rpush(session_key, json.dumps({"role": "model", "text": final_text}))
                    redis_client.expire(session_key, 86400)
                    return final_text, executed_tools

            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result_str},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    return "Reached maximum reasoning steps without finalizing a response.", executed_tools