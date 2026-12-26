"""Mandatory recommendation transitions. Generative output never controls verification."""

from __future__ import annotations

import re
from datetime import datetime
from time import monotonic

from src.agent.schemas import ChatRequest, ChatResponse
from src.agent.verification import Selection, verify
from src.database import connection
from src.embeddings import identity
from src.ingestion.live import Github, discover, fits, plan_search
from src.ingestion.skills import profile
from src.ingestion.sync_worker import index_nodes
from src.performance import Workers as ThreadPoolExecutor
from src.performance import count, report
from src.retrieval.hybrid_search import hybrid_search, tokens
from src.retrieval.reranker import difficulty_from_labels, rerank_candidates


def eligible(c, p):
    text = " ".join(
        [
            c["title"],
            c["body"] or "",
            c["repo_full_name"],
            c["primary_language"] or "",
            *c["labels"],
        ]
    ).lower()
    words = set(tokens(text))

    def matches(t):
        return t.lower() in words if " " not in t else t.lower() in text

    if not all(map(matches, p.required)) or any(map(matches, p.excluded)):
        return False
    if p.language and (c["primary_language"] or "").lower() != p.language.lower():
        return False
    if p.repo and p.repo.lower() != c["repo_full_name"].lower():
        return False
    if not fits(c["stars"], p.repo_size):
        return False
    if p.difficulty != "any" and difficulty_from_labels(c["labels"]) != p.difficulty:
        return False
    if (
        set(c["channels"]) == {"skill"}
        and p.domains
        and not any(map(matches, p.domains))
    ):
        return False
    if not p.domains and p.preferred and not p.required:
        return (
            any(map(matches, p.preferred))
            or c["channels"].get("dense", {}).get("score", 0) >= 0.6
        )
    return (
        not p.domains
        or any(map(matches, p.domains))
        or c["channels"].get("dense", {}).get("score", 0) >= 0.65
    )


@report
def recommend(req: ChatRequest, background=None) -> ChatResponse:
    start = monotonic()
    skills, vec = profile(req.username, req.message)
    skills = req.interests + req.learning or skills
    repo = re.search(r"\brepo:([\w.-]+/[\w.-]+)", req.message)
    lang = re.search(r"\blanguage:([\w+#.-]+)", req.message)
    intent = re.sub(r"(?:repo|language):\S+", "", req.message).strip() or "issues"
    p = plan_search(
        intent,
        skills,
        repo_size=req.repo_size,
        repo=req.repo_full_name or (repo and repo[1]),
        language=req.language or (lang and lang[1]),
        required=req.required,
        excluded=req.excluded,
        difficulty=req.difficulty,
    )
    api = Github(42, 75)
    diag = dict(
        rejections={}, rounds=0, channels=[], verification=[], plan=p.model_dump()
    )
    seen = set()
    live = set()
    cached = set()
    fresh = set()
    output = []
    enrich = []

    def reject(reason):
        diag["rejections"][reason] = diag["rejections"].get(reason, 0) + 1

    def search(query):
        stats = {}
        rows = hybrid_search(
            query,
            vec,
            p.language,
            p.repo,
            p.repo_size,
            req.exclude_repos,
            req.max_age_days,
            limit=100,
            diagnostics=stats,
            adaptive=req.adaptive_weights,
            vector_version=identity(),
        )
        diag["channels"].append(stats)
        return rows

    for round_no in range(2):
        diag["rounds"] = round_no
        query = (
            " ".join(
                p.required + p.domains + skills[:4] + (p.related if round_no else [])
            )
            or "bug help wanted"
        )
        with ThreadPoolExecutor(2) as pool:
            future = pool.submit(discover, api, p, round_no)
            rows = search(query)
            cached.update(c["github_id"] for c in rows if c["github_id"] not in live)
            nodes = future.result()
        new = [n for n in nodes if n["id"] not in live]
        if new:
            fresh.update(n["id"] for n in new if n["id"] not in api.cached_ids)
            live.update(n["id"] for n in new)
            # Fresh cache hits already present at this revision need neither a rewrite nor reranking.

            revisions = {row["github_id"]: row["updated_at"] for row in rows}
            delta = [
                n
                for n in new
                if n["id"] not in api.cached_ids
                or n["id"] not in revisions
                or revisions[n["id"]].timestamp()
                != datetime.fromisoformat(
                    n["updatedAt"].replace("Z", "+00:00")
                ).timestamp()
            ]
            if delta and index_nodes(None, delta, diagnostics=diag):
                rows = search(query)
        candidates = []
        for c in rows:
            if c["github_id"] in seen:
                continue
            if not eligible(c, p):
                if (
                    p.difficulty != "any"
                    and difficulty_from_labels(c["labels"]) != p.difficulty
                ):
                    reject("difficulty")
                elif (
                    p.repo and p.repo.lower() != c["repo_full_name"].lower()
                ) or not fits(c["stars"], p.repo_size):
                    reject("repository")
                else:
                    reject("constraints or low relevance")
                continue
            candidates.append(c)
        ranked = rerank_candidates(candidates, 40, 40, difficulty=p.difficulty)
        limit = req.top_k if p.repo else req.max_per_repo

        def check(c):
            return verify(
                api,
                Selection(
                    repo_full_name=c["repo_full_name"], issue_number=c["issue_number"]
                ),
            )

        checked = 0
        with ThreadPoolExecutor(3) as pool:
            while (
                ranked and checked < 9 and len(output) < req.top_k and api.remaining > 0
            ):
                batch = []
                while ranked and len(batch) < min(
                    3, 9 - checked, req.top_k - len(output)
                ):
                    c = ranked.pop(0)
                    if (
                        sum(x["repo_full_name"] == c["repo_full_name"] for x in output)
                        >= limit
                    ):
                        reject("diversity")
                    else:
                        batch.append(c)
                checked += len(batch)
                for c, (v, n) in zip(batch, pool.map(check, batch)):
                    key = c["github_id"]
                    seen.add(key)
                    diag["verification"].append(v.model_dump(mode="json"))
                    if (
                        n
                        and v.issue_id == key
                        and (
                            n["state"] != "OPEN"
                            or n["assignees"]["nodes"]
                            or c["title"] != n["title"]
                            or c["body"] != n["body"]
                            or c["comment_count"] != n["comments"]["totalCount"]
                            or c["labels"] != [x["name"] for x in n["labels"]["nodes"]]
                        )
                    ):
                        enrich.append(n)
                    if v.status != "verified_actionable" or key != v.issue_id:
                        reject(
                            v.status
                            if key == v.issue_id
                            else "identity or verification failure"
                        )
                        continue
                    if (
                        sum(x["repo_full_name"] == c["repo_full_name"] for x in output)
                        >= limit
                    ):
                        reject("diversity")
                        continue
                    r = n["repository"]
                    c.update(
                        stars=r["stargazerCount"],
                        primary_language=(r["primaryLanguage"] or {}).get("name"),
                        title=n["title"],
                        body=n["body"],
                        labels=[x["name"] for x in n["labels"]["nodes"]],
                    )
                    if not eligible(c, p):
                        reject("changed constraints")
                        continue
                    with connection() as conn:
                        count("sql")
                        conn.execute(
                            "UPDATE issues SET last_verified_at=now() WHERE github_id=%s AND updated_at=%s",
                            (key, n["updatedAt"]),
                        )
                    result = {
                        k: c[k]
                        for k in [
                            "github_id",
                            "repo_full_name",
                            "issue_number",
                            "title",
                            "labels",
                            "stars",
                            "final_score",
                            "dimensions",
                            "estimated_difficulty",
                            "channels",
                        ]
                    }
                    text = " ".join(
                        [
                            n["title"],
                            n["body"] or "",
                            *c["labels"],
                            c["primary_language"] or "",
                        ]
                    ).lower()

                    def matches(items, text=text):
                        return [
                            t
                            for t in items
                            if re.search(
                                r"(?<!\w)" + re.escape(t.lower()) + r"(?!\w)", text
                            )
                        ]

                    matched = matches(skills)
                    result.update(
                        technologies=list(
                            dict.fromkeys(
                                filter(None, [c["primary_language"], *matched])
                            )
                        ),
                        matched_skills=matched,
                        matched_terms=matches(p.domains + p.required),
                        estimated_difficulty=difficulty_from_labels(c["labels"]),
                        issue_url=n["url"],
                        verification=v.model_dump(mode="json"),
                        provenance=[
                            name
                            for name, ids in [
                                ("github_search", fresh),
                                ("search_cache", live - fresh),
                                ("postgres", cached),
                            ]
                            if key in ids
                        ],
                    )
                    output.append(result)
        if len(output) >= req.top_k:
            break
    if background and enrich:
        from src.ingestion.jobs import enrich_verified

        background.add_task(enrich_verified, enrich)
    diag["enrichment_queued"] = len(enrich) if background else 0
    output.sort(key=lambda x: -x["final_score"])
    diag.update(
        live=len(fresh),
        search_cache=len(live - fresh),
        cached=len(cached),
        unique=len(live | cached),
        api_errors=api.errors,
        search_cache_hits=api.hits,
        latency_ms=round((monotonic() - start) * 1000),
    )
    notice = (
        "GitHub discovery incomplete. Cached candidates were also checked. "
        if api.errors
        else ""
    )
    if diag["channels"][-1].get("dense_unavailable"):
        notice += "Dense embeddings unavailable. Using BM25 only. "
        diag["degraded"] = "bm25_only"
    elif diag.get("ingestion_embedding_error"):
        notice += "New issue embeddings unavailable. New issues can match lexically. "
        diag["degraded"] = "partial_embeddings"
    elif output and all(set(x["channels"]) == {"bm25"} for x in output):
        diag["degraded"] = "lexical_matches"
        notice += "Only BM25 matches qualified. "
    diag["size_rejected"] = len(api.size_rejected)
    if api.errors or (
        not output
        and any(
            any(t.endswith(("Error", "Timeout")) for t in v["uncertainty"])
            for v in diag["verification"]
        )
    ):
        empty = "GitHub checks were incomplete. Retry shortly or check API limits."
    elif seen:
        empty = "No candidate passed live availability and filter checks. Try another topic or repository."
    elif diag["rejections"].get("difficulty"):
        empty = "No matching difficulty labels. Try any difficulty or another topic."
    elif api.size_rejected or diag["rejections"].get("repository"):
        empty = (
            "Repository filters excluded matches. Try a different size or repository."
        )
    elif p.repo:
        empty = "No matching issues in this repository. Check owner/name or continue indexing."
    else:
        empty = "No candidates matched. Try fewer keywords or broader filters."
    reply = notice + (
        "\n".join(
            f"{x['repo_full_name']}#{x['issue_number']} {x['title']}" for x in output
        )
        or empty
    )
    return ChatResponse(
        reply=reply,
        recommendations=output,
        diagnostics=diag,
        tool_calls_executed=[
            "profile",
            "plan",
            "github_search",
            "hybrid_search",
            "rerank",
        ]
        + (["verify"] if seen else [])
        + (["expand"] if diag["rounds"] else []),
    )


def run_agent_turn(username, user_prompt, reset_history=False, repo_size="any"):
    response = recommend(
        ChatRequest(username=username, message=user_prompt, repo_size=repo_size)
    )
    return response.reply, response.tool_calls_executed
