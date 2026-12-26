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
from src.retrieval.relevance import assess_relevance
from src.retrieval.reranker import (
    difficulty_from_labels,
    explanation,
    rerank_candidates,
)


def eligible(c, p):
    return rejection(c, p) is None


def rejection(c, p):
    text = " ".join(
        [
            c["title"],
            c["body"] or "",
            *c["labels"],
        ]
    ).lower()
    words = set(tokens(text))

    def matches(t):
        return t.lower() in words or bool(
            re.search(r"(?<![\w+#])" + re.escape(t.lower()) + r"(?![\w+#])", text)
        )

    if (
        not all(
            matches(t) or t.lower() == (c["primary_language"] or "").lower()
            for t in p.required
        )
        or any(
            matches(t) or t.lower() == (c["primary_language"] or "").lower()
            for t in p.excluded
        )
        or (p.repo and p.repo.lower() != c["repo_full_name"].lower())
    ):
        return "explicit_constraint"
    if p.language and (c["primary_language"] or "").lower() != p.language.lower():
        return "technology"
    if not fits(c["stars"], p.repo_size):
        return "repository_size"
    if p.difficulty != "any" and difficulty_from_labels(c["labels"]) != p.difficulty:
        return "difficulty"
    dense = c["channels"].get("dense", {}).get("score", 0)
    reason = assess_relevance(c, p)
    if reason:
        return reason
    if (
        not (p.domains or p.required or p.language or p.repo)
        and p.preferred
        and not any(
            matches(t) or t.lower() == (c["primary_language"] or "").lower()
            for t in p.preferred
        )
        and dense < 0.6
    ):
        return "low_relevance"
    return None


@report
def recommend(req: ChatRequest, background=None) -> ChatResponse:
    start = monotonic()
    skills, vec = profile(req.username, req.message)
    preferences = req.interests + req.learning or skills
    repo = re.search(r"\brepo:([\w.-]+/[\w.-]+)", req.message)
    lang = re.search(r"\blanguage:([\w+#.-]+)", req.message)
    intent = re.sub(r"(?:repo|language):\S+", "", req.message).strip() or "issues"
    p = plan_search(
        intent,
        preferences,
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
    excluded_ids = set(req.exclude_issue_ids)
    seen = set()
    live = set()
    cached = set()
    fresh = set()
    output = []
    enrich = []

    diag["retrieval_rounds"] = []
    diag["decisions"] = []
    rejected = set()

    def reject(reason, key):
        if key in round_rejected:
            return
        round_rejected.add(key)
        if key in rejected:
            reason = "duplicate"
        rejected.add(key)
        for counts in (current["rejections"], diag["rejections"]):
            counts[reason] = counts.get(reason, 0) + 1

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
            exclude_issue_ids=excluded_ids,
            difficulty=p.difficulty,
            adaptive=req.adaptive_weights,
            vector_version=identity(),
        )
        diag["channels"].append(stats)
        return rows

    for round_no in range(3):
        if round_no and (
            api.remaining <= 0 or monotonic() >= api.deadline or len(seen) >= 18
        ):
            break
        if (
            round_no == 2
            and not ranked
            and not any(api.cursors.get(q) for q in p.queries)
        ):
            break
        diag["rounds"] = round_no
        current = dict(round=round_no + 1, rejections={}, sent=0, verified=0)
        round_rejected = set()
        diag["retrieval_rounds"].append(current)
        before_size = api.size_rejected.copy()
        before_diff = api.difficulty_rejected.copy()
        base = p.required + p.domains or (
            [p.language] if p.language else [] if p.repo else preferences[:4]
        )
        query = " ".join(base + (p.related if round_no else [])) or "bug help wanted"
        with ThreadPoolExecutor(2) as pool:
            future = pool.submit(discover, api, p, round_no)
            if round_no < 2:
                rows = search(query)
            cached.update(c["github_id"] for c in rows if c["github_id"] not in live)
            nodes = future.result()
        for key in api.size_rejected - before_size:
            reject("repository_size", key)
        for key in api.difficulty_rejected - before_diff:
            reject("difficulty", key)
        new = [n for n in nodes if n["id"] not in live and n["id"] not in excluded_ids]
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
        current.update(
            discovered=len(new),
            retrieved=len(rows),
            channels=diag["channels"][-1]["counts"],
        )
        candidates = []
        for c in rows:
            key = c["github_id"]
            if key in seen or key in excluded_ids:
                reject("duplicate", key)
                continue
            reason = rejection(c, p)
            if reason:
                if key not in rejected:
                    diag["decisions"].append(
                        dict(
                            id=key,
                            round=round_no + 1,
                            reason=reason,
                            relevance=c.get("relevance"),
                        )
                    )
                reject(reason, key)
                continue
            candidates.append(c)
        ranked = rerank_candidates(candidates, 40, 40, difficulty=p.difficulty)
        # A cached linked PR can be stale. Defer it, but always recheck live.
        ranked.sort(key=lambda row: bool(row.get("has_linked_pr")))
        current["ranked"] = len(ranked)
        current["ranking"] = [
            dict(
                id=c["github_id"],
                score=c["final_score"],
                relevance=c["relevance"],
                actionability=c["actionability"],
                contributions=c["contributions"],
            )
            for c in ranked
        ]
        limit = req.top_k if p.repo else req.max_per_repo

        def check(c):
            return verify(
                api,
                Selection(
                    repo_full_name=c["repo_full_name"], issue_number=c["issue_number"]
                ),
            )

        # When one slot remains, spend up to one batch from round two on
        # already-ranked candidates before fetching and embedding another page.
        checked = 0

        def budget(round_no=round_no):
            if round_no:
                remaining = 18 - sum(r["sent"] for r in diag["retrieval_rounds"][:-1])
                return remaining if round_no == 2 else min(9, remaining)
            return 12 if len(output) == req.top_k - 1 and req.top_k > 1 else 9

        with ThreadPoolExecutor(3) as pool:
            while (
                ranked
                and checked < budget()
                and len(output) < req.top_k
                and monotonic() < api.deadline
                and api.remaining > 0
            ):
                batch = []
                while ranked and len(batch) < min(
                    3, budget() - checked, req.top_k - len(output)
                ):
                    c = ranked.pop(0)
                    if (
                        sum(x["repo_full_name"] == c["repo_full_name"] for x in output)
                        >= limit
                    ):
                        reject("diversity", c["github_id"])
                    else:
                        batch.append(c)
                checked += len(batch)
                current["sent"] += len(batch)
                for c, (v, n) in zip(batch, pool.map(check, batch), strict=True):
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
                        reject("live_verification", key)
                        continue
                    if (
                        sum(x["repo_full_name"] == c["repo_full_name"] for x in output)
                        >= limit
                    ):
                        reject("diversity", c["github_id"])
                        continue
                    r = n["repository"]
                    c.update(
                        comments=n["comments"]["nodes"],
                        stars=r["stargazerCount"],
                        primary_language=(r["primaryLanguage"] or {}).get("name"),
                        title=n["title"],
                        body=n["body"],
                        labels=[x["name"] for x in n["labels"]["nodes"]],
                    )
                    if reason := rejection(c, p):
                        reject(reason, key)
                        continue
                    rerank_candidates([c], difficulty=p.difficulty)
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
                            "relevance",
                            "actionability",
                            "contributions",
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
                        explanation=explanation(c, matched),
                        matched_skills=matched,
                        matched_terms=matches(p.domains + p.required),
                        estimated_difficulty=difficulty_from_labels(c["labels"]),
                        issue_url=n["url"],
                        summary=(n["body"] or "")[:1200],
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
                    current["verified"] += 1
        if len(output) >= req.top_k:
            break
    if background and enrich:
        from src.ingestion.jobs import enrich_verified

        background.add_task(enrich_verified, enrich)
    diag["enrichment_queued"] = len(enrich) if background else 0
    output.sort(key=lambda x: -x["final_score"])
    diag["final_ranking"] = [
        dict(
            id=c["github_id"],
            score=c["final_score"],
            relevance=c["relevance"],
            actionability=c["actionability"],
            contributions=c["contributions"],
        )
        for c in output
    ]
    diag.update(
        live=len(fresh),
        search_cache=len(live - fresh),
        cached=len(cached),
        unique=len(live | cached),
        api_errors=api.errors,
        search_cache_hits=api.hits,
        latency_ms=round((monotonic() - start) * 1000),
    )
    if len(output) < req.top_k:
        if api.errors:
            reason = "GitHub discovery was incomplete."
        elif api.remaining <= 0 or monotonic() >= api.deadline or len(seen) >= 18:
            reason = "Search budget reached."
        elif diag["rejections"].get("live_verification"):
            reason = "Some candidates did not pass live checks."
        elif diag["rejections"].get("diversity"):
            reason = "Other matches reached the per-repository limit."
        else:
            reason = "No more relevant matches met the current filters."
        diag["shortfall"] = reason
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
    elif seen and diag["rejections"].get("live_verification") == len(seen):
        empty = "Relevant candidates were found, but none passed live verification. Try another topic."
    elif (
        diag["rejections"].get("missing_concept")
        or diag["rejections"].get("low_relevance")
        or diag["rejections"].get("technology")
    ):
        empty = "No sufficiently relevant issues were retrieved. Try fewer keywords."
    elif diag["rejections"].get("difficulty") or api.size_rejected:
        empty = "No matches for the selected size and difficulty. Try broader filters."
    elif p.repo:
        empty = "No verified matches in the target repository. Check its name or remove the target."
    elif not live and not cached:
        empty = "No candidates retrieved. Try a different topic."
    else:
        empty = "No verified matches returned. Review your filters."
    diag["retryable"] = bool(api.errors or empty.startswith("GitHub"))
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
