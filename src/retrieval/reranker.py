from datetime import datetime, timezone

def rerank_candidates(
    candidates: list[dict],
    top_k: int = 10,
    max_per_repo: int = 1,
) -> list[dict]:
    if not candidates:
        return []

    max_rrf = max(float(c["rrf_score"]) for c in candidates) or 1.0
    now = datetime.now(timezone.utc)

    for c in candidates:
        norm_rrf = float(c["rrf_score"]) / max_rrf
        profile_sim = max(0.0, float(c["profile_similarity"]))

        # Actionability signals
        action_bonus = 0.0
        if c["maintainer_replied"]:
            action_bonus += 0.15

        labels_lower = {lbl.lower() for lbl in (c["labels"] or [])}
        if labels_lower & {"good first issue", "help wanted", "bug"}:
            action_bonus += 0.10

        # Penalize bike-shedding / design-heavy threads (>15 comments)
        comments = c["comment_count"]
        debate_penalty = 0.25 if comments > 15 else (0.10 if comments > 8 else 0.0)

        # Slight freshness boost for issues < 30 days old
        age_days = (now - c["created_at"]).days
        freshness_bonus = 0.08 if age_days <= 30 else 0.0

        c["final_score"] = round(
            (0.45 * norm_rrf) + (0.35 * profile_sim) + action_bonus + freshness_bonus - debate_penalty,
            4,
        )

    scored_candidates = candidates
    scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)

    diverse_results = []
    repo_counts: dict[str, int] = {}
    for item in scored_candidates:
        repo = item["repo_full_name"]
        if repo_counts.get(repo, 0) >= max_per_repo:
            continue
        diverse_results.append(item)
        repo_counts[repo] = repo_counts.get(repo, 0) + 1
        if len(diverse_results) >= top_k:
            break

    return diverse_results
    # return candidates[:top_k]


if __name__ == "__main__":
    from src.retrieval.hybrid_search import hybrid_search

    results = hybrid_search("memory leak or goroutine deadlock in scrape loop", language="Go")
    ranked = rerank_candidates(results, top_k=5)
    for r in ranked:
        print(
            f"[{r['final_score']:.3f}] {r['repo_full_name']}#{r['issue_number']} "
            f"(comments={r['comment_count']}, maint={r['maintainer_replied']}) -> {r['title']}"
        )