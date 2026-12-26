import re
from datetime import datetime, timezone

from src.performance import measured

DEFAULT = dict(
    query=0.5,
    skill=0.1,
    actionability=0.1,
    clarity=0.1,
    difficulty=0.05,
    friendliness=0.08,
    freshness=0.07,
)


DIFFICULTIES = {
    "beginner": (
        "good first issue",
        "beginner",
        "easy",
        "beginner friendly",
        "difficulty: easy",
    ),
    "advanced": ("hard", "advanced", "complex", "difficulty: hard"),
}


def difficulty_from_labels(labels):
    tags = {x.lower().replace("-", " ").strip() for x in labels}
    return next(
        (level for level, names in DIFFICULTIES.items() if tags.intersection(names)),
        "unknown",
    )


@measured("reranking")
def rerank_candidates(
    candidates: list[dict], top_k=10, max_per_repo=1, weights=None, difficulty="any"
):
    maximum = max((float(c["rrf_score"]) for c in candidates), default=1) or 1
    for c in candidates:
        labels = set(map(str.lower, c["labels"] or []))
        body = c["body"] or ""
        c["estimated_difficulty"] = difficulty_from_labels(labels)
        easy = c["estimated_difficulty"] == "beginner"
        age = (datetime.now(timezone.utc) - c.get("updated_at", c["created_at"])).days
        relevance = c.get("relevance", {})
        query = float(c["rrf_score"]) / maximum
        if relevance.get("requested"):
            # Profile and repository channels must not count as query evidence.
            query = (
                0.6 * relevance["issue"]
                + 0.35 * max(0, relevance["dense"])
                + 0.05 * relevance["repository"]
            )
        c["dimensions"] = dict(
            query=query,
            skill=min(1, max(0, float(c["profile_similarity"] or 0))),
            actionability=float(bool(labels & {"help wanted", "bug", "confirmed"})),
            clarity=sum(
                bool(re.search(p, body, re.I))
                for p in [
                    "repro|steps",
                    "expected|acceptance",
                    "trace|error|\\.py|\\.ts",
                    "test|actual",
                ]
            )
            / 4,
            difficulty=0.5
            if difficulty == "any"
            else float(difficulty == c["estimated_difficulty"]),
            friendliness=(
                int(bool(c["maintainer_replied"]))
                + int(easy or "help wanted" in labels)
            )
            / 2,
            freshness=1 / (1 + max(0, age) / 90),
        )
        c["final_score"] = sum(
            c["dimensions"][k] * v for k, v in (weights or DEFAULT).items()
        )
    out = []
    for c in sorted(candidates, key=lambda c: -c["final_score"]):
        if sum(x["repo_full_name"] == c["repo_full_name"] for x in out) < max_per_repo:
            out.append(c)
        if len(out) >= top_k:
            break
    return out
