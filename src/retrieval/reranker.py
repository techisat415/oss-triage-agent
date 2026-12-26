import re
from datetime import datetime, timezone

from src.performance import measured

DEFAULT = dict(
    query=0.5,
    skill=0.1,
    actionability=0.18,
    clarity=0.05,
    difficulty=0.05,
    friendliness=0.05,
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


def actionability(c, beginner=False):
    body = re.sub(r"<!--.*?-->", " ", c.get("body") or "", flags=re.S)
    text = " ".join([c.get("title", ""), body, *c["labels"]])
    positive = []
    caution = []

    def has(pattern):
        return re.search(pattern, text, re.I)

    if re.search(
        r"(?:steps to reproduce|reproduction|repro steps)\s*[:#]*\s*\S.{12,}",
        body,
        re.I | re.S,
    ):
        positive.append("reproduction steps")
    if re.search(
        r"(?:expected (?:behaviou?r|result)|acceptance criteria|should (?:return|show|prevent|support|allow))\s*[:#]*\s*\S.{8,}",
        body,
        re.I | re.S,
    ):
        positive.append("expected behavior or acceptance criteria")
    if (
        re.search(
            r"\b(?:add|fix|implement|replace|prevent|remove|support|handle|update)\s+\S+\s+\S+",
            text,
            re.I,
        )
        and len(body.split()) >= 6
    ):
        positive.append("a specific change request")
    if has(r"\b(?:tracking issue|umbrella|epic|tracking|roadmap)\b"):
        caution.append("potentially broad scope")
    if has(
        r"\b(?:needs? (?:discussion|decision|design)|awaiting (?:feedback|decision)|open questions?|undecided|design discussion)\b"
    ):
        caution.append("unresolved design questions")
    if has(
        r"\b(?:needs? (?:more )?(?:info|information|repro)|awaiting reproduction|cannot reproduce)\b"
    ):
        caution.append("missing diagnostic information")
    elif (
        "bug" in map(str.lower, c["labels"]) and not positive and len(body.split()) < 12
    ):
        caution.append("limited reproduction detail")
    guidance = False
    for comment in c.get("comments", []):
        if comment.get("authorAssociation") not in {"MEMBER", "OWNER", "COLLABORATOR"}:
            continue
        message = comment["body"]
        if re.search(
            r"\b(?:please wait|hold off|postpone|do not start|wait until|not ready)\b",
            message,
            re.I,
        ):
            caution.append("maintainer requested a pause")
        if re.search(
            r"\b(?:please (?:add|change|update|test|implement)|start (?:with|in)|go ahead|please proceed)\b",
            message,
            re.I,
        ):
            guidance = True
    if guidance:
        positive.append("maintainer guidance")
    caution = list(dict.fromkeys(caution))
    value = (
        0.28
        + 0.2 * len(positive)
        + 0.08 * bool(set(map(str.lower, c["labels"])) & {"confirmed", "help wanted"})
    )
    if beginner:
        value += 0.12 * guidance + 0.09 * bool(positive) - 0.1 * (not positive)
    value -= 0.23 * len(caution)
    if "maintainer requested a pause" in caution:
        value = 0
    return dict(score=max(0, min(1, value)), positive=positive, cautions=caution)


def explanation(c, skills):
    hits = c["relevance"]["matches"]
    phrases = [
        f"“{h['text']}”" if h["text"].lower() == term else f"{term} (“{h['text']}”)"
        for term, h in hits.items()
    ]
    parts = []
    if phrases:
        parts.append("The issue describes " + ", ".join(phrases[:4]) + ".")
    if skills:
        parts.append("Matches your experience with " + ", ".join(skills[:3]) + ".")
    if not parts:
        parts.append("Selected by similarity to your search and filters.")
    signals = c["actionability"]
    if signals["positive"]:
        parts.append("Includes " + " and ".join(signals["positive"][:2]) + ".")
    if signals["cautions"]:
        parts.append(
            "Scope may need confirmation (" + ", ".join(signals["cautions"]) + ")" + "."
        )
    elif not signals["positive"]:
        parts.append("Implementation scope is unclear.")
    return " ".join(parts)


@measured("reranking")
def rerank_candidates(
    candidates: list[dict], top_k=10, max_per_repo=1, weights=None, difficulty="any"
):
    maximum = max((float(c["rrf_score"]) for c in candidates), default=1) or 1
    for c in candidates:
        labels = set(map(str.lower, c["labels"] or []))
        c["actionability"] = actionability(c, difficulty == "beginner")
        c["estimated_difficulty"] = difficulty_from_labels(labels)
        easy = c["estimated_difficulty"] == "beginner"
        age = (datetime.now(timezone.utc) - c.get("updated_at", c["created_at"])).days
        relevance = c.get("relevance", {})
        query = c.get("query_base", float(c["rrf_score"]) / maximum)
        c["query_base"] = query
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
            actionability=c["actionability"]["score"],
            clarity=min(1, len(c["actionability"]["positive"]) / 2),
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
        c["contributions"] = {
            k: c["dimensions"][k] * v for k, v in (weights or DEFAULT).items()
        }
        c["final_score"] = sum(c["contributions"].values())
    out = []
    for c in sorted(candidates, key=lambda c: -c["final_score"]):
        if sum(x["repo_full_name"] == c["repo_full_name"] for x in out) < max_per_repo:
            out.append(c)
        if len(out) >= top_k:
            break
    return out
