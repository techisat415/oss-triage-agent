"""Replay hand-judged counterexamples through recommend(). No network or DB writes."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from src.agent import loop
from src.agent.verification import Verification
from src.retrieval.hybrid_search import fuse

CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "tests/ranking_cases.json").read_text()
)

SCORES = json.loads(
    Path(__file__)
    .resolve()
    .parents[1]
    .joinpath("tests/ranking_scores.json")
    .read_text()
)


def run(query, rows):
    snapshot = next(x for x in SCORES if x["query"] == query)
    channels = {
        name: sorted(
            ((i, score) for i, score in enumerate(snapshot[name]) if score > minimum),
            key=lambda x: -x[1],
        )
        for name, minimum in (("bm25", 0), ("dense", 0.45), ("skill", 0.55))
    }
    candidates = []
    for i, fusion in fuse(channels, {"skill": 0.35}):
        _, _, title, body, *level = rows[i]
        labels = level or (["easy"] if query.startswith("Beginner") else ["bug"])
        candidates.append(
            dict(
                github_id=str(i),
                issue_number=i + 1,
                repo_full_name=f"fixture/r{i}",
                primary_language="C",
                stars=3000,
                title=title,
                body=body,
                labels=labels,
                maintainer_replied=False,
                comment_count=0,
                created_at=datetime.now(timezone.utc),
                profile_similarity=snapshot["skill"][i],
                **fusion,
            )
        )

    def search(*args, diagnostics, **kwargs):
        diagnostics.update(counts={k: len(v) for k, v in channels.items()})
        return [dict(c) for c in candidates]

    def check(api, s):
        c = next(c for c in candidates if c["issue_number"] == s.issue_number)
        return Verification(
            issue_id=c["github_id"], status="verified_actionable"
        ), dict(
            title=c["title"],
            body=c["body"],
            labels={"nodes": [{"name": x} for x in c["labels"]]},
            repository=dict(primaryLanguage={"name": "C"}, stargazerCount=3000),
            url="fixture",
            state="OPEN",
            comments=dict(nodes=[], totalCount=0),
            assignees=dict(nodes=[]),
            updatedAt=None,
        )

    with (
        patch.object(loop, "profile", return_value=(["React", "Python"], None)),
        patch.object(loop, "hybrid_search", search),
        patch.object(loop, "discover", return_value=[]),
        patch.object(loop, "verify", check),
        patch.object(loop, "connection"),
    ):
        result = loop.recommend(loop.ChatRequest(message=query))
    return [int(i.github_id) for i in result.recommendations], result.diagnostics[
        "performance"
    ]["elapsed_ms"]


def dcg(grades):
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:5]))


# Manual violations of hard technology or difficulty requirements, separate
# from judgments of topical quality (e.g. React docs can still miss state).
VIOLATIONS = {
    "React hooks and state management": {0, 4},
    "Python issues involving machine learning": {2},
    "Beginner issues in React": {0, 2, 4},
}


def main():
    stats = []
    for query, rows in CASES:
        samples = [run(query, rows) for _ in range(7)]
        ids = samples[0][0]
        grades = [rows[i][0] for i in ids]
        stats.append(
            [
                sum(g > 0 for g in grades) / 5,
                dcg(grades) / dcg(sorted([r[0] for r in rows], reverse=True)),
                sum(rows[i][1] for i in ids),
                len(ids),
                sum(i in VIOLATIONS.get(query, set()) for i in ids),
                median(t for _, t in samples),
            ]
        )
        print(query, ids)
    print("P@5 NDCG@5 actionable returned constraint_violations ms")
    print([round(mean(col), 4) for col in zip(*stats, strict=True)])
    print("Violation rate", sum(x[4] for x in stats) / sum(x[3] for x in stats))


if __name__ == "__main__":
    main()
