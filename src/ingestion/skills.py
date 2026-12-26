from __future__ import annotations

import json
from functools import lru_cache
from time import monotonic

import numpy as np

from src.config import settings
from src.database import connection
from src.ingestion.live import terms
from src.performance import count, measured
from src.retrieval.hybrid_search import get_embedder, tokens


def clusters(user, previous=()):
    out = []
    for r in (user.get("repositories") or {}).get("nodes", []):
        if r.get("isPrivate"):
            continue
        topics = [t["topic"]["name"] for t in r["repositoryTopics"]["nodes"]]
        lang = (r["primaryLanguage"] or {}).get("name")
        deps = []
        try:
            pkg = json.loads((r.get("manifest") or {}).get("text") or "{}")
            deps = list(pkg["dependencies"])[:12]
        except (ValueError, KeyError, TypeError):
            pass
        tech = ([lang] if lang else []) + topics + deps
        if not tech:
            continue
        out.append(
            dict(
                id=r["nameWithOwner"],
                domain=" ".join(topics[:2]) or lang or deps[0],
                technologies=tech,
                evidence=r.get("description") or r["nameWithOwner"],
                recent=r.get("pushedAt"),
                kind="project",
                confidence=0.65 if topics or deps else 0.25,
            )
        )
    for pr in (user.get("pullRequests") or {}).get("nodes", []):
        r = pr["repository"]
        if not r or r.get("isPrivate"):
            continue
        lang = (r["primaryLanguage"] or {}).get("name")
        out.append(
            dict(
                id=pr["url"],
                domain=pr["title"],
                technologies=[lang] if lang else [],
                evidence=pr["url"],
                recent=pr["mergedAt"],
                kind="merged",
                confidence=0.9,
            )
        )
    old = {c["text"]: c["vector"] for c in previous}
    missing = []
    for c in out:
        c["text"] = " ".join([c["domain"], *c["technologies"], c["evidence"]])[:700]
        if c["text"] in old:
            c["vector"] = old[c["text"]]
        else:
            missing.append(c)
    if missing:
        for c, v in zip(missing, get_embedder().encode([x["text"] for x in missing])):
            c["vector"] = v.tolist()
    return out


def select(items, query):
    q = set(terms(query))

    def score(c):
        return len(q.intersection(tokens(c["text"])))

    ranked = sorted(
        items,
        key=lambda c: (score(c), c["confidence"], c["recent"] or ""),
        reverse=True,
    )
    if ranked and score(ranked[0]):
        ranked = [c for c in ranked if score(c)]
    chosen = []
    for c in ranked:
        if not any(x["domain"] == c["domain"] for x in chosen):
            chosen.append(c)
    return chosen[:3]


@lru_cache(128)
def load_profile(username, database, bucket):
    import redis

    from src.ingestion.profile_ingestor import redis_client

    try:
        cached = redis_client.get("dev_profile:" + username)
        if cached:
            obj = json.loads(cached)
            if obj.get("clusters"):
                return (obj.get("skills", []), obj, None)
    except (redis.RedisError, ValueError):
        pass
    with connection() as conn:
        count("sql")
        row = conn.execute(
            "SELECT skills,preferences_json,profile_embedding::text FROM developer_profiles WHERE username=%s",
            (username,),
        ).fetchone()
    return row


@measured("profile")
def profile(username, query):
    row = load_profile(username, settings.database_url, int(monotonic() // 30))
    if not row:
        return [], None
    selected = select(row[1].get("clusters", []), query)
    if not selected:
        return row[0], json.loads(row[2]) if row[2] else None
    return personalization(selected)


def personalization(selected):
    # Interleave technologies to expose more than one project in broad searches.
    tech = list(
        dict.fromkeys(
            c["technologies"][i]
            for i in range(4)
            for c in selected
            if len(c["technologies"]) > i
        )
    )
    return tech, np.average(
        [c["vector"] for c in selected],
        axis=0,
        weights=[c["confidence"] for c in selected],
    ).tolist()
