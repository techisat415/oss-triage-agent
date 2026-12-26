from __future__ import annotations

import json
from functools import lru_cache
from time import monotonic

import numpy as np

from src.config import settings
from src.database import connection
from src.embeddings import Unavailable, digest, dimensions, identity
from src.ingestion.live import terms
from src.ingestion.manifests import project_skills
from src.performance import count, measured
from src.retrieval.hybrid_search import get_embedder, tokens
from src.vector_store import save_profile


def clusters(user, previous=(), encode=True):
    out = []
    for r in (user.get("repositories") or {}).get("nodes", []):
        if r.get("isPrivate"):
            continue
        topics = [t["topic"]["name"] for t in r["repositoryTopics"]["nodes"]]
        lang = (r["primaryLanguage"] or {}).get("name")
        tech, domains = project_skills(r, topics)
        if not tech:
            continue
        out.append(
            dict(
                id=r["nameWithOwner"],
                domain=" ".join(domains or topics[:2]) or lang or tech[0],
                domains=domains,
                technologies=tech,
                evidence=r.get("description") or r["nameWithOwner"],
                recent=r.get("pushedAt"),
                kind="project",
                confidence=0.65 if topics or len(tech) > 1 else 0.25,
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

    for c in out:
        c["text"] = " ".join([c["domain"], *c["technologies"], c["evidence"]])[:700]
    return encode_clusters(out, previous) if encode else out


def encode_clusters(out, previous=(), background=False):
    old = {
        c["text"]: c["vector"]
        for c in previous
        if c.get("model") == identity() and "vector" in c
    }
    missing = []
    for c in out:
        c["model"] = identity()
        if c["text"] in old:
            c["vector"] = old[c["text"]]
        else:
            missing.append(c)
    if missing:
        for c, v in zip(
            missing,
            get_embedder().encode_documents(
                [x["text"] for x in missing], background=background
            ),
        ):
            c["vector"] = v.tolist()
    return out


def select(items, query):
    q = set(terms(query))

    vec = None
    if q and any(
        c.get("model") == identity() and len(c.get("vector", [])) == dimensions()
        for c in items
    ):
        try:
            vec = get_embedder().encode_query(query)
        except Exception:
            pass

    def score(c):
        lexical = len(q.intersection(tokens(c["text"])))
        if (
            vec is not None
            and c.get("model") == identity()
            and len(c.get("vector", [])) == dimensions()
        ):
            v = np.asarray(c["vector"])
            return lexical + max(
                0,
                float(
                    np.dot(v, vec) / max(np.linalg.norm(v) * np.linalg.norm(vec), 1e-9)
                ),
            )
        return lexical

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


def profile_input(skills, prefs):
    return f"Skills: {', '.join(skills or [])}. {prefs.get('summary', '')}"


def source_clusters(prefs):
    return [
        {k: v for k, v in item.items() if k not in ("model", "vector")}
        for item in (prefs.get("clusters") or [])
        if item.get("text")
    ]


def profile_hash(skills, prefs):
    return digest(
        json.dumps(
            [profile_input(skills, prefs), source_clusters(prefs)], sort_keys=True
        )
    )


def encode_profile(skills, prefs, previous=(), background=False):
    vector = (
        get_embedder()
        .encode_documents([profile_input(skills, prefs)], background=background)[0]
        .tolist()
    )
    return vector, encode_clusters(source_clusters(prefs), previous, background)


def persist_profile(name, skills, prefs):
    import redis
    from psycopg.types.json import Jsonb

    from src.ingestion.profile_ingestor import redis_client

    with connection() as c:
        old = c.execute(
            "SELECT clusters FROM profile_vectors WHERE username=%s AND model_key=%s",
            (name, identity()),
        ).fetchone()
    error = None
    try:
        vec, items = encode_profile(skills, prefs, old[0] if old else [])
    except Exception as exc:
        error = str(exc) if isinstance(exc, Unavailable) else "embedding_unavailable"
    with connection() as c, c.transaction():
        stamp = c.execute(
            """INSERT INTO developer_profiles(username,skills,preferences_json,updated_at)
            VALUES(%s,%s,%s,clock_timestamp()) ON CONFLICT(username) DO UPDATE SET
            skills=excluded.skills,preferences_json=excluded.preferences_json,updated_at=excluded.updated_at,
            legacy_clusters=coalesce(developer_profiles.legacy_clusters,developer_profiles.preferences_json->'clusters')
            RETURNING updated_at""",
            (name, skills, Jsonb(prefs)),
        ).fetchone()[0]
        if not error:
            save_profile(c, name, stamp, profile_hash(skills, prefs), vec, items)
    load_profile.cache_clear()
    try:
        # Invalidate both provider snapshots. Never load unversioned V1/V2 cache entries.
        redis_client.delete(
            *(
                cache_key_for(name, identity(provider))
                for provider in ("local", "gemini")
            )
        )
    except redis.RedisError:
        pass
    return error


def cache_key_for(name, key):
    return "dev_profile:v3:" + digest(settings.database_url + key + name)


@lru_cache(128)
def load_profile(username, database, bucket, key):
    import redis

    from src.ingestion.profile_ingestor import redis_client

    cache = cache_key_for(username, key)
    try:
        cached = redis_client.get(cache)
        if cached:
            obj = json.loads(cached)
            if obj["model"] == key:
                return obj["row"]
    except (redis.RedisError, ValueError, KeyError, TypeError):
        pass
    with connection() as conn:
        count("sql")
        row = conn.execute(
            """SELECT p.skills,v.clusters,v.embedding::text FROM developer_profiles p
        LEFT JOIN profile_vectors v ON p.username=v.username AND v.source_updated_at=p.updated_at
        AND v.model_key=%s AND vector_dims(v.embedding)=%s WHERE p.username=%s""",
            (key, dimensions(), username),
        ).fetchone()
    if row and row[2]:
        try:
            redis_client.setex(cache, 300, json.dumps(dict(model=key, row=row)))
        except redis.RedisError:
            pass
    return row


@measured("profile")
def profile(username, query):
    row = load_profile(
        username, settings.database_url, int(monotonic() // 30), identity()
    )
    if not row:
        return [], None
    selected = select(
        [
            x
            for x in (row[1] or [])
            if x.get("model") == identity() and len(x.get("vector", [])) == dimensions()
        ],
        query,
    )
    if not selected:
        return row[0], json.loads(row[2]) if row[2] else None
    return personalization(selected)


def personalization(selected):
    # Interleave technologies to expose more than one project in broad searches.
    tech = list(
        dict.fromkeys(
            c["technologies"][i]
            for i in range(max(len(c["technologies"]) for c in selected))
            for c in selected
            if len(c["technologies"]) > i
        )
    )
    return tech, np.average(
        [c["vector"] for c in selected],
        axis=0,
        weights=[c["confidence"] for c in selected],
    ).tolist()
