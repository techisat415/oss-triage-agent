from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from google.genai import types
from psycopg.rows import dict_row

from src.agent.llm import get_gemini_client
from src.database import connection
from src.performance import count, measured, stage

_embedder: GeminiEmbedder | None = None

SIZE_BOUNDS = {
    "small": (0, 1499),
    "medium": (1500, 15000),
    "large": (15001, None),
    "any": (None, None),
}


class GeminiEmbedder:
    """Drop-in 768-dim embedder using Gemini API with no local PyTorch model."""

    def __init__(self, model: str = "gemini-embedding-001", dims: int = 768):
        self.client = get_gemini_client()
        self.model = model
        self.dims = dims

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.zeros((0, self.dims), dtype=np.float32)

        all_vecs: list[list[float]] = []
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            count("embedding")
            resp = self.client.models.embed_content(
                model=self.model,
                contents=chunk,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.dims, task_type=task_type
                ),
            )
            for embedding in resp.embeddings:
                vec = np.array(embedding.values, dtype=np.float32)
                if normalize_embeddings:
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec = vec / norm
                all_vecs.append(vec.tolist())

        arr = np.array(all_vecs, dtype=np.float32)
        return arr[0] if single else arr


def get_embedder() -> GeminiEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = GeminiEmbedder()
    return _embedder


def tokens(text):
    return re.findall(r"[\w]+(?:[.+#/-]+[\w]+)*[+#]*", text.lower())


@lru_cache(256)
@measured("query_embedding")
def embed_query(text):
    return get_embedder().encode(text, task_type="RETRIEVAL_QUERY").tolist()


@measured("rrf")
def fuse(channels, weights=None, k=60):
    scores = {}
    for name, rows in channels.items():
        for rank, (key, value) in enumerate(rows, 1):
            d = scores.setdefault(key, {"rrf_score": 0.0, "channels": {}})
            d["channels"][name] = dict(rank=rank, score=float(value))
            d["rrf_score"] += (weights or {}).get(name, 1) / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1]["rrf_score"])


def hybrid_search(
    query,
    profile_vec=None,
    language=None,
    repo_full_name=None,
    repo_size="medium",
    exclude_repos=None,
    max_age_days=None,
    limit=50,
    *,
    dense_limit=100,
    lexical_limit=100,
    weights=None,
    k=60,
    adaptive=False,
    threshold=0.45,
    baseline=False,
    conn=None,
    query_vec=None,
    diagnostics=None,
):
    try:
        vec = query_vec if query_vec is not None else embed_query(query)
    except Exception:
        vec = None
        if diagnostics is not None:
            diagnostics["dense_unavailable"] = True
    if adaptive and weights is None:
        weights = (
            {"bm25": 1.4} if re.search(r"[_/#+]|[a-z][A-Z]", query) else {"dense": 1.2}
        )
    lo, hi = SIZE_BOUNDS[repo_size]
    args = dict(
        q=query,
        terms=list(dict.fromkeys(tokens(query)))[:64],
        vec=vec,
        ref=profile_vec,
        dl=dense_limit,
        ll=lexical_limit,
        min=threshold,
    )
    filters = ["i.state='OPEN'", "cardinality(i.assignees)=0"]
    for key, value, expr in [
        ("lo", lo, "r.stars>=%(lo)s"),
        ("hi", hi, "r.stars<=%(hi)s"),
        ("repo", repo_full_name, "lower(i.repo_full_name)=lower(%(repo)s)"),
        ("lang", language, "lower(r.primary_language)=lower(%(lang)s)"),
        ("age", max_age_days, "i.created_at>=now()-%(age)s*interval '1 day'"),
    ]:
        if value is not None:
            args[key] = value
            filters.append(expr)
    if exclude_repos:
        args["skip"] = [x.lower() for x in exclude_repos]
        filters.append("NOT lower(i.repo_full_name)=ANY(%(skip)s)")
    source = (
        " FROM issues i JOIN repositories r ON r.full_name=i.repo_full_name WHERE "
        + " AND ".join(filters)
    )
    # Exact filtered scan prevents ANN post-filter starvation.
    dense = f"""WITH eligible AS MATERIALIZED (SELECT i.id,i.embedding {source}
      AND i.embedding IS NOT NULL)
      SELECT id,1-(embedding <=> %(vec)s::vector) score FROM eligible
      WHERE 1-(embedding <=> %(vec)s::vector)>=%(min)s ORDER BY score DESC,id LIMIT %(dl)s"""
    lexical = f"""WITH stats AS (SELECT count(*) n,greatest(avg(doc_len),1) av FROM issues),
      hits AS (SELECT id,doc_len,t,(terms->>t)::float tf,count(*) OVER(PARTITION BY t) df
      FROM issues CROSS JOIN unnest(%(terms)s::text[]) t
      WHERE terms ?| %(terms)s::text[] AND terms ? t),
      scores AS (SELECT id,sum(ln(1+(n-df+0.5)/(df+0.5))*tf*2.2/(tf+1.2*(0.25+0.75*doc_len/av))) score
      FROM hits CROSS JOIN stats GROUP BY id)
      SELECT i.id,s.score {source.replace(" WHERE ", " JOIN scores s ON s.id=i.id WHERE ")}
      ORDER BY s.score DESC,i.id LIMIT %(ll)s"""
    if baseline:
        lexical = f"""SELECT i.id,ts_rank_cd(i.search_tsv,plainto_tsquery('english',%(q)s)) score {source}
        AND i.search_tsv @@ plainto_tsquery('english',%(q)s) ORDER BY score DESC,i.id LIMIT %(ll)s"""
    from contextlib import nullcontext

    def run(c, name, sql, params):
        with stage(name):
            count("sql")
            return c.execute(sql, params).fetchall()

    def lexical_query():
        with connection() as db:
            return run(db, "bm25", lexical, args)

    from src.performance import Workers

    with Workers(1) as pool:
        future = pool.submit(lexical_query) if conn is None else None
        with nullcontext(conn) if conn else connection() as c:
            dense_rows = run(c, "dense", dense, args) if vec is not None else []
        lexical_rows = future.result() if future else run(conn, "bm25", lexical, args)
    with nullcontext(conn) if conn else connection() as c:
        channels = {
            "dense": dense_rows,
            "fts" if baseline else "bm25": lexical_rows,
        }
        if profile_vec is not None:
            channels["skill"] = run(
                c,
                "skill",
                dense,
                dict(
                    args,
                    vec=profile_vec,
                    dl=min(dense_limit, 30),
                    min=max(0.55, threshold),
                ),
            )
            weights = {"skill": 0.35, **(weights or {})}
        ranked = fuse(channels, weights, k)
        if diagnostics is not None:
            diagnostics.update(
                counts={name: len(v) for name, v in channels.items()},
                rrf=len(ranked),
                scores={
                    name: [float(s) for _, s in rows] for name, rows in channels.items()
                },
            )
        args["ids"] = [i for i, _ in ranked[:limit]]
        with c.cursor(row_factory=dict_row) as cur, stage("candidate_fetch"):
            count("sql")
            rows = cur.execute(
                """SELECT i.id,i.github_id,i.repo_full_name,i.issue_number,i.title,i.body,i.labels,i.last_synced_at,
            i.comment_count,i.maintainer_replied,i.created_at,i.updated_at,r.primary_language,r.stars,
            coalesce(1-(i.embedding <=> %(ref)s::vector),0) profile_similarity"""
                + source
                + " AND i.id=ANY(%(ids)s)",
                args,
            )
            found = {row["id"]: row for row in rows}
            return [dict(found[i], **s) for i, s in ranked[:limit] if i in found]
