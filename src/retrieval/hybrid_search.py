from __future__ import annotations

import re

from psycopg.rows import dict_row

from src.database import connection
from src.embeddings import Unavailable, dimensions, get_embedder, identity
from src.performance import count, measured, stage
from src.vector_store import issue_sql

SIZE_BOUNDS = {
    "small": (0, 1499),
    "medium": (1500, 15000),
    "large": (15001, None),
    "any": (None, None),
}


def tokens(text):
    return re.findall(r"[\w]+(?:[.+#/-]+[\w]+)*[+#]*", text.lower())


@measured("query_embedding")
def embed_query(text):
    return get_embedder().encode_query(text).tolist()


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
    repo_size="any",
    exclude_repos=None,
    max_age_days=None,
    limit=50,
    *,
    difficulty="any",
    exclude_issue_ids=(),
    dense_limit=100,
    lexical_limit=100,
    weights=None,
    k=60,
    adaptive=False,
    threshold=0.45,
    baseline=False,
    conn=None,
    query_vec=None,
    vector_version=None,
    diagnostics=None,
):
    if (
        query_vec is not None or profile_vec is not None
    ) and vector_version != identity():
        raise ValueError("Vector model mismatch")
    for vector in (query_vec, profile_vec):
        if vector is not None and len(vector) != dimensions():
            raise ValueError("Vector dimension mismatch")
    if diagnostics is not None:
        diagnostics["model"] = identity()
    try:
        vec = query_vec if query_vec is not None else embed_query(query)
    except Exception as exc:
        vec = profile_vec = None
        if diagnostics is not None:
            diagnostics["dense_unavailable"] = (
                str(exc) if isinstance(exc, Unavailable) else "embedding_unavailable"
            )
            diagnostics["mode"] = "bm25_only"
    if adaptive and weights is None:
        weights = (
            {"bm25": 1.4} if re.search(r"[_/#+]|[a-z][A-Z]", query) else {"dense": 1.2}
        )
    lo, hi = SIZE_BOUNDS["any" if repo_full_name else repo_size]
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
    if difficulty != "any":
        from src.retrieval.reranker import DIFFICULTIES

        args["difficulty_tags"] = list(DIFFICULTIES[difficulty])
        filters.append(
            "EXISTS (SELECT 1 FROM unnest(i.labels) tag WHERE trim(replace(lower(tag),'-',' '))=ANY(%(difficulty_tags)s))"
        )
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
    if exclude_issue_ids:
        args["skip_ids"]=list(exclude_issue_ids)
        filters.append("NOT i.github_id=ANY(%(skip_ids)s)")
    if exclude_repos:
        args["skip"] = [x.lower() for x in exclude_repos]
        filters.append("NOT lower(i.repo_full_name)=ANY(%(skip)s)")
    join, embedding, params = issue_sql()
    args.update(params)
    source = (
        " FROM issues i JOIN repositories r ON r.full_name=i.repo_full_name WHERE "
        + " AND ".join(filters)
    )
    vector_source = source.replace(" WHERE ", join + " WHERE ", 1)
    # Exact filtered scan prevents ANN post-filter starvation.
    dense = f"""WITH eligible AS MATERIALIZED (SELECT i.id,{embedding} AS embedding {vector_source}
      AND {embedding} IS NOT NULL)
      SELECT id,1-(embedding <=> %(vec)s::vector) score FROM eligible
      WHERE 1-(embedding <=> %(vec)s::vector)>=%(min)s ORDER BY score DESC,id LIMIT %(dl)s"""
    lexical = f"""WITH stats AS (SELECT count(*) n,greatest(avg(doc_len),1) av FROM issues),
      hits AS (SELECT id,doc_len,t,(terms->>t)::float tf,count(*) OVER(PARTITION BY t) df
      FROM issues CROSS JOIN unnest(%(terms)s::text[]) t
      WHERE terms ?| %(terms)s::text[] AND terms ? t),
      scores AS (SELECT id,sum(ln(1+(n-df+0.5)/(df+0.5))*tf*2.2/(tf+1.2*(0.25+0.75*doc_len/av))) score
      FROM hits CROSS JOIN stats GROUP BY id)
      SELECT i.id,s.score {source.replace(" WHERE ", " JOIN scores s ON s.id=i.id WHERE ", 1)}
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
            if (
                not dense_rows
                and not channels.get("skill")
                and lexical_rows
                and not baseline
            ):
                diagnostics["mode"] = "bm25_only"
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
                f"""SELECT i.id,i.github_id,i.repo_full_name,i.issue_number,i.title,i.body,i.labels,i.last_synced_at,
            i.comment_count,i.has_linked_pr,i.maintainer_replied,i.created_at,i.updated_at,r.primary_language,r.stars,
            coalesce(1-({embedding} <=> %(ref)s::vector),0) profile_similarity"""
                + vector_source
                + " AND i.id=ANY(%(ids)s)",
                args,
            )
            found = {row["id"]: row for row in rows}
            return [dict(found[i], **s) for i, s in ranked[:limit] if i in found]
