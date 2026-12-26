"""Real-service benchmark. Chat mode writes only to an explicitly disposable local database."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import psycopg

from src.agent.loop import ChatRequest, recommend
from src.config import settings
from src.retrieval.hybrid_search import embed_query, get_embedder, hybrid_search

mode = sys.argv[1]
if mode == "chat":
    if settings.database_url not in (
        "postgresql://postgres:local_test@127.0.0.1:55439/finalperf",
        "postgresql://postgres:local_test@127.0.0.1:55439/postgres",
    ):
        raise ValueError("Use disposable benchmark DB")
    with psycopg.connect(settings.database_url) as c:
        if not c.execute("select to_regclass('issues')").fetchone()[0]:
            c.execute(Path("db/init.sql").read_text())
stats = Counter()


def wrap(cls, name, label):
    original = getattr(cls, name)

    def measured(*args, **kwargs):
        start = time.monotonic()
        try:
            return original(*args, **kwargs)
        finally:
            key = label(*args, **kwargs) if callable(label) else label
            stats[key] += 1
            stats[key + "_ms"] += round((time.monotonic() - start) * 1000)

    setattr(cls, name, measured)


def stage(cur, sql, *args, **kw):
    return (
        "dense"
        if "eligible AS" in str(sql)
        else "bm25"
        if "stats AS" in str(sql)
        else "sql"
    )


wrap(psycopg.Cursor, "execute", stage)
wrap(
    httpx.Client,
    "send",
    lambda self, request, **kw: (
        "github" if request.url.host == "api.github.com" else "other_http"
    ),
)
wrap(get_embedder().client.models.__class__, "embed_content", "embedding")
query = "asyncio timeout"
if mode == "explain":
    vec = embed_query(query)
    with psycopg.connect(settings.database_url) as c:

        class Explain:
            def execute(self, sql, args):
                plan = c.execute(
                    "EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) " + sql, args
                ).fetchone()[0][0]

                def walk(n):
                    return [n.get("Index Name", n["Node Type"])] + [
                        s for child in n.get("Plans", []) for s in walk(child)
                    ]

                print(plan["Execution Time"], walk(plan["Plan"]))
                return c.execute(sql, args)

            def cursor(self, **kwargs):
                return c.cursor(**kwargs)

        hybrid_search(query, repo_size="any", conn=Explain(), query_vec=vec)
        Explain().execute(
            "SELECT id FROM issues WHERE state='OPEN' AND cardinality(assignees)=0 ORDER BY embedding <=> %s::vector LIMIT 100",
            (vec,),
        )
elif mode in ("read", "chat"):
    for i in range(int(sys.argv[2])):
        stats.clear()
        t = time.monotonic()
        if mode == "chat":
            result = recommend(ChatRequest(message=query, repo_size="any", top_k=1))
            stats.update(
                results=len(result.recommendations),
                live=result.diagnostics["live"],
                errors=len(result.diagnostics["api_errors"]),
            )
            stats["performance"] = result.diagnostics.get("performance")
        elif mode == "read":
            stats.update(results=len(hybrid_search(query, repo_size="any")))
        print(
            json.dumps(dict(stats, wall_ms=round(1000 * (time.monotonic() - t)))),
            flush=True,
        )

if mode == "hnsw":
    with psycopg.connect(settings.database_url) as c:
        vec = embed_query(query)
        sql = """SELECT i.id FROM issues i
        WHERE state='OPEN' AND cardinality(assignees)=0 AND embedding IS NOT NULL
        AND 1-(embedding <=> %s::vector)>=0.45 ORDER BY embedding <=> %s::vector LIMIT 100"""

        def plan():
            rows = c.execute(
                "EXPLAIN (ANALYZE,FORMAT JSON) " + sql, (vec, vec)
            ).fetchone()[0][0]
            print(
                rows["Execution Time"], "uses HNSW", "idx_issues_embedding" in str(rows)
            )
            return set(c.execute(sql, (vec, vec)).fetchall())

        c.execute("SET LOCAL enable_indexscan=off")
        exact = plan()
        c.execute("SET LOCAL enable_indexscan=on")
        c.execute("SET LOCAL enable_seqscan=off")
        c.execute("SET LOCAL enable_sort=off")
        c.execute("SET LOCAL hnsw.ef_search=200")
        approximate = plan()
        print("counts", len(exact), len(approximate), len(exact & approximate))
