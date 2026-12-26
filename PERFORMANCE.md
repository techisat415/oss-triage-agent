# Retrieval performance and indexing

## Measurements

The baseline used V2 at 52e194b with the existing local psycopg binary installation. The workload was `asyncio timeout`, size Any, no profile. Cold means the first call in a fresh Python process. Warm calls followed immediately in the same process. Database and upstream caches were not flushed. Times are wall-clock milliseconds. GitHub, embedding and SQL counts are per call and exclude setup and transaction control. SQL counts include channel queries. The driver instrumentation records calls to Cursor.execute.

| Workload | Samples per version | Before p50 | After p50 | Before p95 | After p95 | GitHub before → after | Embeddings before → after | SQL before → after |
|---|---:|---:|---:|---:|---:|---|---|---|
| Neon hybrid retrieval, warm | 20 | 1625.5 | 534.5 | 4481 | 2277 | 0 → 0 | 0 → 0 | 3 → 3 |
| Full live recommendation, warm | 5 | 2471 | 1682 | — | — | 3 → 2 | 0 → 0 | 69 → 4–5 |

| First call, one per version | Before | After | GitHub before → after | Embeddings before → after | SQL before → after |
|---|---:|---:|---|---|---|
| Neon hybrid retrieval | 2971 | 3743 | 0 → 0 | 1 → 1 | 3 → 3 |
| Full live recommendation, empty local index | 8059 | 6977 | 6 → 6 | 2 → 2 | 69 → 11 |

The median averages the middle two observations for even sample counts. p95 uses nearest rank. Five chat samples are insufficient for meaningful tail estimates. Cold Neon was slower in this run. The query embedding took 662 ms before and 1644 ms after. These short runs used live services with variable network delays and some overlapping test activity. They cannot isolate causality or predict production performance.

The read workload used the configured Neon database in read-only queries, returning 50 rows per call. Full recommendation used real GitHub and Gemini with independent disposable PostgreSQL databases to keep writes off Neon. Both cold requests discovered 30 unique issues and returned one verified result. All warm requests returned one verified result. The final warm sample spent 1601 ms of 1637 ms in availability checks. Fresh verification stays mandatory. This is not an end-to-end Neon chat benchmark or a relevance study.

## Query plans and decisions

- Neon held 1,300 issues and 878 embeddings. Two standalone connection opens took 645 and 514 ms. The initial EXPLAIN ANALYZE measured 5.52 ms for the production dense query and 27.82 ms for BM25. The latter used issue_terms_gin and a sequential scan for count and mean length. Keeping exact corpus statistics avoids drift.
- PostgreSQL preferred sorting over a sequential scan for the simple nearest-neighbor query. In a separate comparison without the repository join, forcing HNSW with ef_search 200 took 280.02 ms versus 4.91 ms for exact retrieval with identical top-100 membership. One sample cannot establish comparative speed at scale. The application keeps exact filtering and the existing index.
- Chat and indexing have independent connection pools with maxima of six and two per process. Dense and lexical queries overlap. Changed documents are batch embedded outside transactions. A page uses set-based JSONB upserts. Repeated results skip unchanged documents and avoid the second ranking pass when nothing changed.
- Issue searches use a 60-second freshness window. Cache misses perform live discovery concurrently with PostgreSQL. Insufficient verified choices trigger one expansion. Changed details found during verification are refreshed after the response. Availability itself is checked on every recommendation. Commit-pinned contribution files can be reused.
- A live prometheus/prometheus job fetched 50 issues in 3.4 seconds. A concurrent chat returned one result in 6.4 seconds and a duplicate submission returned the existing job ID. The browser then observed 100 more issues in 10.4 seconds, with additional pages remaining. No embeddings were created for those historical pages.

## Reproduce

Run from the repository root with the configured services and credentials. Read and explain modes make no database changes. Chat requires the disposable test server described in the README and writes real public data to it. Use a fresh test database for each empty-index run. The script uses temporary in-process timing wrappers and should be run as a standalone command.

```sh
python -m scripts.profile_v2 read 21
python -m scripts.profile_v2 explain
python -m scripts.profile_v2 hnsw
DATABASE_URL=postgresql://postgres:local_test@127.0.0.1:55439/postgres python -m scripts.profile_v2 chat 6
```

Read the first JSON line separately. For subsequent lines use wall_ms and sum sql, bm25 and dense for statement counts. Missing counters are zero. The hnsw command sets planner flags only within its transaction. Inspect plan output to confirm which index the server chose.
