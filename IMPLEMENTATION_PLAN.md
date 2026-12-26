# V2 implementation plan

The original chat loop trusts model tool ordering, searches only stored issues and generates a plan automatically. Sync reads open issues only. SQL uses fts_doc instead of search_tsv. The UI drops Any. The asyncio / any baseline failed at configured database DNS resolution. Use a disposable pgvector database and deterministic fixtures.

|Phase|Files and design|Acceptance|
|---|---|---|
|1|db, sync_worker, schemas, UI, hybrid_search|Additive migration, incremental all-state cursor, stable embedding inputs and explicit sizes|
|2|ingestion/live, sync_worker|Bounded typed GitHub searches and shared node indexing outside seed list|
|3|retrieval, db|Incremental technical postings, corpus BM25 and cosine RRF with common filters|
|4|profile_ingestor, skills|Cache evidence-specific vectors and select by intent|
|5|reranker, verification|Interpretable features and fresh fail-closed GitHub checks|
|6|retrieval/code|Lazy pinned map, parser spans, test and dependency expansion with hybrid scores|
|7|agent schemas and planning|Validate source slices and targets independently, retry once then abstain|
|8|loop, tools, API, static, docs|Concurrent discovery, same-request ranking, verified choices and separate planning endpoint|

## Execution log

1. Applied init and migration together in a rollback fixture. Three tests passed including closure and assignment without re-embedding.

2. GraphQL returns repository metadata with each issue. Apply star limits locally since issue search lacks star filtering. Four tests passed.

3. Six tests passed including both SQL channels and FTS baseline. Exact filtered cosine avoids HNSW post-filter loss for small corpora.

4. Seven tests passed. JSONB preserves legacy vectors and caches unchanged project evidence. Manifest extraction starts with package.json.

5. Eight tests passed. Unknown API results or ambiguous claims prevent verification. Discussion volume is no longer a penalty.

6. Ten tests passed after adding the missing Python grammar. Parsed deep symbols in eight languages and bounded reads on a 503-file fixture. GraphQL documents parse syntactically.

7. Eleven tests passed including false paths, IDs, symbols, snippets, revisions, ranges and repeated invalid drafts. Commands are derived separately and always unverified.

Integration checks. The original V1 schema accepted the migration twice and retained the fixture issue and hash. Added an independent profile retrieval channel and kept the BM25 and dense weights equal by default.

Live experiment. Gemini initially returned service errors, then generated invalid references. Constraining IDs in the response schema and deriving edit targets from cited spans yielded a validated live plan with twelve evidence spans. No repository code was executed.

8. Eighteen tests passed with the disposable PostgreSQL server. FastAPI returned a previously unseen issue in the same request, merged duplicate sources and handled discovery failure. JavaScript syntax passed node --check. Live discovery returned 30 unique issues and one verified selection in 6.876 seconds on a single request. This is a smoke test only.

Final review. Nineteen tests passed after covering Any for background discovery and avoiding duplicate legacy GIN indexes. Rechecked the live GitHub profile query and typed recommendation output successfully. Python compileall, Ruff F checks and git diff --check passed.

Documentation. README includes the architecture diagram and local commands. KNOWN_LIMITATIONS records deployment, API, verification and evaluation boundaries.
