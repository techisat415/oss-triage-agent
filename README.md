# OSS Triage Agent V2

Search public GitHub issues, verify availability, then select one issue for a source-backed patch proposal. The FastAPI app uses PostgreSQL with pgvector, Redis, Gemini and a vanilla JavaScript dashboard. No repository checkout, test execution or write access to GitHub is needed.

## Upgrade an existing V2 instance

Native deployments now default to **Qwen/Qwen3-Embedding-0.6B** for embeddings. Gemini still provides generation. Existing V2 installations require the additive [embedding migration](db/embeddings.sql) before startup. Keep the existing DATABASE_URL and REDIS_URL. Read the [provider setup, migration, backfill, Docker and evaluation guide](EMBEDDINGS.md) before switching. Redis is required for repository jobs.

## Run locally

Use Python 3.11, libpq, Docker Compose, a GitHub token with public read access and a Gemini API key. Store GITHUB_TOKEN and GEMINI_API_KEY in an untracked .env file. The optional LLM_MODEL and FALLBACK_LLM_MODEL settings select generation models available to your account.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-local.txt
export EMBEDDING_PROVIDER=local
EMBEDDING_OFFLINE=false python -m src.embeddings
docker compose up -d db redis
export DATABASE_URL=postgresql://triage:triage_dev_password@localhost:5432/oss_triage
export REDIS_URL=redis://localhost:6379/0
docker compose exec db pg_isready -U triage -d oss_triage
```

New Compose volumes load [db/init.sql](db/init.sql) automatically. For a pre-existing Compose database, apply db/v2.sql only if upgrading from V1, followed by db/embeddings.sql.

```sh
docker compose exec -T db psql -X -1 -v ON_ERROR_STOP=1 -U triage -d oss_triage < db/v2.sql
docker compose exec -T db psql -X -1 -v ON_ERROR_STOP=1 -U triage -d oss_triage < db/embeddings.sql
```

For an existing V2 external pgvector database use `psql "$DATABASE_URL" -X -1 -v ON_ERROR_STOP=1 -f db/embeddings.sql`. Schedule the term-count backfill during low traffic. It updates rows and builds an index. Keep existing volumes. An optional `python -m src.ingestion.reembed --provider local` backfills existing sources. New live matches can be embedded during discovery.

```sh
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs). Profile sync is optional. Select Any to search across all star counts. Select Create patch plan on a verified issue to fetch pinned source and generate a plan. Copy Patch JSON copies the latest grounded response.

## Architecture

```mermaid
flowchart TD
  P[GitHub profile and preferences] --> S[Project and merged PR vectors]
  S --> Q[Typed query planner]
  X[Local Qwen or Gemini provider] --> S
  X --> I
  X --> E
  X --> H
  U[POST /chat] --> Q
  Q --> L[GitHub issue and active repository search]
  Q --> C[Interactive pool and parallel BM25 and cosine]
  J[POST /repos/sync] --> K[Redis job record and repository lease]
  K --> W[Two local indexing workers]
  W --> DB[Background pool and bulk upserts]
  DB --> C
  W --> K
  UI[Dashboard polling] --> K
  V -->|Changed issue details| DB
  L --> I[Deduplicate and index by GitHub node ID]
  C --> H[BM25 and cosine RRF]
  I --> H
  S --> H
  H --> R[Personalized reranking]
  R --> V[Fresh GitHub availability checks]
  V -->|Insufficient results, once| L
  V --> A[Verified choices]
  A -->|User selection| B[POST /patch-plan]
  B --> D[Reverify and pin default branch SHA]
  D --> M[Lazy tree and Tree-sitter symbols]
  M --> E[Path, symbol, BM25, semantic, tests and references]
  E --> G[Structured proposal]
  G --> T[Validate evidence and targets]
  T -->|One repair| G
  T --> O[Grounded plan or abstention]
```

## API

- POST /chat accepts the existing username and message fields. The default size is medium. Small covers 0–1,499 stars, medium 1,500–15,000, and large 15,001 or more. Size applies even with a target repository. Use structured fields for hard constraints. The response includes reply, tool_calls_executed, recommendations and diagnostics.
- POST /patch-plan accepts repo_full_name and issue_number. Status is grounded or abstained. Inspect verification, evidence, patch_plan, test_commands and limitations before acting.
- POST /profile/github ingests github_username with optional auto_sync_repos. POST /repos/sync accepts owner, name and max_pages. Call again to continue a large sync. POST /repos/discover accepts languages, tiers, per_language and sync_batch_size. GET /health checks process availability.

```sh
curl -s http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"username":"default_dev","message":"asyncio timeout","language":"Python","repo_size":"any","interests":["FastAPI"],"learning":["Redis"],"excluded":["Django"],"top_k":3}'
```

Use a returned issue identifier in the second request.

```sh
curl -s http://localhost:8000/patch-plan -H 'Content-Type: application/json' \
  -d '{"repo_full_name":"OWNER/REPO","issue_number":123}'
```

Additional request controls include required, repo_full_name, exclude_repos, max_age_days, difficulty, max_per_repo and adaptive_weights. Provenance distinguishes github_search, search_cache and postgres. Verification always uses fresh calls. An empty response can indicate insufficient evidence, quota exhaustion or strict filters. Inspect diagnostics for rejection counts and channel scores.

## Indexing and progress

POST /repos/sync returns a job_id and status. GET /repos/jobs/{job_id} returns queued, running, completed or failed, stage, fetched, processed, skipped, embedded, queued_at, started_at, completed_at, elapsed_seconds and error. Duplicate active submissions reuse the job ID. POST /repos/jobs/{job_id}/retry creates a fresh attempt for a failed job. Completion covers the requested page budget. If has_more is true, Index Repo resumes from the saved cursor. Processed counts saved changes. Skipped includes unchanged results. Embedded counts generated vectors.

The dashboard polls every 1.5 seconds and pauses after five minutes or a network error. Check status resumes polling. Stop waiting cancels the browser request. For chat and patch plans, send a unique X-Request-ID and poll GET /progress/{request_id} for active stages on that process. Completed timings appear in diagnostics.performance for chat and performance for plans and jobs. Durations are cumulative per stage and overlap across threads. Do not sum them to estimate wall time.

## Retrieval and operating costs

[Issue retrieval](src/retrieval/hybrid_search.py) keeps PostgreSQL full-text search available with baseline=True. A GIN-indexed JSONB histogram stores case-folded technical terms with triple title frequency. The trigger tokenizes only changed documents in linear input time plus index maintenance. PostgreSQL avoids a separate index service and keeps updates transactional. BM25 uses k1=1.2 and b=0.75 with document frequency, count and average length across all indexed issues. Each query scans N lengths and checks Q terms against matching documents, then ranks matching rows. No corpus retokenization occurs.

Filtered cosine search scans eligible model-matched vectors (1,024 local or 768 Gemini) exactly to avoid losing results to HNSW post-filtering. The cosine HNSW index remains available. RRF adds weight / (60 + rank) for each present channel. Dense and BM25 default to weight 1, with a separate 0.35 profile channel when available. Channel limits, weights, smoothing and thresholds are function arguments. Opt-in adaptive weighting boosts technical identifiers or semantic queries. The seven reranking dimensions are heuristic scores.

[Code retrieval](src/retrieval/code.py) uses immutable Git trees and blobs. It parses up to 13 selected files, ranks up to 64 spans and supplies up to 12 evidence spans within 24,000 source characters. Tests and configuration have reserved slots. Tree, blob, parsed-span and embedding caches are process-local. A GitHub request budget limits retries and expansion. Search permits 42 calls and planning permits 28. Generation can retry once with validation feedback.

## Tests

Install the optional analysis dependencies below for full unittest discovery. Set GITHUB_TOKEN to a dummy value for offline tests and use a dedicated disposable PostgreSQL database with pgvector. Integration tests create schemas there. Omitting TRIAGE_TEST_DB skips database tests.

```sh
docker run --rm -d --name triage-v2-tests -p 127.0.0.1:55439:5432 -e POSTGRES_PASSWORD=local_test pgvector/pgvector:pg16
docker run --rm -d --name triage-v2-test-redis -p 127.0.0.1:56389:6379 redis:7-alpine
docker exec triage-v2-tests pg_isready -U postgres
DATABASE_URL=postgresql://postgres:local_test@127.0.0.1:55439/postgres TRIAGE_TEST_DB=1 REDIS_URL=redis://localhost:56389/0 TRIAGE_TEST_REDIS=1 GITHUB_TOKEN=dummy python -m unittest discover
docker stop triage-v2-tests triage-v2-test-redis
```

See [implementation notes](IMPLEMENTATION_PLAN.md), [known limitations](KNOWN_LIMITATIONS.md) and [change history](CHANGELOG.md).

### Offline data science analysis

The optional `ds_modeling/` module reads the existing PostgreSQL `issues` table and the
offline replay JSON without changing ingestion, service dependencies, or the retrieval
benchmark. Install the separate analysis dependencies and run it from the repository root:

```bash
pip install -r requirements.txt -r requirements-ds.txt
python -m ds_modeling.run_all
```

Set `DATABASE_URL` to the application database URL before running. The CLI invokes the
existing replay evaluator and writes its per-query Dense, lexical/BM25-style, and RRF scores,
ranks, and hit@5/hit@10 outcomes to `retrieval_per_query.parquet`; paired tests and
isotonic-calibrated retrieval risk/coverage are computed from those rows. This evaluator
uses the configured embedding provider. Tabular issue data is split chronologically
at configurable quantiles (`DS_TRAIN_FRACTION`, `DS_VALIDATION_FRACTION`), and repository
history smoothing and artifact paths are configurable with `DS_*` variables in
`ds_modeling/config.py`. Generated summaries, cohort slices, Parquet data, and plots are
written under `ds_modeling/artifacts/` and are gitignored.

The stored issue schema has no resolution timestamp, so resolution-time survival analysis
is skipped unless `DS_SURVIVAL_DATA` points to CSV or Parquet containing `duration_days`
and `event_observed` columns. Optional `text_*`, `metadata_*`, and `profile_*` covariates
are used for Cox-model modality ablations. Retrieval metrics are recorded from the existing
replay evaluator without changing its ranking calculations.
