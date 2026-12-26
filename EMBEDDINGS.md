# Embedding operations

## Provider configuration

The native default is local. The lightweight Docker image defaults to Gemini. Select one provider per process and restart after changing settings. The Gemini generation client still handles structured query refinement, ambiguous verification and patch planning. Local embeddings remove embedding API usage, not all network usage. Keep GITHUB_TOKEN and GEMINI_API_KEY in the existing untracked .env. See [.env.example](.env.example) for non-secret settings.

| Variable | Native default | Purpose |
|---|---|---|
| EMBEDDING_PROVIDER | local | local or gemini |
| EMBEDDING_DEVICE | auto | Prefer Apple MPS. cpu forces CPU. mps permits CPU fallback. |
| EMBEDDING_BATCH_SIZE | 4 | Local inference batch limit |
| EMBEDDING_MAX_LENGTH | 1024 | Local token limit including query instruction |
| EMBEDDING_REVISION | 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 | Immutable Qwen model revision |
| EMBEDDING_OFFLINE | true | Use only cached local weights. Set false once for download. |

## Native Apple Silicon or CPU setup

Run these commands from the project root in a Python 3.11 or 3.12 environment. Use the same account and Hugging Face cache for setup and serving.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-local.txt
export EMBEDDING_PROVIDER=local
EMBEDDING_OFFLINE=false python -m src.embeddings
EMBEDDING_OFFLINE=true python -m src.embeddings
```

If the pinned snapshot is already cached, only the offline command is needed. It reports device, dimension and norm. To verify CPU operation run `EMBEDDING_DEVICE=cpu python -m src.embeddings`. On systems without libpq install `python -m pip install 'psycopg[binary]'`.

## Schema and optional backfill

Fresh database initialization includes the new objects. On an existing V2 database apply [db/embeddings.sql](db/embeddings.sql) once before serving this version. The migration creates two empty companion tables, two partial HNSW indexes and a nullable field for retaining legacy cluster data. It performs no issue or profile backfill. Use an exported DATABASE_URL pointing at the intended database. The Python commands also read .env if DATABASE_URL isn't exported.

```sh
psql "$DATABASE_URL" -X -1 -v ON_ERROR_STOP=1 -f db/embeddings.sql
```

For Docker Compose the equivalent is:

```sh
docker compose exec -T db psql -X -1 -v ON_ERROR_STOP=1 -U triage -d oss_triage < db/embeddings.sql
```

Backfill is a separate write operation. Run it only against a database where those writes are intended. It reads stored text, including closed issues, and never fetches GitHub content. Its default is local regardless of the serving provider.

```sh
python -m src.ingestion.reembed --provider local --max-batches 1
python -m src.ingestion.reembed --provider local
```

Each successful batch commits independently. Stop with Ctrl-C and rerun the same unrestricted command. A keyset scan checks source and input hashes, skipping unchanged matches. Profiles and their skill clusters are saved together. The JSON output reports scanned, skipped, written, conflicts and batches. Concurrent source edits can cause conflicts. Rerun to catch them. Backfill never overwrites the original 768-dimensional columns. The CLI runs in a separate process with its own model copy. Run it before serving on memory-constrained machines.

```sh
EMBEDDING_PROVIDER=local python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

To use Gemini embeddings install just requirements.txt and set EMBEDDING_PROVIDER=gemini. Only the explicit `--provider gemini` option requests remote embeddings during backfill. This consumes quota.

## Isolation and degradation

- Issue retrieval joins on stable GitHub ID, provider key, vector dimensions and source hash. The exact Gemini V2 tag is accepted only by the matching Gemini provider. Untagged historic vectors remain stored and excluded. Generic pgvector columns accommodate both widths. Partial HNSW indexes cover the default pinned Qwen configuration only. Custom revisions use exact filtered search and should receive their own partial indexes if ANN is enabled later.
- Profile vectors are selected by username, source timestamp, dimensions and provider key. Cluster reuse requires matching input text and model. Redis profile snapshots use a separate versioned namespace. A profile refresh preserves the original cluster array in legacy_clusters. Backfill leaves existing profile rows untouched.
- The provider caches up to 2,048 normalized vectors per process using model revision, dimension, preprocessing, role and content hash. Issue, skill, profile and code inputs are documents. Queries receive a retrieval instruction. Code spans stay in revision-aware process memory. Identical path and snippet inputs can reuse a vector across commits while the source citations remain pinned.
- Workers share one lazy provider per configuration. Local batches execute serially with priority for interactive requests between batches. Switching devices within Qwen retains the same model identity. No error switches providers. A missing local model triggers a short retry cooldown.
- Gemini 429 responses with daily quota markers stop new embedding requests until the next Pacific midnight in that process. Other 429s pause new requests for 60 seconds. Cached results can still be used. These limits are per process and reset on restart. Generation uses a separate client.
- If query encoding fails, diagnostics.degraded reports bm25_only. A failed document batch still saves lexical text. Jobs report failure and preserve their retry cursor. Profile onboarding returns embedding_error while persisting source skills. Live discovery and mandatory GitHub verification continue.

## Docker

The default image keeps PyTorch and sentence-transformers optional. Use the local build for CPU inference. Linux containers on macOS cannot use native MPS. Set DATABASE_URL and REDIS_URL in the runtime env file to addresses reachable from the container. Use a dedicated cache volume.

```sh
docker build -t oss-triage:gemini .
docker run --rm --env-file .env -e EMBEDDING_PROVIDER=gemini -p 127.0.0.1:8000:8000 oss-triage:gemini

docker build --build-arg LOCAL_EMBEDDINGS=true -t oss-triage:qwen .
docker run --rm --env-file .env -v triage-models:/root/.cache/huggingface \
  -e EMBEDDING_PROVIDER=local -e EMBEDDING_OFFLINE=false oss-triage:qwen python -m src.embeddings
docker run --rm --env-file .env -v triage-models:/root/.cache/huggingface \
  -e EMBEDDING_PROVIDER=local -e EMBEDDING_OFFLINE=true -p 127.0.0.1:8000:8000 oss-triage:qwen
```

## Reproducible dense-only evaluation

Use separate processes to compare the same replay dataset and K. The second command makes real billable or quota-consuming calls. Run it after quota recovery.

```sh
python -m src.evals.embeddings --provider local --k 10
python -m src.evals.embeddings --provider gemini --k 10
```

Check dataset digests and sample counts match. Each query combines contributor languages with up to five prior-work descriptions. The issue linked to that sample is the single relevance judgment. The corpus deduplicates GitHub IDs. Recall@K is the fraction of targets retrieved by K, MRR averages reciprocal rank across the full corpus, and NDCG@K discounts the target by log2(rank + 1). Latency includes query encoding and ranking after warmup. Throughput measures document encoding. Peak RSS measures the Python process, not total GPU or remote service memory.

A 29-query, 29-document Apple Silicon MPS run with the pinned default revision measured Recall@10 0.690, MRR 0.325 and NDCG@10 0.396. Median latency was 26.6 ms, p95 was 31.0 ms, throughput was 8.32 documents/s, initialization plus warmup took 7.15 s and peak RSS was 1,698 MiB. The environment used torch 2.16.0 and sentence-transformers 6.3.0. A separate four-item CPU smoke run confirmed the fallback path. No Gemini quality or throughput measurement was made during quota exhaustion. This small replay does not measure end-to-end recommendation or code retrieval quality.
