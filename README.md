# OSS Triage Agent

An end-to-end **Live GitHub Issue & Open-Source Triage Agent** that matches developers with real, unblocked, actionable open-source issues based on their GitHub profile and generates schema-validated, code-grounded patch plans.

## Key Features

- **Automated Developer Profiling:** Ingests a developer's GitHub repositories and PR history (`/profile/github`) to infer core languages, frameworks, and domain expertise, storing profile embeddings and preferences in PostgreSQL and Redis.
- **Two-Stage Hybrid Retrieval & Reranking:** Combines dense semantic vector search (`pgvector`) with lexical BM25 matching via Reciprocal Rank Fusion (RRF), followed by personalized reranking across repository size tiers (`Small`, `Medium`, `Large`, `Any`).
- **Live Blocker & Context Verification:** Inspects live GitHub issue threads, recent comments, linked PRs, and repository file trees before recommending an issue—filtering out stale, assigned, or already-resolved issues.
- **3-Hop Fast Agentic Loop:** Executes a deterministic 3-hop tool pipeline (`search_live_issues` -> `inspect_repo_context` -> `generate_patch_plan`) using Gemini tool calling to produce strictly schema-validated JSON patch plans grounded in actual source files.
- **Interactive Web UI:** Dark-mode single-page interface for syncing GitHub profiles, indexing target repositories on demand, inspecting agent tool traces, and copying verified patch plan JSON.

## Architecture

```text
┌───────────────────┐      POST /profile/github       ┌──────────────────────────┐
│   Web Dashboard   │ ──────────────────────────────► │   GitHub Profile Sync    │
│   (index.html)    │      POST /repos/sync           │  & Incremental Ingestor  │
└─────────┬─────────┘                                 └────────────┬─────────────┘
          │ POST /chat                                             │
          ▼                                                        ▼
┌───────────────────┐      Hop 1: search_live_issues  ┌──────────────────────────┐
│   Gemini Agent    │ ──────────────────────────────► │ PostgreSQL (pgvector) +  │
│  3-Hop Tool Loop  │                                 │  BM25 Hybrid Index       │
│  (src/agent/)     │      Hop 2: inspect_repo_context├──────────────────────────┤
│                   │ ──────────────────────────────► │ Live GitHub GraphQL/REST │
│                   │                                 │  (Comments, Tree, Code)  │
│                   │      Hop 3: generate_patch_plan ├──────────────────────────┤
│                   │ ──────────────────────────────► │ Pydantic Schema-Checked  │
└───────────────────┘                                 │  JSON PatchPlan          │
                                                      └──────────────────────────┘
```

## Tech Stack

- **Backend & API:** Python, FastAPI, Pydantic
- **LLM & Embeddings:** Google Gemini API (`google-genai`, 768-dim embeddings)
- **Storage & Search:** PostgreSQL with `pgvector` (dense + BM25 hybrid RRF retrieval), Redis (session chat history & developer memory cache)
- **GitHub Integration:** GitHub GraphQL & REST APIs
- **Frontend:** Vanilla HTML/CSS/JavaScript with live Markdown rendering and tool-call trace inspection

## Project Structure

```text
oss-triage-agent/
├── src/
│   ├── agent/
│   │   ├── llm.py          # Gemini client & fallback generation config
│   │   ├── loop.py         # 3-hop tool execution loop & synthesis formatting
│   │   └── tools.py        # Memory, hybrid issue search, repo inspection & patch plan tools
│   ├── config.py           # Environment & service settings
│   └── main.py             # FastAPI endpoints & static UI serving
├── index.html              # Single-page web dashboard
├── Dockerfile              # Container build configuration
└── requirements.txt        # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.11+
- PostgreSQL with the `pgvector` extension enabled
- Redis server
- A **Gemini API Key** and a **GitHub Personal Access Token**

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/techisat415/oss-triage-agent.git](https://github.com/techisat415/oss-triage-agent.git)
   cd oss-triage-agent
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GITHUB_TOKEN=your_github_personal_access_token
   DATABASE_URL=postgresql://user:password@localhost:5432/oss_triage
   REDIS_URL=redis://localhost:6379/0
   ```

4. **Run the application:**
   ```bash
   uvicorn src.main:app --reload
   ```
   Open `http://localhost:8000` in your browser.

### Docker

```bash
docker build -t oss-triage-agent .
docker run -p 8000:8000 --env-file .env oss-triage-agent
```

## Usage

1. **Sync Your GitHub Profile:** Enter your GitHub username in the top-right bar and click **Sync GitHub Profile** to infer your tech stack and queue relevant repositories for indexing.
2. **Choose Repository Tier or Target Repo:** Select a star-count tier (`Small`, `Medium`, `Large`, or `Any`) in the sidebar, or index a specific `owner/repo` directly.
3. **Run Triage:** Enter a query (e.g., *"Suggest the top 3 actionable issues matching my profile and generate a verified patch plan for the best one"*) and click **Run Triage**.
4. **Inspect Trace & Patch Plan:** Expand **Agent Tool Trace** to view each tool call, review the matched issues and blocker checks, and click **Copy Patch JSON** to export the structured implementation plan.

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
uses the configured Gemini embedding service. Tabular issue data is split chronologically
at configurable quantiles (`DS_TRAIN_FRACTION`, `DS_VALIDATION_FRACTION`), and repository
history smoothing and artifact paths are configurable with `DS_*` variables in
`ds_modeling/config.py`. Generated summaries, cohort slices, Parquet data, and plots are
written under `ds_modeling/artifacts/` and are gitignored.

The stored issue schema has no resolution timestamp, so resolution-time survival analysis
is skipped unless `DS_SURVIVAL_DATA` points to CSV or Parquet containing `duration_days`
and `event_observed` columns. Optional `text_*`, `metadata_*`, and `profile_*` covariates
are used for Cox-model modality ablations. Retrieval metrics are recorded from the existing
replay evaluator without changing its ranking calculations.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/profile/github` | Infer developer skills from GitHub activity and queue repo indexing |
| `POST` | `/repos/sync` | Index open issues for a specific `owner/repo` into PostgreSQL/`pgvector` |
| `POST` | `/chat` | Execute a multi-hop triage and patch-planning turn |
