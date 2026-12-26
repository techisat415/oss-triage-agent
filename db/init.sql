CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE repositories (
    id BIGSERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    full_name TEXT UNIQUE NOT NULL,
    primary_language TEXT,
    stars INT DEFAULT 0,
    last_synced_at TIMESTAMPTZ
);

CREATE TABLE issues (
    id BIGSERIAL PRIMARY KEY,
    github_id TEXT UNIQUE NOT NULL,
    repo_full_name TEXT NOT NULL REFERENCES repositories(full_name),
    issue_number INT NOT NULL,
    title TEXT NOT NULL,
    body TEXT,
    labels TEXT[] DEFAULT '{}',
    state TEXT NOT NULL,
    has_linked_pr BOOLEAN DEFAULT FALSE,
    comment_count INT DEFAULT 0,
    maintainer_replied BOOLEAN DEFAULT FALSE,
    content_hash TEXT NOT NULL,
    embedding VECTOR(768),
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(body, '')), 'B')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX idx_issues_embedding ON issues USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_issues_active ON issues (state, has_linked_pr, repo_full_name);

CREATE TABLE developer_profiles (
    username TEXT PRIMARY KEY,
    skills TEXT[] DEFAULT '{}',
    preferences_json JSONB DEFAULT '{}',
    profile_embedding VECTOR(768),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);
ALTER TABLE repositories ADD COLUMN IF NOT EXISTS sync_cursor text,
 ADD COLUMN IF NOT EXISTS sync_since timestamptz,
 ADD COLUMN IF NOT EXISTS sync_started timestamptz;
ALTER TABLE issues ADD COLUMN IF NOT EXISTS assignees text[] DEFAULT '{}',
 ADD COLUMN IF NOT EXISTS last_synced_at timestamptz,
 ADD COLUMN IF NOT EXISTS last_verified_at timestamptz,
 ADD COLUMN IF NOT EXISTS embedding_version text,
 ADD COLUMN IF NOT EXISTS search_tsv tsvector GENERATED ALWAYS AS (
 setweight(to_tsvector('english', coalesce(title,'')), 'A') ||
 setweight(to_tsvector('english', coalesce(body,'')), 'B')) STORED;
CREATE INDEX IF NOT EXISTS idx_v2_search_tsv ON issues USING gin(search_tsv);
