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
DO $$
BEGIN
 IF NOT EXISTS (
   SELECT 1 FROM pg_index i
   JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=i.indkey[0]
   JOIN pg_class c ON c.oid=i.indexrelid
   JOIN pg_am am ON am.oid=c.relam
   WHERE i.indrelid='issues'::regclass AND a.attname='search_tsv'
     AND am.amname='gin' AND i.indisvalid AND i.indpred IS NULL
 ) THEN
   CREATE INDEX idx_v2_search_tsv ON issues USING gin(search_tsv);
 END IF;
END $$;

ALTER TABLE issues ADD COLUMN IF NOT EXISTS terms jsonb,
 ADD COLUMN IF NOT EXISTS doc_len integer;
CREATE OR REPLACE FUNCTION issue_terms() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE doc text;
BEGIN
 IF TG_OP='UPDATE' AND old.terms IS NOT NULL AND
   (old.title, old.labels, old.repo_full_name, old.body) IS NOT DISTINCT FROM
   (new.title, new.labels, new.repo_full_name, new.body) THEN
   RETURN new;
 END IF;
 doc := repeat(new.title || ' ',3) || coalesce(array_to_string(new.labels,' '),'') || ' ' ||
        new.repo_full_name || ' ' || coalesce(new.body,'');
 SELECT coalesce(jsonb_object_agg(term,tf),'{}'),coalesce(sum(tf),0)
 INTO new.terms,new.doc_len FROM (
 SELECT lower(m[1]) term,count(*) tf FROM regexp_matches(doc,'([[:alnum:]_]+([.+#/-]+[[:alnum:]_]+)*[+#]*)','g') m
 GROUP BY 1) t;
 RETURN new;
END $$;
CREATE OR REPLACE TRIGGER lexical BEFORE INSERT OR UPDATE OF title,labels,body,repo_full_name ON issues
 FOR EACH ROW EXECUTE FUNCTION issue_terms();
UPDATE issues SET title=title WHERE terms IS NULL;
CREATE INDEX IF NOT EXISTS issue_terms_gin ON issues USING gin(terms);

-- Existing columns remain untouched. Backfill writes only the companion tables.
CREATE TABLE IF NOT EXISTS issue_vectors (
 github_id text REFERENCES issues(github_id),
 model_key text NOT NULL,
 source_hash text NOT NULL,
 input_hash text NOT NULL,
 embedding vector NOT NULL CHECK (vector_dims(embedding) IN (768,1024)),
 PRIMARY KEY (github_id,model_key)
);
CREATE INDEX IF NOT EXISTS issue_vectors_qwen_cosine ON issue_vectors
 USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
 WHERE vector_dims(embedding)=1024 AND
 model_key='Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3:1024:left:1024:v1:ce6303397d97e861';

CREATE TABLE IF NOT EXISTS profile_vectors (
 username text REFERENCES developer_profiles(username),
 model_key text NOT NULL,
 source_updated_at timestamptz NOT NULL,
 input_hash text NOT NULL,
 embedding vector NOT NULL CHECK (vector_dims(embedding) IN (768,1024)),
 clusters jsonb NOT NULL,
 PRIMARY KEY (username,model_key)
);
CREATE INDEX IF NOT EXISTS profile_vectors_qwen_cosine ON profile_vectors
 USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
 WHERE vector_dims(embedding)=1024 AND
 model_key='Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3:1024:left:1024:v1:ce6303397d97e861';
ALTER TABLE developer_profiles ADD COLUMN IF NOT EXISTS legacy_clusters jsonb;
