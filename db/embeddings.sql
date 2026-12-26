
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
