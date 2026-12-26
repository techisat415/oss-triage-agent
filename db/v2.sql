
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
