"""Shared SQL for online and offline embedding writes."""

from psycopg.types.json import Jsonb

from src.embeddings import GEMINI, LEGACY, dimensions, identity
from src.performance import count


def issue_sql():
    # Only explicitly tagged V2 Gemini data is eligible for legacy reads.
    key = identity()
    expr = "ev.embedding"
    if key == GEMINI:
        expr = "coalesce(ev.embedding,CASE WHEN i.embedding_version=%(legacy)s THEN i.embedding END)"
    join = """ LEFT JOIN issue_vectors ev ON ev.github_id=i.github_id
        AND ev.model_key=%(model)s AND ev.source_hash=i.content_hash
        AND vector_dims(ev.embedding)=%(dims)s """
    return join, expr, dict(model=key, legacy=LEGACY, dims=dimensions())


def save_issues(conn, rows):
    if not rows:
        return 0
    count("sql")
    return conn.execute(
        """INSERT INTO issue_vectors(github_id,model_key,source_hash,input_hash,embedding)
        SELECT v.github_id,%s,v.source_hash,v.input_hash,v.embedding FROM
        jsonb_to_recordset(%s) v(github_id text,source_hash text,input_hash text,embedding vector)
        JOIN issues i ON i.github_id=v.github_id AND i.content_hash=v.source_hash
        ORDER BY v.github_id
        ON CONFLICT (github_id,model_key) DO UPDATE SET
        source_hash=excluded.source_hash,input_hash=excluded.input_hash,embedding=excluded.embedding""",
        (identity(), Jsonb(rows)),
    ).rowcount


def save_profile(conn, name, stamp, hash_value, vector, clusters):
    count("sql")
    return conn.execute(
        """INSERT INTO profile_vectors(username,model_key,source_updated_at,input_hash,embedding,clusters)
        SELECT username,%s,updated_at,%s,%s::vector,%s FROM developer_profiles
        WHERE username=%s AND updated_at=%s
        ON CONFLICT(username,model_key) DO UPDATE SET source_updated_at=excluded.source_updated_at,
        input_hash=excluded.input_hash,embedding=excluded.embedding,clusters=excluded.clusters""",
        (identity(), hash_value, vector, Jsonb(clusters), name, stamp),
    ).rowcount
