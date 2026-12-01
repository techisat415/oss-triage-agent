from __future__ import annotations
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from src.config import settings

_embedder: SentenceTransformer | None = None

def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder

def hybrid_search(
    query: str,
    profile_vec: list[float] | None = None,
    language: str | None = None,
    max_age_days: int | None = None,
    limit: int = 50,
) -> list[dict]:
    embedder = get_embedder()
    # BGE v1.5 recommends a query instruction prefix for asymmetric retrieval
    query_vec = embedder.encode(
        f"Represent this sentence for searching relevant passages: {query}",
        normalize_embeddings=True,
    ).tolist()
    ref_vec = profile_vec if profile_vec is not None else query_vec

    filters = ["i.state = 'OPEN'", "i.has_linked_pr = FALSE"]
    params: dict = {
        "query_vec": query_vec,
        "ref_vec": ref_vec,
        "query_text": query,
        "limit": limit,
    }

    if language:
        filters.append("LOWER(r.primary_language) = LOWER(%(language)s)")
        params["language"] = language
    if max_age_days is not None:
        filters.append("i.created_at >= NOW() - (%(max_age_days)s || ' days')::interval")
        params["max_age_days"] = max_age_days

    where_clause = " AND ".join(filters)

    sql = f"""
    WITH filtered_issues AS (
        SELECT i.*, r.primary_language, r.stars
        FROM issues i
        JOIN repositories r ON i.repo_full_name = r.full_name
        WHERE {where_clause}
    ),
    vector_candidates AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector) AS rank
        FROM filtered_issues
        ORDER BY embedding <=> %(query_vec)s::vector
        LIMIT 100
    ),
    lexical_candidates AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, plainto_tsquery('english', %(query_text)s)) DESC) AS rank
        FROM filtered_issues
        WHERE search_tsv @@ plainto_tsquery('english', %(query_text)s)
        ORDER BY ts_rank_cd(search_tsv, plainto_tsquery('english', %(query_text)s)) DESC
        LIMIT 100
    )
    SELECT
        f.id,
        f.repo_full_name,
        f.issue_number,
        f.title,
        f.body,
        f.labels,
        f.comment_count,
        f.maintainer_replied,
        f.primary_language,
        f.created_at,
        (COALESCE(1.0 / (60 + v.rank), 0.0) + COALESCE(1.0 / (60 + l.rank), 0.0)) AS rrf_score,
        (1.0 - (f.embedding <=> %(ref_vec)s::vector)) AS profile_similarity
    FROM filtered_issues f
    LEFT JOIN vector_candidates v ON f.id = v.id
    LEFT JOIN lexical_candidates l ON f.id = l.id
    WHERE v.id IS NOT NULL OR l.id IS NOT NULL
    ORDER BY rrf_score DESC
    LIMIT %(limit)s;
    """

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [desc.name for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]