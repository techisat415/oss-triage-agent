from __future__ import annotations
import hashlib
import json
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from google.genai import types
import redis
from src.config import settings
from src.agent.llm import get_gemini_client

_embedder: GeminiEmbedder | None = None
redis_client = redis.from_url(settings.redis_url, decode_responses=True)

SIZE_BOUNDS = {
    "small": (0, 1499),
    "medium": (1500, 15000),
    "large": (15001, None),
    "any": (None, None),
}


class GeminiEmbedder:
    """Drop-in 768-dim embedder using Gemini API with no local PyTorch model."""

    def __init__(self, model: str = "gemini-embedding-001", dims: int = 768):
        self.client = get_gemini_client()
        self.model = model
        self.dims = dims

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.zeros((0, self.dims), dtype=np.float32)

        all_vecs: list[list[float]] = []
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            resp = self.client.models.embed_content(
                model=self.model,
                contents=chunk,
                config=types.EmbedContentConfig(output_dimensionality=self.dims),
            )
            for embedding in resp.embeddings:
                vec = np.array(embedding.values, dtype=np.float32)
                if normalize_embeddings:
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec = vec / norm
                all_vecs.append(vec.tolist())

        arr = np.array(all_vecs, dtype=np.float32)
        return arr[0] if single else arr


def get_embedder() -> GeminiEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = GeminiEmbedder()
    return _embedder


def hybrid_search(
    query: str,
    profile_vec: list[float] | None = None,
    language: str | None = None,
    repo_full_name: str | None = None,
    repo_size: str = "medium",
    exclude_repos: list[str] | None = None,
    max_age_days: int | None = None,
    limit: int = 50,
) -> list[dict]:
    query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
    cache_key = f"emb_cache:{query_hash}"
    cached_vec = redis_client.get(cache_key)
    if cached_vec is not None:
        query_vec = json.loads(cached_vec)
    else:
        embedder = get_embedder()
        query_vec = embedder.encode(
            f"Represent this sentence for searching relevant passages: {query}",
            normalize_embeddings=True,
        ).tolist()
        redis_client.setex(cache_key, 86400, json.dumps(query_vec))
    ref_vec = profile_vec if profile_vec is not None else query_vec

    filters = ["i.state = 'OPEN'", "i.has_linked_pr = FALSE"]
    params: dict = {
        "query_vec": query_vec,
        "ref_vec": ref_vec,
        "query_text": query,
        "limit": limit,
    }

    if repo_full_name:
        filters.append("LOWER(i.repo_full_name) = LOWER(%(repo_full_name)s)")
        params["repo_full_name"] = repo_full_name
    else:
        if language:
            filters.append("LOWER(r.primary_language) = LOWER(%(language)s)")
            params["language"] = language

        if repo_size in SIZE_BOUNDS:
            min_stars, max_stars = SIZE_BOUNDS[repo_size]
            if min_stars is not None:
                filters.append("r.stars >= %(min_stars)s")
                params["min_stars"] = min_stars
            if max_stars is not None:
                filters.append("r.stars <= %(max_stars)s")
                params["max_stars"] = max_stars

    if exclude_repos:
        filters.append("NOT (LOWER(i.repo_full_name) = ANY(%(exclude_repos)s))")
        params["exclude_repos"] = [r.lower() for r in exclude_repos]

    if max_age_days is not None:
        filters.append("i.created_at >= NOW() - (%(max_age_days)s || ' days')::interval")
        params["max_age_days"] = max_age_days

    where_clause = " AND ".join(filters)

    sql = f"""
    WITH dense_candidates AS (
        SELECT
            i.id,
            ROW_NUMBER() OVER (ORDER BY i.embedding <=> %(query_vec)s::vector) AS dense_rank
        FROM issues i
        JOIN repositories r ON i.repo_full_name = r.full_name
        WHERE {where_clause}
        ORDER BY i.embedding <=> %(query_vec)s::vector
        LIMIT 100
    ),
    lexical_candidates AS (
        SELECT
            i.id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(i.search_tsv, plainto_tsquery('english', %(query_text)s)) DESC
            ) AS lexical_rank
        FROM issues i
        JOIN repositories r ON i.repo_full_name = r.full_name
        WHERE {where_clause}
          AND i.search_tsv @@ plainto_tsquery('english', %(query_text)s)
        LIMIT 100
    ),
    rrf_scores AS (
        SELECT
            COALESCE(d.id, l.id) AS issue_id,
            COALESCE(1.0 / (60 + d.dense_rank), 0.0) +
            COALESCE(1.0 / (60 + l.lexical_rank), 0.0) AS rrf_score
        FROM dense_candidates d
        FULL OUTER JOIN lexical_candidates l ON d.id = l.id
    )
    SELECT
        i.id,
        i.repo_full_name,
        i.issue_number,
        i.title,
        i.body,
        i.labels,
        i.comment_count,
        i.maintainer_replied,
        i.created_at,
        r.primary_language,
        r.stars,
        rrf.rrf_score,
        (1.0 - (i.embedding <=> %(ref_vec)s::vector)) AS profile_similarity
    FROM rrf_scores rrf
    JOIN issues i ON rrf.issue_id = i.id
    JOIN repositories r ON i.repo_full_name = r.full_name
    ORDER BY rrf.rrf_score DESC
    LIMIT %(limit)s;
    """

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [desc.name for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]