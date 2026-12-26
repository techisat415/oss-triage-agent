from __future__ import annotations

import hashlib
import json

import psycopg
from pgvector.psycopg import register_vector

from src.config import settings
from src.ingestion.sync_worker import VERSION, document
from src.retrieval.hybrid_search import GeminiEmbedder, get_embedder

BATCH_SIZE = 32


def reembed_issues(conn: psycopg.Connection, embedder: GeminiEmbedder) -> int:
    total = 0
    with conn.cursor() as read_cur, conn.cursor() as update_cur:
        read_cur.execute(
            "SELECT id, repo_full_name, title, labels, body FROM issues ORDER BY id"
        )
        while rows := read_cur.fetchmany(BATCH_SIZE):
            texts = [
                document(
                    repo_full_name,
                    dict(
                        title=title,
                        labels=dict(nodes=[dict(name=x) for x in labels or []]),
                        body=body,
                    ),
                )
                for _, repo_full_name, title, labels, body in rows
            ]
            vectors = embedder.encode(
                texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
            ).tolist()
            update_cur.executemany(
                "UPDATE issues SET embedding = %s,embedding_version=%s,content_hash=%s WHERE id = %s",
                [
                    (vector, VERSION, hashlib.sha256(text.encode()).hexdigest(), row[0])
                    for row, vector, text in zip(rows, vectors, texts)
                ],
            )
            conn.commit()
            total += len(rows)
            print(f"[Reembed] Updated {total} issue vectors", flush=True)
    return total


def reembed_profiles(conn: psycopg.Connection, embedder: GeminiEmbedder) -> int:
    total = 0
    with conn.cursor() as read_cur, conn.cursor() as update_cur:
        read_cur.execute(
            "SELECT username, skills, preferences_json FROM developer_profiles ORDER BY username"
        )
        while rows := read_cur.fetchmany(BATCH_SIZE):
            texts = []
            for _, skills, preferences in rows:
                if isinstance(preferences, str):
                    preferences = json.loads(preferences)
                summary = (preferences or {}).get("summary", "")
                texts.append(
                    f"Skills: {', '.join(skills or [])}. Preferences: {summary}"
                )

            vectors = embedder.encode(
                texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
            ).tolist()
            update_cur.executemany(
                "UPDATE developer_profiles SET profile_embedding = %s WHERE username = %s",
                [(vector, row[0]) for row, vector in zip(rows, vectors)],
            )
            conn.commit()
            total += len(rows)
            print(f"[Reembed] Updated {total} developer profile vectors", flush=True)
    return total


def main() -> None:
    embedder = get_embedder()
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        issue_count = reembed_issues(conn, embedder)
        profile_count = reembed_profiles(conn, embedder)
    print(
        f"[Reembed] Complete: {issue_count} issues and {profile_count} profiles updated.",
        flush=True,
    )


if __name__ == "__main__":
    main()
