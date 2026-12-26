"""Resumable DB-only backfill. Each committed batch is its own checkpoint."""

import argparse
import json

from src.config import settings
from src.database import connection
from src.embeddings import digest, get_embedder, identity
from src.ingestion.skills import encode_profile, load_profile, profile_hash
from src.ingestion.sync_worker import document
from src.vector_store import save_issues, save_profile


def backfill(max_batches=None):
    stats = dict(
        model=identity(), scanned=0, skipped=0, written=0, conflicts=0, batches=0
    )

    def report(kind):
        print(json.dumps(dict(stats, stage=kind)), flush=True)

    last = 0
    size = (
        settings.embedding_batch_size if settings.embedding_provider == "local" else 32
    )
    while True:
        with connection(True) as c:
            rows = c.execute(
                """SELECT i.id,i.github_id,i.repo_full_name,i.title,i.labels,left(i.body,2000),
                i.content_hash,v.input_hash,v.source_hash FROM issues i
                LEFT JOIN issue_vectors v ON i.github_id=v.github_id AND v.model_key=%s
                WHERE i.id>%s ORDER BY i.id LIMIT 128""",
                (identity(), last),
            ).fetchall()
        if not rows:
            break
        pending = []
        for last, key, repo, title, labels, body, source, old, old_source in rows:
            text = document(
                repo,
                dict(
                    title=title,
                    body=body,
                    labels=dict(nodes=[dict(name=x) for x in labels or []]),
                ),
            )
            if old == digest(text) and source == old_source:
                stats["skipped"] += 1
                stats["scanned"] += 1
            else:
                pending.append((key, source, text))
        for offset in range(0, len(pending), size):
            batch = pending[offset : offset + size]
            vecs = get_embedder().encode_documents(
                [x[2] for x in batch], background=True
            )
            payload = [
                dict(
                    github_id=k,
                    source_hash=h,
                    input_hash=digest(t),
                    embedding=str(v.tolist()),
                )
                for (k, h, t), v in zip(batch, vecs, strict=True)
            ]
            with connection(True) as c:
                written = save_issues(c, payload)
            stats["scanned"] += len(batch)
            stats["written"] += written
            stats["conflicts"] += len(batch) - written
            stats["batches"] += 1
            report("issues")
            if max_batches and stats["batches"] >= max_batches:
                return stats
        if not pending:
            report("issues")
    last = None
    while True:
        with connection(True) as c:
            rows = c.execute(
                """SELECT p.username,p.skills,p.preferences_json,p.updated_at,v.input_hash,
                v.source_updated_at,v.clusters FROM developer_profiles p
                LEFT JOIN profile_vectors v ON v.username=p.username AND v.model_key=%s
                WHERE %s::text IS NULL OR p.username>%s ORDER BY p.username LIMIT 16""",
                (identity(), last, last),
            ).fetchall()
        if not rows:
            break
        for last, skills, prefs, stamp, old, old_stamp, clusters in rows:
            prefs = prefs or {}
            h = profile_hash(skills, prefs)
            stats["scanned"] += 1
            if h == old and stamp == old_stamp:
                stats["skipped"] += 1
                continue
            vec, items = encode_profile(skills, prefs, clusters or [], background=True)
            with connection(True) as c:
                written = save_profile(c, last, stamp, h, vec, items)
            stats["written"] += written
            stats["conflicts"] += 1 - written
            stats["batches"] += 1
            load_profile.cache_clear()
            report("profiles")
            if max_batches and stats["batches"] >= max_batches:
                return stats
    report("complete")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--provider", choices=["local", "gemini"], default="local")
    args = parser.parse_args()
    settings.embedding_provider = args.provider
    try:
        backfill(args.max_batches)
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Rerun the same command to resume.")
    except Exception as exc:
        from src.embeddings import Unavailable

        reason = str(exc) if isinstance(exc, Unavailable) else type(exc).__name__
        raise SystemExit(
            f"Backfill stopped ({reason}). Committed batches are safe to resume."
        ) from None
