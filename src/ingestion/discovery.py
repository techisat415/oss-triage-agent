from __future__ import annotations
from datetime import datetime, timedelta, timezone
import httpx
import psycopg

from src.config import settings
from src.ingestion.jobs import submit as sync_repo

REPO_SEARCH_QUERY = """
query DiscoverActiveRepos($searchQuery: String!, $first: Int!) {
  search(query: $searchQuery, type: REPOSITORY, first: $first) {
    nodes {
      ... on Repository {
        owner { login }
        name
        nameWithOwner
        stargazerCount
        primaryLanguage { name }
        isArchived
      }
    }
  }
}
"""

REPO_SIZE_TIERS = {
    "small": (0, 1499),
    "medium": (1500, 15000),
    "large": (15001, None),
}


def discover_and_register_repos(
    languages: list[str] | None = None,
    per_language: int = 2,
    tiers: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Discovers active open-source repositories across star tiers and registers them in Postgres."""
    target_langs = languages or ["Go", "Python", "Rust", "TypeScript", "C++"]
    if not tiers or "any" in tiers:
        target_tiers = list(REPO_SIZE_TIERS)
    else:
        target_tiers = [t for t in tiers if t in REPO_SIZE_TIERS]
    since_date = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
    headers = {"Authorization": f"Bearer {settings.github_token}"}
    discovered: list[tuple[str, str]] = []

    with httpx.Client(headers=headers, timeout=25.0) as client, psycopg.connect(settings.database_url) as conn:
        for lang in target_langs:
            for tier in target_tiers:
                min_s, max_s = REPO_SIZE_TIERS[tier]
                star_filter = f"stars:{min_s}..{max_s}" if max_s else f"stars:>={min_s}"
                q = f"language:{lang} {star_filter} pushed:>{since_date} is:public archived:false sort:updated-desc"

                resp = client.post(
                    "https://api.github.com/graphql",
                    json={"query": REPO_SEARCH_QUERY, "variables": {"searchQuery": q, "first": per_language}},
                )
                resp.raise_for_status()
                nodes = (resp.json().get("data") or {}).get("search", {}).get("nodes", [])

                with conn.cursor() as cur:
                    for repo in nodes:
                        if not repo or repo.get("isArchived"):
                            continue
                        owner = repo["owner"]["login"]
                        name = repo["name"]
                        full_name = repo["nameWithOwner"]
                        primary_lang = (repo.get("primaryLanguage") or {}).get("name")
                        stars = repo.get("stargazerCount", 0)

                        cur.execute(
                            """
                            INSERT INTO repositories (owner, name, full_name, primary_language, stars, last_synced_at)
                            VALUES (%s, %s, %s, %s, %s, NULL)
                            ON CONFLICT (full_name) DO UPDATE SET
                                stars = EXCLUDED.stars,
                                primary_language = COALESCE(EXCLUDED.primary_language, repositories.primary_language)
                            """,
                            (owner, name, full_name, primary_lang, stars),
                        )
                        discovered.append((owner, name))
        conn.commit()

    return discovered


def refresh_stale_repos(batch_size: int = 5, max_pages: int = 2) -> None:
    """Syncs never-synced or oldest-synced repositories first."""
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT owner, name
                FROM repositories
                ORDER BY last_synced_at ASC NULLS FIRST
                LIMIT %s
                """,
                (batch_size,),
            )
            rows = cur.fetchall()

    for owner, name in rows:
        try:
            sync_repo(owner, name, max_pages=max_pages)
        except Exception as e:
            print(f"[Discovery] Sync failed for {owner}/{name}: {e}", flush=True)


def discover_and_sync_for_languages(
    languages: list[str],
    per_language: int = 2,
    tiers: list[str] | None = None,
    max_pages: int = 1,
) -> None:
    """Background helper: registers repos matching user languages and immediately indexes their open issues."""
    discovered = discover_and_register_repos(
        languages=languages,
        per_language=per_language,
        tiers=tiers or ["small", "medium"],
    )
    for owner, name in discovered:
        try:
            sync_repo(owner, name, max_pages=max_pages)
        except Exception as e:
            print(f"[Discovery] Sync failed for {owner}/{name}: {e}", flush=True)


if __name__ == "__main__":
    found = discover_and_register_repos(per_language=2)
    print(f"Registered {len(found)} active repos across tiers. Syncing stalest batch...")
    refresh_stale_repos(batch_size=8, max_pages=2)