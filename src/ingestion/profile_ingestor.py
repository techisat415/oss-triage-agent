from __future__ import annotations

import json
from collections import Counter

import httpx
import psycopg
import redis
from pgvector.psycopg import register_vector

from src.config import settings
from src.retrieval.hybrid_search import get_embedder

redis_client = redis.from_url(
    settings.redis_url,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1,
)

USER_PROFILE_QUERY = """
query FetchDeveloperGitHubProfile($login: String!) {
  user(login: $login) {
    login
    bio
    repositories(first: 15, ownerAffiliations: [OWNER], isFork: false, orderBy: {field: PUSHED_AT, direction: DESC}) {
      nodes {
        nameWithOwner
        description
        isPrivate pushedAt
        manifest: object(expression:"HEAD:package.json") { ... on Blob { text } }
        primaryLanguage { name }
        repositoryTopics(first: 5) { nodes { topic { name } } }
      }
    }
    pullRequests(first: 20, states: [MERGED], orderBy: {field: CREATED_AT, direction: DESC}) {
      nodes {
        title
        url mergedAt
        repository {
          owner { login }
          name
          nameWithOwner
          isPrivate
          stargazerCount
          primaryLanguage { name }
        }
      }
    }
    starredRepositories(first: 15, orderBy: {field: STARRED_AT, direction: DESC}) {
      nodes {
        owner { login }
        name
        nameWithOwner
        isPrivate
        stargazerCount
        primaryLanguage { name }
      }
    }
  }
}
"""


def ingest_github_profile(github_username: str) -> dict:
    headers = {"Authorization": f"Bearer {settings.github_token}"}
    resp = httpx.post(
        "https://api.github.com/graphql",
        headers=headers,
        json={"query": USER_PROFILE_QUERY, "variables": {"login": github_username}},
        timeout=25.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    user_data = (payload.get("data") or {}).get("user")
    if not user_data:
        raise ValueError(f"GitHub user '{github_username}' not found.")

    lang_counter: Counter[str] = Counter()
    topics: set[str] = set()
    repo_descriptions: list[str] = []
    candidate_repos: dict[str, tuple[str, str]] = {}

    # 1. Analyze owned repositories
    for repo in (user_data.get("repositories") or {}).get("nodes", []):
        if repo.get("isPrivate"):
            continue
        lang = (repo.get("primaryLanguage") or {}).get("name")
        if lang:
            lang_counter[lang] += 2
        for t in (repo.get("repositoryTopics") or {}).get("nodes", []):
            topics.add(t["topic"]["name"])
        if repo.get("description"):
            repo_descriptions.append(f"{repo['nameWithOwner']}: {repo['description']}")

    # 2. Analyze merged PRs (strongest signal for OSS contribution affinity)
    pr_titles: list[str] = []
    for pr in (user_data.get("pullRequests") or {}).get("nodes", []):
        r = pr.get("repository") or {}
        if r.get("isPrivate"):
            continue
        lang = (r.get("primaryLanguage") or {}).get("name")
        if lang:
            lang_counter[lang] += 3
        pr_titles.append(f"{r['nameWithOwner']}: {pr['title']}")
        if r.get("stargazerCount", 0) >= 200:
            candidate_repos[r["nameWithOwner"]] = (r["owner"]["login"], r["name"])

    # 3. Collect starred public OSS repos for background indexing
    for r in (user_data.get("starredRepositories") or {}).get("nodes", []):
        if r.get("isPrivate"):
            continue
        lang = (r.get("primaryLanguage") or {}).get("name")
        if lang:
            lang_counter[lang] += 1
        if r.get("stargazerCount", 0) >= 500:
            candidate_repos[r["nameWithOwner"]] = (r["owner"]["login"], r["name"])

    top_skills = [lang for lang, _ in lang_counter.most_common(6)] + sorted(topics)[:6]
    summary_parts = []
    if user_data.get("bio"):
        summary_parts.append(f"Bio: {user_data['bio']}")
    if repo_descriptions:
        summary_parts.append("Built: " + "; ".join(repo_descriptions[:5]))
    if pr_titles:
        summary_parts.append("Merged PRs: " + "; ".join(pr_titles[:6]))

    preferences_summary = (
        " | ".join(summary_parts) or f"Active in {', '.join(top_skills)}"
    )
    embed_input = f"Skills: {', '.join(top_skills)}. {preferences_summary}"

    embedder = get_embedder()
    profile_vec = embedder.encode(embed_input, normalize_embeddings=True).tolist()

    from src.ingestion.skills import clusters

    with psycopg.connect(settings.database_url) as conn:
        old = conn.execute(
            "SELECT preferences_json FROM developer_profiles WHERE username=%s",
            (github_username,),
        ).fetchone()
    prefs_obj = {
        "clusters": clusters(user_data, old[0].get("clusters", []) if old else []),
        "interests": [
            r["nameWithOwner"]
            for r in (user_data.get("starredRepositories") or {}).get("nodes", [])
            if not r["isPrivate"]
        ],
        "skills": top_skills,
        "summary": preferences_summary,
        "source": "github_auto_ingest",
    }

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO developer_profiles (username, skills, preferences_json, profile_embedding, updated_at)
                VALUES (%s, %s, %s::jsonb, %s, NOW())
                ON CONFLICT (username) DO UPDATE SET
                    skills = EXCLUDED.skills,
                    preferences_json = EXCLUDED.preferences_json,
                    profile_embedding = EXCLUDED.profile_embedding,
                    updated_at = NOW()
                """,
                (github_username, top_skills, json.dumps(prefs_obj), profile_vec),
            )
        conn.commit()
    from src.ingestion.skills import load_profile

    load_profile.cache_clear()

    try:
        redis_client.setex(
            f"dev_profile:{github_username}", 86400 * 7, json.dumps(prefs_obj)
        )
    except redis.RedisError:
        pass
    return {
        "username": github_username,
        "inferred_skills": top_skills,
        "preferences_summary": preferences_summary,
        "repos_to_enqueue": list(candidate_repos.values())[:6],
    }
