from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone

import httpx
from src.ingestion.live import Github
from src.ingestion.manifests import NAMES, FRAMEWORKS
from src.performance import Workers
import redis

from src.config import settings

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
        ROOT_MANIFESTS
        root: object(expression:"HEAD:") { ... on Tree { entries { name type } } }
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


USER_PROFILE_QUERY = USER_PROFILE_QUERY.replace(
    "ROOT_MANIFESTS",
    " ".join(
        f'm{i}: object(expression:"HEAD:{name}") {{ ... on Blob {{ text }} }}'
        for i, name in enumerate(NAMES)
    ),
)


def collect_manifests(user, api):
    pending = []
    for repo in user["repositories"]["nodes"]:
        if repo.get("isPrivate"):
            continue
        repo["manifests"] = {
            name: repo[f"m{i}"]["text"]
            for i, name in enumerate(NAMES)
            if (repo.get(f"m{i}") or {}).get("text")
        }
        folders = [
            e["name"]
            for e in (repo.get("root") or {}).get("entries", [])
            if e["type"] == "tree"
            and e["name"].lower()
            in {
                "api",
                "backend",
                "frontend",
                "server",
                "client",
                "web",
                "app",
                "mobile",
                "src",
                "packages",
                "services",
            }
        ]
        if folders:
            pending.append((repo, folders[:3]))

    def nested(item):
        repo, folders = item
        owner, name = repo["nameWithOwner"].split("/")
        files = [(folder, file) for folder in folders for file in NAMES]
        fields = " ".join(
            f'm{i}:object(expression:"HEAD:{folder}/{file}") {{ ... on Blob {{ text }} }}'
            for i, (folder, file) in enumerate(files)
        )
        query = (
            "query($owner:String!,$name:String!){repository(owner:$owner,name:$name){"
            + fields
            + "}}"
        )
        try:
            result = api.request(
                "graphql", dict(owner=owner, name=name), query, ttl=300
            )["repository"]
            for i, (folder, file) in enumerate(files):
                body = (result.get(f"m{i}") or {}).get("text")
                if body:
                    repo["manifests"][folder + "/" + file] = body
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, AttributeError):
            api.errors.append("nested manifest unavailable")

    with Workers(3) as pool:
        list(pool.map(nested, pending[:6]))


def ingest_github_profile(github_username: str) -> dict:
    api = Github(9, 35)
    user_data = api.request(
        "graphql", {"login": github_username}, USER_PROFILE_QUERY, ttl=60
    ).get("user")
    if not user_data:
        raise ValueError(f"GitHub user '{github_username}' not found.")

    user_data = deepcopy(user_data)
    collect_manifests(user_data, api)
    lang_counter: Counter[str] = Counter()

    repo_descriptions: list[str] = []
    candidate_repos: dict[str, tuple[str, str]] = {}

    # 1. Analyze owned repositories
    for repo in (user_data.get("repositories") or {}).get("nodes", []):
        if repo.get("isPrivate"):
            continue
        lang = (repo.get("primaryLanguage") or {}).get("name")
        if lang:
            lang_counter[lang] += 2

        if repo.get("description"):
            repo_descriptions.append(f"{repo['nameWithOwner']}: {repo['description']}")

    # 2. Analyze merged PRs (strongest signal for OSS contribution affinity)
    pr_titles: list[str] = []
    contributions = []
    for pr in (user_data.get("pullRequests") or {}).get("nodes", []):
        r = pr.get("repository") or {}
        if not r or r.get("isPrivate"):
            continue
        lang = (r.get("primaryLanguage") or {}).get("name")
        if lang:
            lang_counter[lang] += 3
        contributions.append(
            dict(
                repository=r["nameWithOwner"],
                title=pr["title"],
                url=pr["url"],
                merged_at=pr.get("mergedAt"),
            )
        )
        pr_titles.append(f"{r['nameWithOwner']}: {pr['title']}")
        if r.get("stargazerCount", 0) >= 200:
            candidate_repos[r["nameWithOwner"]] = (r["owner"]["login"], r["name"])

    # 3. Collect starred public OSS repos for background indexing
    for r in (user_data.get("starredRepositories") or {}).get("nodes", []):
        if not r or r.get("isPrivate"):
            continue

        if r.get("stargazerCount", 0) >= 500:
            candidate_repos[r["nameWithOwner"]] = (r["owner"]["login"], r["name"])

    from src.ingestion.skills import clusters, persist_profile

    projects = clusters(user_data, encode=False)
    languages = [lang for lang, _ in lang_counter.most_common()]
    tech = Counter(x for c in projects for x in c["technologies"] if x not in languages)
    domains = Counter(x for c in projects for x in c.get("domains", []))
    groups = {
        "languages": languages,
        "frameworks": [x for x in tech if x in FRAMEWORKS],
        "technologies": [x for x, _ in tech.most_common() if x not in FRAMEWORKS],
        "domains": list(dict(domains.most_common())),
    }
    top_skills = list(dict.fromkeys(x for group in groups.values() for x in group))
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
    tech_by_repo = {
        c["id"]: c["technologies"] for c in projects if c["kind"] == "project"
    }
    presentation = dict(
        bio=user_data.get("bio"),
        synced_at=datetime.now(timezone.utc).isoformat(),
        projects=[
            dict(
                repository=r["nameWithOwner"],
                description=r.get("description"),
                technologies=tech_by_repo.get(r["nameWithOwner"], []),
            )
            for r in user_data["repositories"]["nodes"]
            if not r.get("isPrivate")
        ],
        contributions=sorted(
            contributions, key=lambda item: item["merged_at"] or "", reverse=True
        ),
    )
    prefs_obj = {
        **presentation,
        "clusters": projects,
        "groups": groups,
        "interests": [
            r["nameWithOwner"]
            for r in (user_data.get("starredRepositories") or {}).get("nodes", [])
            if not r["isPrivate"]
        ],
        "skills": top_skills,
        "summary": preferences_summary,
        "source": "github_auto_ingest",
    }

    error = persist_profile(github_username, top_skills, prefs_obj)
    return {
        **presentation,
        "embedding_error": error,
        "skill_groups": groups,
        "interests": prefs_obj["interests"],
        "warnings": api.errors,
        "username": github_username,
        "inferred_skills": top_skills,
        "preferences_summary": preferences_summary,
        "repos_to_enqueue": list(candidate_repos.values())[:6],
    }
