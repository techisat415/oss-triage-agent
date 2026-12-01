from __future__ import annotations
import json
import time
from pathlib import Path
import httpx
from src.config import settings

PR_HISTORY_QUERY = """
query FetchMergedExternalPRs($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 20, after: $cursor, states: [MERGED], orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        createdAt
        mergedAt
        baseRefOid
        authorAssociation
        author {
          login
          ... on User {
            pullRequests(first: 10, states: [MERGED], orderBy: {field: CREATED_AT, direction: DESC}) {
              nodes {
                title
                createdAt
                repository { nameWithOwner primaryLanguage { name } }
              }
            }
          }
        }
        closingIssuesReferences(first: 2) {
          nodes {
            id
            number
            title
            body
            createdAt
            labels(first: 8) { nodes { name } }
          }
        }
      }
    }
  }
}
"""

TARGET_EVAL_REPOS = [
    ("prometheus", "prometheus"),
    ("etcd-io", "etcd"),
    ("grafana", "loki"),
    ("fastapi", "fastapi"),
    ("pydantic", "pydantic"),
]


def post_graphql_with_retry(client: httpx.Client, payload: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        resp = client.post("https://api.github.com/graphql", json=payload)
        if resp.status_code in {502, 503, 504}:
            wait = 2.0 * (attempt + 1)
            print(f"  [GitHub {resp.status_code}] Retrying in {wait}s...", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        body = resp.json()
        if "errors" in body and "data" not in body:
            raise RuntimeError(f"GraphQL error: {body['errors']}")
        return body
    resp.raise_for_status()
    return {}


def build_replay_dataset(target_count: int = 50, output_path: str = "src/evals/replay_dataset.json") -> None:
    headers = {"Authorization": f"Bearer {settings.github_token}"}
    out_file = Path(output_path)
    samples = json.loads(out_file.read_text()) if out_file.exists() else []
    seen_issues = {s["ground_truth_issue"]["github_id"] for s in samples}

    with httpx.Client(headers=headers, timeout=30.0) as client:
        for owner, name in TARGET_EVAL_REPOS:
            if len(samples) >= target_count:
                break
            full_name = f"{owner}/{name}"
            cursor = None

            for page in range(6):
                if len(samples) >= target_count:
                    break
                data = post_graphql_with_retry(
                    client,
                    {"query": PR_HISTORY_QUERY, "variables": {"owner": owner, "name": name, "cursor": cursor}},
                )
                pr_conn = data["data"]["repository"]["pullRequests"]

                for pr in pr_conn["nodes"]:
                    if pr.get("authorAssociation") not in {"CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR"}:
                        continue
                    author = pr.get("author")
                    closing_issues = (pr.get("closingIssuesReferences") or {}).get("nodes") or []
                    if not author or not closing_issues:
                        continue

                    issue = closing_issues[0]
                    if issue["id"] in seen_issues:
                        continue

                    prior_prs = [
                        p for p in (author.get("pullRequests") or {}).get("nodes", [])
                        if p["createdAt"] < pr["createdAt"]
                    ]
                    if not prior_prs:
                        continue

                    prior_langs = list({
                        (p["repository"].get("primaryLanguage") or {}).get("name")
                        for p in prior_prs
                        if (p["repository"].get("primaryLanguage") or {}).get("name")
                    })
                    prior_titles = [f"{p['repository']['nameWithOwner']}: {p['title']}" for p in prior_prs[:8]]

                    seen_issues.add(issue["id"])
                    samples.append({
                        "repo_full_name": full_name,
                        "base_commit_oid": pr["baseRefOid"],
                        "pr_number": pr["number"],
                        "pr_created_at": pr["createdAt"],
                        "contributor_login": author["login"],
                        "contributor_languages": prior_langs,
                        "contributor_prior_work": prior_titles,
                        "ground_truth_issue": {
                            "github_id": issue["id"],
                            "number": issue["number"],
                            "title": issue["title"],
                            "body": (issue.get("body") or "")[:2500],
                            "labels": [l["name"] for l in issue["labels"]["nodes"]],
                            "created_at": issue["createdAt"],
                        },
                    })
                    if len(samples) >= target_count:
                        break

                out_file.write_text(json.dumps(samples, indent=2))
                print(f"[{full_name}] page {page + 1} -> total samples={len(samples)}", flush=True)

                if not pr_conn["pageInfo"]["hasNextPage"]:
                    break
                cursor = pr_conn["pageInfo"]["endCursor"]

    print(f"Done! Saved {len(samples)} replay samples to {output_path}")


if __name__ == "__main__":
    build_replay_dataset(target_count=50)