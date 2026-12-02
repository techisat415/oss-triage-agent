from __future__ import annotations
import hashlib
import httpx
import psycopg
from pgvector.psycopg import register_vector
from src.config import settings
from src.retrieval.hybrid_search import get_embedder

GRAPHQL_QUERY = """
query FetchRepoIssues($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    stargazerCount
    primaryLanguage { name }
    issues(first: 50, after: $cursor, states: [OPEN], orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        id
        number
        title
        body
        state
        createdAt
        updatedAt
        labels(first: 10) { nodes { name } }
        comments(first: 15) {
          totalCount
          nodes { authorAssociation }
        }
        timelineItems(itemTypes: [CROSS_REFERENCED_EVENT, CONNECTED_EVENT], first: 10) {
          nodes {
            ... on CrossReferencedEvent {
              source { ... on PullRequest { number state merged } }
            }
            ... on ConnectedEvent {
              subject { ... on PullRequest { number state merged } }
            }
          }
        }
      }
    }
  }
}
"""


def compute_hash(title: str, body: str, comment_count: int, state: str, has_linked_pr: bool) -> str:
    payload = f"{title}|{body or ''}|{comment_count}|{state}|{has_linked_pr}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def detect_linked_pr(timeline_nodes: list[dict]) -> bool:
    for node in timeline_nodes:
        pr = node.get("source") or node.get("subject") or {}
        if pr.get("state") == "OPEN" or pr.get("merged") is True:
            return True
    return False


def detect_maintainer_reply(comment_nodes: list[dict]) -> bool:
    maintainer_roles = {"OWNER", "MEMBER", "COLLABORATOR"}
    return any(c.get("authorAssociation") in maintainer_roles for c in comment_nodes)


def sync_repo(owner: str, name: str, max_pages: int = 2) -> None:
    full_name = f"{owner}/{name}"
    headers = {"Authorization": f"Bearer {settings.github_token}"}
    embedder = get_embedder()

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        cursor = None
        inserted, updated, skipped = 0, 0, 0

        for _ in range(max_pages):
            resp = httpx.post(
                "https://api.github.com/graphql",
                headers=headers,
                json={"query": GRAPHQL_QUERY, "variables": {"owner": owner, "name": name, "cursor": cursor}},
                timeout=30.0,
            )
            resp.raise_for_status()
            repo_data = (resp.json().get("data") or {}).get("repository")
            if not repo_data:
                print(f"[{full_name}] Repository not found or inaccessible.", flush=True)
                return

            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO repositories (owner, name, full_name, primary_language, stars, last_synced_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (full_name) DO UPDATE
                    SET stars = EXCLUDED.stars, last_synced_at = NOW()
                    """,
                    (owner, name, full_name, (repo_data.get("primaryLanguage") or {}).get("name"), repo_data["stargazerCount"]),
                )

                issues_conn = repo_data["issues"]
                nodes = issues_conn["nodes"]
                if not nodes:
                    break

                # Fetch existing hashes for this page in one query
                github_ids = [n["id"] for n in nodes]
                cur.execute(
                    "SELECT github_id, content_hash FROM issues WHERE github_id = ANY(%s)",
                    (github_ids,),
                )
                existing_hashes = dict(cur.fetchall())

                to_upsert = []
                embed_texts = []

                for node in nodes:
                    labels = [l["name"] for l in node["labels"]["nodes"]]
                    comment_count = node["comments"]["totalCount"]
                    has_linked_pr = detect_linked_pr(node["timelineItems"]["nodes"])
                    maintainer_replied = detect_maintainer_reply(node["comments"]["nodes"])
                    new_hash = compute_hash(node["title"], node["body"], comment_count, node["state"], has_linked_pr)

                    old_hash = existing_hashes.get(node["id"])
                    if old_hash == new_hash:
                        skipped += 1
                        continue

                    to_upsert.append((node, labels, comment_count, has_linked_pr, maintainer_replied, new_hash, old_hash is not None))
                    embed_texts.append(f"[{full_name}] {node['title']}\nLabels: {', '.join(labels)}\n{(node['body'] or '')[:2000]}")

                # Batch-encode all changed/new issues at once (~8x faster)
                if to_upsert:
                    vectors = embedder.encode(embed_texts, batch_size=32, normalize_embeddings=True).tolist()
                    for (node, labels, comment_count, has_linked_pr, maintainer_replied, new_hash, is_update), embedding in zip(to_upsert, vectors):
                        cur.execute(
                            """
                            INSERT INTO issues (
                                github_id, repo_full_name, issue_number, title, body, labels,
                                state, has_linked_pr, comment_count, maintainer_replied,
                                content_hash, embedding, created_at, updated_at
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (github_id) DO UPDATE SET
                                title = EXCLUDED.title,
                                body = EXCLUDED.body,
                                labels = EXCLUDED.labels,
                                state = EXCLUDED.state,
                                has_linked_pr = EXCLUDED.has_linked_pr,
                                comment_count = EXCLUDED.comment_count,
                                maintainer_replied = EXCLUDED.maintainer_replied,
                                content_hash = EXCLUDED.content_hash,
                                embedding = EXCLUDED.embedding,
                                updated_at = EXCLUDED.updated_at
                            """,
                            (
                                node["id"], full_name, node["number"], node["title"], node["body"], labels,
                                node["state"], has_linked_pr, comment_count, maintainer_replied,
                                new_hash, embedding, node["createdAt"], node["updatedAt"],
                            ),
                        )
                        if is_update:
                            updated += 1
                        else:
                            inserted += 1

            conn.commit()
            if not issues_conn["pageInfo"]["hasNextPage"]:
                break
            cursor = issues_conn["pageInfo"]["endCursor"]

    print(f"[{full_name}] Sync complete -> inserted={inserted}, updated={updated}, skipped={skipped}", flush=True)