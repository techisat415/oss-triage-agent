from __future__ import annotations

import hashlib

import httpx
import psycopg

from src.config import settings
from src.retrieval.hybrid_search import get_embedder

VERSION = "gemini-embedding-001:768:document"
FIELDS = """
assignees(first:50){nodes{login}}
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
"""
REPO = "nameWithOwner stargazerCount primaryLanguage{name} isPrivate isArchived"
GRAPHQL_QUERY = (
    """
query($owner:String!, $name:String!, $cursor:String, $since:DateTime){
 repository(owner:$owner,name:$name){
 """
    + REPO
    + """
 issues(first:50,states:[OPEN,CLOSED],after:$cursor,filterBy:{since:$since},orderBy:{field:UPDATED_AT,direction:ASC}){
 pageInfo{hasNextPage endCursor} nodes{
 """
    + FIELDS
    + "}}}}"
)


def document(repo, n):
    labels = sorted(l["name"] for l in n["labels"]["nodes"])
    return (
        f"[{repo}] {n['title']} Labels: {', '.join(labels)} {(n['body'] or '')[:2000]}"
    )


def detect_linked_pr(timeline_nodes: list[dict]) -> bool:
    for node in timeline_nodes:
        pr = node.get("source") or node.get("subject") or {}
        if pr.get("state") == "OPEN":
            return True
    return False


def detect_maintainer_reply(comment_nodes: list[dict]) -> bool:
    maintainer_roles = {"OWNER", "MEMBER", "COLLABORATOR"}
    return any(c.get("authorAssociation") in maintainer_roles for c in comment_nodes)


def index_nodes(conn, nodes: list[dict]):
    unique = {n["id"]: n for n in nodes if not n["repository"]["isPrivate"]}
    old = dict(
        conn.execute(
            "SELECT github_id,content_hash FROM issues WHERE github_id=ANY(%s) AND embedding_version=%s AND embedding IS NOT NULL",
            (list(unique), VERSION),
        ).fetchall()
    )
    docs = {k: document(n["repository"]["nameWithOwner"], n) for k, n in unique.items()}
    hashes = {k: hashlib.sha256(d.encode()).hexdigest() for k, d in docs.items()}
    changed = [
        k for k in docs if hashes[k] != old.get(k) and unique[k]["state"] == "OPEN"
    ]
    vectors = {}
    if changed:
        try:
            vectors = dict(
                zip(changed, get_embedder().encode([docs[k] for k in changed]).tolist())
            )
        except Exception:
            import logging

            logging.warning("Embedding unavailable, preserving lexical indexing")
    for k, n in sorted(unique.items()):
        r = n["repository"]
        full = r["nameWithOwner"]
        conn.execute(
            """INSERT INTO repositories(owner,name,full_name,stars,primary_language)
        VALUES(%s,%s,%s,%s,%s) ON CONFLICT(full_name) DO UPDATE SET
        stars=excluded.stars,primary_language=excluded.primary_language""",
            (
                *full.split("/"),
                full,
                r["stargazerCount"],
                (r["primaryLanguage"] or {}).get("name"),
            ),
        )
        values = dict(
            github_id=k,
            repo_full_name=full,
            issue_number=n["number"],
            title=n["title"],
            body=n["body"],
            labels=[x["name"] for x in n["labels"]["nodes"]],
            assignees=[x["login"] for x in n["assignees"]["nodes"]],
            state=n["state"],
            has_linked_pr=detect_linked_pr(n["timelineItems"]["nodes"]),
            comment_count=n["comments"]["totalCount"],
            maintainer_replied=detect_maintainer_reply(n["comments"]["nodes"]),
            created_at=n["createdAt"],
            updated_at=n["updatedAt"],
            content_hash=hashes[k],
        )
        if k in vectors or old.get(k) != hashes[k]:
            values.update(
                embedding=vectors.get(k),
                embedding_version=VERSION if k in vectors else None,
            )
        updates = ",".join(f"{x}=excluded.{x}" for x in values if x != "github_id")
        conn.execute(
            f"""INSERT INTO issues({",".join(values)},last_synced_at)
        VALUES({",".join(["%s"] * len(values))},now()) ON CONFLICT(github_id)
        DO UPDATE SET {updates},last_synced_at=now(),
        last_verified_at=CASE WHEN issues.updated_at=excluded.updated_at THEN issues.last_verified_at END
        WHERE excluded.updated_at>=issues.updated_at""",
            tuple(values.values()),
        )


def sync_repo(owner: str, name: str, max_pages: int = 2):
    full = f"{owner}/{name}"
    with psycopg.connect(settings.database_url) as conn:
        for _ in range(min(max_pages, 20)):
            conn.execute(
                "INSERT INTO repositories(owner,name,full_name) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                (owner, name, full),
            )
            cursor, since = conn.execute(
                """UPDATE repositories SET sync_started=coalesce(sync_started,now())
            WHERE full_name=%s RETURNING sync_cursor,sync_since""",
                (full,),
            ).fetchone()
            resp = httpx.post(
                "https://api.github.com/graphql",
                headers={"Authorization": f"Bearer {settings.github_token}"},
                json={
                    "query": GRAPHQL_QUERY,
                    "variables": dict(
                        owner=owner,
                        name=name,
                        cursor=cursor,
                        since=since.isoformat() if since else None,
                    ),
                },
                timeout=20,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("errors"):
                raise ValueError("Incomplete sync")
            r = payload["data"]["repository"]
            page = r["issues"]
            index_nodes(conn, [dict(n, repository=r) for n in page["nodes"]])
            info = page["pageInfo"]
            if info["hasNextPage"]:
                conn.execute(
                    "UPDATE repositories SET sync_cursor=%s WHERE full_name=%s",
                    (info["endCursor"], full),
                )
            else:
                conn.execute(
                    """UPDATE repositories SET sync_cursor=NULL,sync_since=sync_started-interval '1 minute',
                sync_started=NULL,last_synced_at=now() WHERE full_name=%s""",
                    (full,),
                )
                break
            conn.commit()
