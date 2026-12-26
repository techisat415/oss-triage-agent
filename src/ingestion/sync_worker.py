from __future__ import annotations

import hashlib
from contextlib import nullcontext
from datetime import datetime, timezone

from psycopg.types.json import Jsonb

from src.database import connection
from src.embeddings import Unavailable, identity
from src.performance import count, measured, stage
from src.retrieval.hybrid_search import get_embedder
from src.vector_store import issue_sql, save_issues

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


def noop(*a, **kw):
    pass


@measured("ingestion")
def index_nodes(
    conn, nodes: list[dict], progress=noop, background=False, diagnostics=None
):
    def db():
        return nullcontext(conn) if conn is not None else connection(background)

    unique = {n["id"]: n for n in nodes if not n["repository"]["isPrivate"]}
    if not unique:
        return 0
    progress("checking changes")
    with db() as c:
        count("sql")
        join, expr, params = issue_sql()
        rows = c.execute(
            f"""SELECT i.github_id,i.content_hash,%(model)s::text,{expr} IS NOT NULL,
        i.updated_at,i.state,i.assignees,i.labels,i.comment_count,i.repo_full_name,i.issue_number,i.has_linked_pr,i.maintainer_replied
        FROM issues i {join} WHERE i.github_id=ANY(%(ids)s)""",
            dict(params, ids=list(unique)),
        ).fetchall()
    old = {r[0]: r[1:] for r in rows}
    docs = {k: document(n["repository"]["nameWithOwner"], n) for k, n in unique.items()}
    hashes = {k: hashlib.sha256(d.encode()).hexdigest() for k, d in docs.items()}
    changed = []
    pending = []
    repos = {}
    for k, n in sorted(unique.items()):
        r = n["repository"]
        full = r["nameWithOwner"]
        repos[full] = dict(
            full_name=full,
            stars=r["stargazerCount"],
            primary_language=(r["primaryLanguage"] or {}).get("name"),
        )
        prior = old.get(k)
        stamp = datetime.fromisoformat(n["updatedAt"].replace("Z", "+00:00"))
        if not stamp.tzinfo:
            stamp = stamp.replace(tzinfo=timezone.utc)
        valid = prior and prior[:3] == (hashes[k], identity(), True)
        if prior and prior[3] > stamp:
            continue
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

        if (
            prior
            and (valid or n["state"] == "CLOSED")
            and prior[0] == hashes[k]
            and prior[3:]
            == (
                stamp,
                n["state"],
                values["assignees"],
                values["labels"],
                values["comment_count"],
                full,
                n["number"],
                values["has_linked_pr"],
                values["maintainer_replied"],
            )
        ):
            continue
        if not valid and n["state"] == "OPEN":
            changed.append(k)
        pending.append(values)
    progress("checked changes", skipped=len(nodes) - len(pending))
    failed = None
    vectors = {}
    if changed:
        progress("embedding")
        try:
            with stage("issue_embedding"):
                vectors = dict(
                    zip(
                        changed,
                        get_embedder()
                        .encode_documents(
                            [docs[k] for k in changed], background=background
                        )
                        .tolist(),
                        strict=True,
                    )
                )
        except Exception as exc:
            failed = (
                str(exc) if isinstance(exc, Unavailable) else "embedding_unavailable"
            )
        else:
            progress("embedded", embedded=len(vectors))
    progress("saving")
    with db() as c, c.transaction(), stage("bulk_upsert"):
        # Fail quickly on a conflicting row lock instead of stalling chat.
        if background:
            count("sql")
            c.execute("SET LOCAL lock_timeout = '3s'")
        count("sql")
        modified = c.execute(
            """INSERT INTO repositories(owner,name,full_name,stars,primary_language)
          SELECT split_part(full_name,'/',1),split_part(full_name,'/',2),full_name,stars,primary_language
          FROM jsonb_to_recordset(%s) AS r(full_name text,stars integer,primary_language text) ORDER BY full_name
          ON CONFLICT(full_name) DO UPDATE SET stars=excluded.stars,primary_language=excluded.primary_language
          WHERE (repositories.stars,repositories.primary_language) IS DISTINCT FROM (excluded.stars,excluded.primary_language)""",
            (Jsonb(list(repos.values())),),
        ).rowcount
        if pending:
            count("sql")
            fields = "github_id,repo_full_name,issue_number,title,body,labels,assignees,state,has_linked_pr,comment_count,maintainer_replied,created_at,updated_at,content_hash"
            updates = ",".join(
                f"{x}=excluded.{x}" for x in fields.split(",") if x != "github_id"
            )
            modified += c.execute(
                f"""INSERT INTO issues({fields},last_synced_at)
              SELECT {fields},now()
              FROM jsonb_populate_recordset(NULL::issues,%s) ORDER BY github_id
              ON CONFLICT(github_id) DO UPDATE SET {updates},last_synced_at=now(),
              embedding_version=CASE WHEN issues.content_hash=excluded.content_hash THEN issues.embedding_version END,
              last_verified_at=CASE WHEN issues.updated_at=excluded.updated_at THEN issues.last_verified_at END
              WHERE excluded.updated_at>=issues.updated_at""",
                (Jsonb(pending),),
            ).rowcount
        save_issues(
            c,
            [
                dict(
                    github_id=k,
                    source_hash=hashes[k],
                    input_hash=hashes[k],
                    embedding=str(v),
                )
                for k, v in vectors.items()
            ],
        )
    progress("saved", processed=len(pending))
    if failed and diagnostics is not None:
        diagnostics["ingestion_embedding_error"] = failed
    if failed and background:
        raise EmbeddingFailure(failed)
    return modified


class EmbeddingFailure(Exception):
    pass


def sync_repo(owner: str, name: str, max_pages: int = 2, progress=noop):
    from src.ingestion.live import Github

    api = Github(40, 240)
    full = f"{owner}/{name}"
    with connection(True) as c:
        count("sql")
        state = c.execute(
            "SELECT sync_cursor,sync_since,sync_started FROM repositories WHERE full_name=%s",
            (full,),
        ).fetchone()
    cursor, since, started = state or (None, None, None)
    started = started or datetime.now(timezone.utc)
    more = False
    for _ in range(min(max_pages, 20)):
        progress("fetching issues")
        with stage("issue_fetch"):
            r = api.request(
                "graphql",
                dict(
                    owner=owner,
                    name=name,
                    cursor=cursor,
                    since=since.isoformat() if since else None,
                ),
                GRAPHQL_QUERY,
            )["repository"]
        if not r or r.get("isPrivate"):
            raise ValueError("Unavailable public repository")
        page = r["issues"]
        progress("fetched", fetched=len(page["nodes"]))
        index_nodes(
            None, [dict(n, repository=r) for n in page["nodes"]], progress, True
        )
        info = page["pageInfo"]
        more = info["hasNextPage"]
        cursor = info["endCursor"] if more else None
        with connection(True) as c:
            count("sql")
            c.execute(
                """INSERT INTO repositories(owner,name,full_name,sync_cursor,sync_since,sync_started,last_synced_at)
            VALUES(%s,%s,%s,%s,CASE WHEN %s THEN %s::timestamptz ELSE %s::timestamptz-interval '1 minute' END,%s,%s)
            ON CONFLICT(full_name) DO UPDATE SET sync_cursor=excluded.sync_cursor,sync_since=excluded.sync_since,
            sync_started=excluded.sync_started,last_synced_at=coalesce(excluded.last_synced_at,repositories.last_synced_at)""",
                (
                    owner,
                    name,
                    full,
                    cursor,
                    more,
                    since,
                    started,
                    started if more else None,
                    None if more else datetime.now(timezone.utc),
                ),
            )
        if not more:
            break
    return more
