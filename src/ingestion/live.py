from __future__ import annotations

import re
import threading
import time
from datetime import date, timedelta
from typing import Literal, Optional

import httpx
from pydantic import BaseModel, Field

from src.config import settings
from src.ingestion.manifests import FRAMEWORKS, TECH
from src.ingestion.sync_worker import FIELDS, REPO
from src.performance import Workers as ThreadPoolExecutor
from src.performance import count, measured, stage
from src.retrieval.hybrid_search import SIZE_BOUNDS
from src.retrieval.reranker import difficulty_from_labels

SEARCH = (
    """query($q:String!,$after:String){
search(type:ISSUE,query:$q,first:12,after:$after){
pageInfo{endCursor hasNextPage}
nodes{... on Issue {repository{"""
    + REPO
    + "} "
    + FIELDS
    + "}}}}"
)
client = httpx.Client(
    timeout=8,
    limits=httpx.Limits(
        max_connections=10, max_keepalive_connections=8, keepalive_expiry=45
    ),
)
slots = threading.BoundedSemaphore(6)
cache = {}
lock = threading.Lock()


class Github:
    def __init__(self, budget=32, seconds=50):
        self.remaining = budget
        self.deadline = time.monotonic() + seconds
        self.errors = []
        self.cursors = {}
        self.size_rejected = set()
        self.difficulty_rejected = set()
        self.hits = 0
        self.cached_ids = set()

    def request(self, path, params=None, query=None, ttl=0):
        if ttl:
            from src.performance import singleflight

            return singleflight(
                ("http", path, str(params), query),
                lambda: self._request(path, params, query, ttl),
            )
        return self._request(path, params, query, ttl)

    def _request(self, path, params=None, query=None, ttl=0):
        key = (path, str(params), query)
        with lock:
            if ttl and key in cache and cache[key][0] > time.monotonic():
                self.hits += 1
                result = cache[key][1]
                if query == SEARCH:
                    self.cached_ids.update(
                        n["id"] for n in result["search"]["nodes"] if n
                    )
                return result
        for attempt in range(3):
            with lock:
                if self.remaining <= 0 or time.monotonic() > self.deadline:
                    raise TimeoutError()
                self.remaining -= 1
            retry = 0
            try:
                with slots, stage("issue_fetch" if query == SEARCH else "github_http"):
                    count("github")
                    r = client.request(
                        "POST" if query else "GET",
                        "https://api.github.com/" + path,
                        headers={"Authorization": "Bearer " + settings.github_token},
                        params=None if query else params,
                        json=dict(query=query, variables=params) if query else None,
                        timeout=8,
                    )
                if r.headers.get("x-ratelimit-remaining") == "0":
                    self.remaining = 0
                if r.status_code == 404 and path.endswith("/community/profile"):
                    return None
                if (
                    r.status_code < 500
                    and r.status_code != 429
                    and not (r.status_code == 403 and "retry-after" in r.headers)
                ):
                    break
                retry = int(r.headers.get("retry-after", "0"))
                if retry > 2:
                    self.remaining = 0
                if retry > 2 or attempt == 2 or not self.remaining:
                    break
            except httpx.TransportError:
                if attempt == 2:
                    raise
            time.sleep(max(retry, 0.3 * 2**attempt))
        r.raise_for_status()
        data = r.json()
        if query:
            if data.get("errors"):
                raise ValueError("Incomplete GitHub response")
            data = data["data"]
        if ttl:
            with lock:
                if len(cache) >= 128:
                    cache.pop(next(iter(cache)))
                cache[key] = (time.monotonic() + ttl, data)
        return data


class SearchPlan(BaseModel):
    intent: str = Field(min_length=1, max_length=2000)
    required: list[str] = []
    preferred: list[str] = []
    domains: list[str] = []
    technologies: list[str] = []
    concepts: list[str] = []
    related: list[str] = []
    excluded: list[str] = []
    repo_size: Literal["small", "medium", "large", "any"] = "any"
    repo: Optional[str] = Field(None, pattern=r"^[\w.-]+/[\w.-]+$")
    language: Optional[str] = Field(None, pattern=r"^[\w+#.-]+$")
    difficulty: Literal["beginner", "advanced", "any"] = "any"
    queries: list[str] = []


def terms(text):
    return [
        x.rstrip(".")
        for x in re.findall(r"[\w][\w.+#-]*", text.lower())
        if x.rstrip(".")
        and x.rstrip(".")
        not in "involving related please contributions a an the any help me find recommend issues issue beginner advanced challenging profile matching actionable suggest top 3 5 for in on my with good first some i want to fix looking repos repository bugs bug and or".split()
    ]


TECHNOLOGIES = {x.lower() for x in FRAMEWORKS + TECH} | set(
    "python java javascript typescript ruby php kotlin c c# c++ go golang rust swift dart scala reactjs asyncio node.js linux".split()
)
PHRASES = (
    "machine learning",
    "distributed systems",
    "operating systems",
    "state management",
    "race conditions",
    "worker pools",
    "deep learning",
    "garbage collection",
)
EXPANSIONS = {
    "concurrency": "concurrent",
    "async": "asynchronous",
    "hooks": "useeffect",
    "database": "sql",
    "transactions": "transaction",
    "machine learning": "training",
    "distributed systems": "replication",
    "operating systems": "kernel",
}


def concepts(intent):
    text = " ".join(terms(intent))
    for phrase in PHRASES:
        text = text.replace(phrase, phrase.replace(" ", "_"))
    return list(
        dict.fromkeys(
            t.replace("_", " ") if t.replace("_", " ") in PHRASES else t
            for t in text.split()
            if t
            not in {
                "friendly",
                "about",
                "using",
                "work",
                "development",
                "handling",
                "problems",
                "problem",
                "tasks",
                "task",
                "like",
                "that",
                "are",
                "myself",
                "please",
            }
        )
    )


def plan_search(intent, skills=(), **kwargs):
    p = SearchPlan(intent=intent, preferred=list(skills), **kwargs)
    if p.repo:
        p.repo_size = "any"
    intent = re.sub(r"\bbeginner[- ]friendly\b", "beginner", intent, flags=re.I)
    if not p.repo and p.repo_size == "any":
        size = re.search(
            r"\b(small|medium|large)(?:[- ]sized?)? (?:repos?|repositories|projects?)\b",
            intent,
            re.I,
        )
        if size:
            p.repo_size = size[1].lower()
            intent = intent[: size.start()] + intent[size.end() :]
    p.domains = concepts(intent)
    p.technologies = [t for t in p.domains if t in TECHNOLOGIES]
    p.concepts = [t for t in p.domains if t not in TECHNOLOGIES]
    if p.difficulty != "any":
        pass
    elif "beginner" in intent.lower() or "good first" in intent.lower():
        p.difficulty = "beginner"
    elif re.search("advanced|challenging", intent, re.I):
        p.difficulty = "advanced"
    explicit = p.required + p.domains + ([p.language] if p.language else [])
    context = explicit or list(skills)
    p.related = [EXPANSIONS[t] for t in p.domains if t in EXPANSIONS]
    base = "is:issue is:open is:public archived:false no:assignee"
    if p.repo:
        base += " repo:" + p.repo
    if p.language:
        base += " language:" + p.language
    label = (
        'label:"good first issue"'
        if p.difficulty == "beginner"
        else ("label:bug" if p.difficulty == "advanced" else 'label:"help wanted"')
    )
    fresh = f"updated:>{date.today() - timedelta(days=180)}"
    keys = list(dict.fromkeys(terms(" ".join(context))))
    focus = " ".join(keys[:6] if explicit else keys[:2])
    anchor = " ".join(keys[:1])
    if p.difficulty != "any":
        labels = (
            [
                "good first issue",
                "beginner",
                "easy",
                "good-first-issue",
                "beginner friendly",
                "difficulty: easy",
            ]
            if p.difficulty == "beginner"
            else ["advanced", "hard", "complex", "difficulty: hard"]
        )
        variants = [f'{focus} label:"{tag}"' for tag in labels]
    elif explicit:
        variants = [
            f"{focus} {fresh}",
            f"{focus} {label}",
            focus,
            *[
                " ".join(
                    EXPANSIONS[t] if t == concept else t for t in p.required + p.domains
                )
                for concept in p.concepts
                if concept in EXPANSIONS
            ],
        ]
    else:
        variants = (
            [focus + " " + fresh, anchor + " " + label, *keys[:6]]
            if keys
            else [label + " " + fresh, "label:bug " + fresh]
        )
    p.queries = list(
        dict.fromkeys(
            f"{base} {v}".strip()
            for v in variants
            if len(base) + len(v) < 245
            and not set(terms(v)).intersection(map(str.lower, p.excluded))
        )
    )
    return p


def fits(stars, size):
    lo, hi = SIZE_BOUNDS[size]
    return (lo is None or stars >= lo) and (hi is None or stars <= hi)


@measured("github_discovery")
def discover(api: Github, p: SearchPlan, round_no: int):
    def fetch(q):
        try:
            if (
                len(q) > 256
                or not q.startswith("is:issue is:open ")
                or "is:public" not in q
                or any(ord(c) < 32 for c in q)
            ):
                raise ValueError("Invalid issue search")
            after = api.cursors.get(q)
            if round_no and q in p.queries[:3] and not after:
                return []
            result = api.request("graphql", dict(q=q, after=after), SEARCH, 60)[
                "search"
            ]
            page = result.get("pageInfo", {})
            with lock:
                api.cursors[q] = (
                    page.get("endCursor") if page.get("hasNextPage") else None
                )
            accepted = []
            with lock:
                for n in result["nodes"]:
                    if (
                        not n
                        or n["repository"]["isArchived"]
                        or n["repository"]["isPrivate"]
                    ):
                        continue
                    if not fits(n["repository"]["stargazerCount"], p.repo_size):
                        api.size_rejected.add(n["id"])
                    elif (
                        p.difficulty != "any"
                        and difficulty_from_labels(
                            x["name"] for x in n["labels"]["nodes"]
                        )
                        != p.difficulty
                    ):
                        api.difficulty_rejected.add(n["id"])
                    else:
                        accepted.append(n)
            return accepted
        except Exception as e:
            api.errors.append(type(e).__name__)
            return []

    if round_no == 2:
        qs = [q for q in p.queries if api.cursors.get(q)][:3]
    elif round_no:
        qs = repository_queries(api, p) + p.queries[3:6] + p.queries[:1]
    else:
        qs = p.queries[:3]
    with ThreadPoolExecutor(3) as pool:
        return list(
            {n["id"]: n for batch in pool.map(fetch, qs) for n in batch}.values()
        )


def repository_queries(api, p):
    """Discover active projects before searching their issues."""
    if p.repo:
        return []
    from src.ingestion.discovery import REPO_SEARCH_QUERY

    key = p.required or p.domains or terms(" ".join(p.preferred))
    if not key and not p.language:
        return []
    lo, hi = SIZE_BOUNDS[p.repo_size]
    size = f"stars:{lo}..{hi}" if hi else (f"stars:>={lo}" if lo else "")
    subject = "language:" + p.language if p.language else key[0]
    q = f"{subject} {size} pushed:>{date.today() - timedelta(days=60)} archived:false is:public"
    try:
        rows = api.request(
            "graphql", dict(searchQuery=q, first=2), REPO_SEARCH_QUERY, 90
        )["search"]["nodes"]
        if not p.queries:
            return []
        return [
            p.queries[0] + " repo:" + r["nameWithOwner"]
            for r in rows
            if r and not r["isArchived"]
        ]
    except Exception as e:
        api.errors.append(type(e).__name__)
        return []
