"""Lazy, revision-scoped repository retrieval. No checkout or command execution."""

from __future__ import annotations

import base64
import importlib
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

import httpx
import numpy as np
from pydantic import BaseModel
from tree_sitter import Language, Parser

from src.ingestion.sync_worker import VERSION
from src.performance import Workers as ThreadPoolExecutor
from src.performance import measured
from src.retrieval.hybrid_search import embed_query, fuse, get_embedder, tokens

LANG = dict(
    py="python",
    js="javascript",
    jsx="javascript",
    ts="typescript",
    tsx="tsx",
    go="go",
    java="java",
    c="c",
    cpp="cpp",
    cc="cpp",
    h="cpp",
    hpp="cpp",
    rs="rust",
)
CONFIG = {
    "package.json",
    "pytest.ini",
    "pyproject.toml",
    "Cargo.toml",
    "go.mod",
    "Makefile",
    "CONTRIBUTING.md",
}
KINDS = set(
    "function_definition function_declaration class_definition class_declaration method_definition method_declaration interface_declaration struct_specifier class_specifier struct_item function_item type_spec trait_item".split()
)


class Evidence(BaseModel):
    id: str = ""
    repo: str
    sha: str
    path: str
    language: str
    symbol: Optional[str] = None
    kind: str
    parent: Optional[str] = None
    start: int
    end: int
    snippet: str
    methods: list[str] = []
    relevance: float = 0
    url: str = ""


def test_file(path):
    return bool(
        re.search(r"(^|[/. _-])(__)?tests?(__)?([/._-]|$)|spec\.|Test\.", path, re.I)
    )


def words(text):
    return set(
        tokens(text)
        + re.findall(r"[a-z0-9]{3,}", re.sub("([a-z])([A-Z])", r"\1 \2", text).lower())
    ) - set("the and for with this that from when not have error".split())


def parse(repo, sha, path, source, version="parser-1"):
    from src.performance import singleflight

    return singleflight(
        ("parse", repo, sha, path, version, source),
        lambda: _parse(repo, sha, path, source, version),
    )


@lru_cache(96)
def _parse(repo, sha, path, source, version="parser-1"):
    lines = source.splitlines()
    lang = LANG.get(path.split(".")[-1], "text")
    result = []

    def add(a, b, kind, symbol=None, parent=None):
        for i in range(a, b + 1, 90):
            end = min(i + 89, b)
            text = "\n".join(lines[i - 1 : end])
            if text.strip() and len(text) <= 9000:
                result.append(
                    Evidence(
                        repo=repo,
                        sha=sha,
                        path=path,
                        language=lang,
                        symbol=symbol,
                        kind=kind,
                        start=i,
                        end=end,
                        snippet=text,
                        parent=parent,
                        url=f"https://github.com/{repo}/blob/{sha}/{quote(path)}#L{i}-L{end}",
                    )
                )

    if lang != "text":
        module = importlib.import_module(
            "tree_sitter_" + ("typescript" if lang == "tsx" else lang)
        )
        fn = "language_" + lang if lang in ("typescript", "tsx") else "language"
        root = Parser(Language(getattr(module, fn)())).parse(source.encode()).root_node
        queue = [(root, None)]
        while queue:
            n, parent = queue.pop()
            if n.type in KINDS or (
                n.type == "variable_declarator"
                and any(x.type == "arrow_function" for x in n.children)
            ):
                name = n.child_by_field_name("name")
                if name is None:
                    name = n.child_by_field_name("declarator")
                    while name and name.child_by_field_name("declarator"):
                        name = name.child_by_field_name("declarator")
                if name:
                    sym = name.text.decode()
                    add(n.start_point.row + 1, n.end_point.row + 1, n.type, sym, parent)
                    parent = sym
            if "import" in n.type and n.type.endswith(("statement", "declaration")):
                add(n.start_point.row + 1, n.end_point.row + 1, "import")
            queue.extend((c, parent) for c in reversed(n.named_children))
    if (
        not result
        or all(c.kind == "import" for c in result)
        or (lang != "text" and root.has_error)
    ):
        add(1, len(lines), "text")
    return result


def bm25(chunks, query):
    docs = [Counter(tokens((c.symbol or "") + " " + c.snippet)) for c in chunks]
    df = Counter(t for d in docs for t in d)
    avg = sum(map(lambda d: sum(d.values()), docs)) / len(docs) or 1
    return [
        sum(
            math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            * d[t]
            * 2.2
            / (d[t] + 1.2 * (0.25 + 0.75 * sum(d.values()) / avg))
            for t in query.intersection(d)
        )
        for d in docs
    ]


vectors = {}


def semantic(chunks, query):
    from src.performance import singleflight

    key = (
        "code_vectors",
        query,
        tuple((c.repo, c.sha, c.path, c.start, c.end) for c in chunks),
    )
    return singleflight(key, lambda: _semantic(chunks, query))


def _semantic(chunks, query):
    keys = [
        (c.repo, c.sha, c.path, c.start, c.end, "parser-1", VERSION) for c in chunks
    ]
    missing = [i for i, k in enumerate(keys) if k not in vectors]
    if missing:
        batch = get_embedder().encode(
            [chunks[i].path + " " + chunks[i].snippet[:4000] for i in missing]
        )
        if len(vectors) > 1024:
            vectors.clear()
        vectors.update((keys[i], v) for i, v in zip(missing, batch))
    return np.array([vectors[k] for k in keys]) @ embed_query(query[:3000])


@measured("code_retrieval")
def retrieve(api, repo, sha, query):
    root = "repos/" + repo
    tree = api.request(root + "/git/trees/" + sha, {"recursive": "1"}, ttl=600)
    signals = words(query)

    def score(p):
        return (
            100 if p in query else 40 if PurePosixPath(p).name in query else 0
        ) + len(words(p) & signals)

    entries = list(tree["tree"])
    if tree["truncated"]:
        pending = [""]
        for _ in range(6):
            if not pending:
                break
            prefix = max(pending, key=score)
            pending.remove(prefix)
            item = next((x for x in entries if x["path"] == prefix), None)
            for x in api.request(
                root + "/git/trees/" + (item["sha"] if item else sha), ttl=600
            )["tree"]:
                path = (prefix + "/" if prefix else "") + x["path"]
                entries.append(dict(x, path=path))
                if x["type"] == "tree":
                    pending.append(path)
    paths = {x["path"] for x in entries}
    files = {
        x["path"]: x
        for x in entries
        if x["type"] == "blob"
        and x.get("size", 0) <= 250000
        and not re.search(
            r"(^|/)(vendor|dist|build|node_modules|target|generated)/|\.min\.|lock\.json|\.lock$",
            x["path"],
        )
        and (
            x["path"].endswith(
                tuple(
                    "." + s
                    for s in [
                        *LANG,
                        "rb",
                        "kt",
                        "swift",
                        "yaml",
                        "yml",
                        "toml",
                        "sh",
                        "php",
                        "cs",
                    ]
                )
            )
            or PurePosixPath(x["path"]).name in CONFIG
            or x["path"] in query
        )
    }
    ordered = sorted(files, key=lambda p: (-score(p), len(p), p))
    tests = [p for p in ordered if test_file(p)]
    configs = [
        p
        for p in ordered
        if PurePosixPath(p).name in CONFIG or ".github/workflows/" in p
    ]
    sources = {}
    chunks = []

    def load(selected):
        def read(p):
            try:
                blob = api.request(root + "/git/blobs/" + files[p]["sha"], ttl=600)
                text = base64.b64decode(blob["content"]).decode()
                if "\x00" not in text:
                    return p, text
            except (httpx.HTTPError, UnicodeError, KeyError, ValueError, TimeoutError):
                api.errors.append("unavailable blob")

        with ThreadPoolExecutor(4) as pool:
            for pair in pool.map(
                read, [p for p in dict.fromkeys(selected) if p not in sources]
            ):
                if pair:
                    path, text = pair
                    sources[path] = text
                    chunks.extend(parse(repo, sha, path, text))

    load(ordered[:5] + tests[:2] + configs[:3])

    def priority(c):
        return (
            score(c.path)
            + 20 * int(bool(c.symbol and c.symbol.lower() in signals))
            + len(words(c.snippet) & signals)
        )

    refs = set()
    for c in sorted(chunks, key=priority, reverse=True)[:4]:
        refs.update(words(c.snippet))
        refs.update(
            words(" ".join(x for x in sources[c.path].splitlines() if "import" in x))
        )
    related = sorted(
        (
            p
            for p in ordered
            if p not in sources and words(PurePosixPath(p).stem) & refs
        ),
        key=lambda p: -len(words(p) & refs),
    )
    load(related[:3])
    # Reserve space for tests and build metadata even when a large class dominates.
    ordered_chunks = sorted(chunks, key=priority, reverse=True)
    reserved = [c for c in ordered_chunks if test_file(c.path)][:6] + [
        c for c in ordered_chunks if c.path in configs
    ][:5]
    chunks = [c for c in ordered_chunks if c not in reserved][
        : 64 - len(reserved)
    ] + reserved
    if not chunks:
        raise ValueError("No readable source")

    def order(values, cutoff=0):
        return sorted(
            [(i, v) for i, v in enumerate(values) if v > cutoff], key=lambda x: -x[1]
        )

    channels = dict(
        path=order([score(c.path) for c in chunks]),
        symbol=order([int((c.symbol or "").lower() in signals) for c in chunks]),
        bm25=order(bm25(chunks, signals)),
        reference=order([len(words(c.path) & refs) for c in chunks]),
    )
    channels["test_context"] = order(
        [int(test_file(c.path) or c.path in configs) for c in chunks]
    )
    # Expand a second lexical query from seed definitions to approximate callers and callees.
    definitions = {c.symbol.lower() for c in chunks if c.symbol}
    calls = {
        name.lower()
        for c in chunks[:4]
        for name in re.findall(r"(\w+)\s*\(", c.snippet)
    }
    channels["calls"] = order(bm25(chunks, calls & definitions))
    try:
        channels["semantic"] = order(semantic(chunks, query), 0.4)
    except Exception:
        api.errors.append("semantic unavailable")
    ranked = fuse(
        channels, {"symbol": 4, "path": 2, "test_context": 0.2, "calls": 0.65}
    )
    selected = []
    budget = 24000
    for group_index, group in enumerate(
        [
            lambda c: True,
            lambda c: test_file(c.path),
            lambda c: c.path in configs,
            lambda c: True,
        ]
    ):
        for i, s in ranked:
            c = chunks[i]
            if (
                not group(c)
                or len(c.snippet) > budget
                or any(
                    x.path == c.path and x.start == c.start and x.end == c.end
                    for x in selected
                )
            ):
                continue
            if len(selected) >= 12:
                break
            selected.append(
                c.model_copy(
                    update=dict(
                        id=f"E{len(selected) + 1}",
                        methods=list(s["channels"]),
                        relevance=s["rrf_score"],
                    )
                )
            )
            budget -= len(c.snippet)
            if group_index < 3:
                break
    return selected, sources, paths, tree["truncated"]
