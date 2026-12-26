"""Lazy, revision-scoped repository retrieval. No checkout or command execution."""

from __future__ import annotations

import base64
import importlib
import math
import posixpath
import re
from collections import Counter
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

import httpx
from pydantic import BaseModel
from tree_sitter import Language, Parser

from src.performance import Workers as ThreadPoolExecutor
from src.performance import measured
from src.retrieval.hybrid_search import fuse, get_embedder, tokens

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
    "README.md",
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
    text = re.sub(r"(?i)\b(?:java|type)script\b", lambda m: m[0].lower(), text)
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


def semantic(chunks, query):
    model = get_embedder()
    docs = [c.path + " " + c.snippet[:4000] for c in chunks]
    # Per-role content-addressed cache shared with all other document inputs.
    return model.encode_documents(docs) @ model.encode_query(query[:3000])


def intent(query):
    title = query.splitlines()[0] if query else ""
    focus = words(title) - set(
        "support add fix use should does new app apps using".split()
    )
    js = bool(
        (focus | words(query[:1200]))
        & {"javascript", "typescript", "js", "ts", "bun", "nodejs"}
    )
    if not focus:
        focus.update(words(query[:400]))
    if js:
        focus.update(
            ("js", "ts", "jsx", "tsx", "bun", "node", "javascript", "typescript")
        )
    return focus


def overlap(a, b):
    if (
        test_file(a.path) == test_file(b.path)
        and a.snippet.strip() == b.snippet.strip()
    ):
        return True
    common = min(a.end, b.end) - max(a.start, b.start) + 1
    return a.path == b.path and common >= 0.6 * min(
        a.end - a.start + 1, b.end - b.start + 1
    )


def references(path, source, files):
    # Resolve only tracked paths in the pinned tree, never arbitrary URLs or scripts.
    directory = posixpath.dirname(path)
    for match in re.finditer(
        r"""(?:from\s+|import\s*\(?|require\s*\(|^|[\s'"])(?:['"])?([.\w/-]+)(?=['"\s]|$)""",
        source[:32000],
    ):
        name = match[1]
        if "." not in name and not match[0].startswith(("import", "from", "require")):
            continue
        base = posixpath.normpath(posixpath.join(directory, name))
        for candidate in (base, name, base.replace(".", "/")):
            for suffix in ("", ".ts", ".js", ".tsx", ".py", "/index.ts", "/index.js"):
                target = candidate + suffix
                if target != path and target in files:
                    yield target
                    break


@measured("code_retrieval")
def retrieve(api, repo, sha, query):
    root = "repos/" + repo
    tree = api.request(root + "/git/trees/" + sha, {"recursive": "1"}, ttl=600)
    signals = words(query)
    focus = intent(query)
    js = "javascript" in focus

    @lru_cache(None)
    def score(p):
        path = PurePosixPath(p)
        parts = words(p) | {path.suffix[1:].lower(), path.stem.lower()}
        weight = 100 if p in query else 40 if path.name in query else 0
        weight += 5 * len(parts & focus) + min(4, len(parts & signals))
        if js and parts & {
            "bun",
            "node",
            "js",
            "ts",
            "jsx",
            "tsx",
            "javascript",
            "typescript",
        }:
            weight += 12 if parts & {"bindings", "binding", "sdk"} else 3
        if (
            parts & {"android", "vscode", "editor", "examples", "tools", "java"} - focus
        ) and weight < 40:
            weight -= 9
        if path.name in CONFIG and weight < 40 and not (js and parts & {"node", "bun"}):
            weight -= 4 * p.count("/")
        return weight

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
        and x.get("size", 0) <= 1000000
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
    ordered = sorted(
        (p for p in files if files[p].get("size", 0) <= 250000),
        key=lambda p: (-score(p), len(p), p),
    )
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

    def config(p):
        return PurePosixPath(p).name in CONFIG or ".github/workflows/" in p

    configs.sort(key=lambda p: (-score(p), p.endswith(".md"), len(p)))
    implementations = [p for p in ordered if not test_file(p) and not config(p)]
    load(implementations[:4] + tests[:2] + configs[:3])
    linked = set()
    manifest_refs = {
        target
        for path in sources
        if path.endswith("package.json")
        for target in references(path, sources[path], files)
    }
    manifests = {path for path in sources if path.endswith("package.json")}

    # Runtime aliases in a path do not make unrelated graph nodes relevant.
    symbol_terms = focus - {"node"} if js and "node" not in signals else focus

    def symbol_hits(c):
        return len(words(c.symbol or "") & symbol_terms)

    def priority(c):
        return (
            score(c.path)
            + 8 * (c.path in linked)
            + 16 * (c.path in manifest_refs)
            + 15 * (c.path in manifests)
            + 7 * symbol_hits(c)
            + 3 * len(words(c.snippet[:2000]) & symbol_terms)
            - 6 * (c.kind == "import")
            + 20 * int(bool(c.symbol and c.symbol.lower() in signals))
            + len(words(c.snippet) & signals)
        )

    seeds = sorted(sources, key=score, reverse=True)[:6]
    refs = set()
    for path in seeds:
        refs.update(words(sources[path][:2000]))
    # Missing local entry points, tests or definitions make the first pass incomplete.
    for _ in range(2):
        pending = sorted(manifest_refs - sources.keys() - linked)
        if (
            not pending
            and any(
                c.symbol and c.symbol.lower() in focus and not test_file(c.path)
                for c in chunks
            )
            and any(test_file(c.path) and symbol_hits(c) for c in chunks)
        ):
            break
        for path in seeds:
            for target in references(path, sources[path], files):
                if (
                    target not in sources
                    and target not in pending
                    and target not in linked
                ):
                    pending.append(target)
        if (
            not pending
            and not linked
            and not any(c.symbol and words(c.symbol) & focus for c in chunks)
        ):
            pending = [
                p
                for p in ordered
                if p not in sources
                and words(PurePosixPath(p).stem) & refs
                and score(p) > 0
            ]
        if not pending or len(linked) >= 4:
            break
        batch = sorted(
            pending, key=lambda p: (p in manifest_refs, score(p)), reverse=True
        )[: 4 - len(linked)]
        linked.update(batch)
        load(batch)
        seeds = [p for p in batch if p in sources]
    # Reserve space for tests and build metadata even when a large class dominates.
    ordered_chunks = []
    counts = Counter()
    for c in sorted(chunks, key=priority, reverse=True):
        if counts[c.path] >= 10 or any(overlap(c, x) for x in ordered_chunks):
            continue
        counts[c.path] += 1
        ordered_chunks.append(c)
        if len(ordered_chunks) >= 64:
            break
    reserved = [c for c in ordered_chunks if test_file(c.path)][:6] + [
        c for c in ordered_chunks if c.path in configs
    ][:5]
    chunks = [c for c in ordered_chunks if c not in reserved][
        : 40 - len(reserved)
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

    def adjusted(row):
        c = chunks[row[0]]
        return (
            row[1]["rrf_score"]
            + 0.003 * max(-10, min(25, score(c.path)))
            + 0.008 * (c.path in linked)
            + 0.02 * min(3, symbol_hits(c))
            + 0.04 * (c.path in manifests | manifest_refs)
            - 0.03 * (c.kind == "import")
        )

    ranked.sort(key=adjusted, reverse=True)
    selected = []
    budget = 24000
    groups = [
        lambda c: True,
        lambda c: c.path in manifests,
        lambda c: c.path in manifest_refs and "example" in c.path,
        lambda c: c.path in manifest_refs and "example" not in c.path,
        lambda c: test_file(c.path) and (not manifest_refs or score(c.path) >= 5),
        lambda c: c.path in configs,
        lambda c: True,
    ]
    for group_index, group in enumerate(groups):
        for i, s in ranked:
            c = chunks[i]
            if (
                not group(c)
                or (
                    score(c.path) < 0
                    and c.path not in linked
                    and not words(c.symbol or "") & focus
                    and ranked
                    and score(chunks[ranked[0][0]].path) > 0
                )
                or (
                    manifest_refs
                    and score(c.path) < 5
                    and c.path not in linked
                    and not symbol_hits(c)
                )
                or sum(x.path == c.path for x in selected) >= 4
                or len(c.snippet) > budget
                or any(overlap(x, c) for x in selected)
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
            if group_index < len(groups) - 1:
                break
    return selected, sources, paths, tree["truncated"]


def additional_evidence(repo, sha, query, sources, evidence):
    """Try omitted definitions once without another network or embedding round."""
    terms = intent(query)
    candidates = [
        c
        for path, source in sources.items()
        for c in parse(repo, sha, path, source)
        if c.symbol
        and words(c.symbol) & terms
        and not any(overlap(c, e) for e in evidence)
    ][:64]
    if not candidates:
        return []
    scores = bm25(candidates, words(query))
    extra = []
    remaining = 24000 - sum(len(e.snippet) for e in evidence)
    for c, _ in sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1]):
        if len(c.snippet) <= remaining and not any(overlap(c, e) for e in extra):
            extra.append(
                c.model_copy(
                    update={
                        "id": f"E{len(evidence) + len(extra) + 1}",
                        "methods": ["symbol", "bm25"],
                    }
                )
            )
            remaining -= len(c.snippet)
            if len(extra) == 2:
                break
    return extra
