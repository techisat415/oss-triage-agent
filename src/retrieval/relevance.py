"""Issue-local evidence for reranking the already fused candidates."""

import re
from functools import lru_cache

# Concept aliases are independent of the query combination or repository.
ALIASES = {
    "backend": r"back[- ]?end|server[- ]side|servers?|services?|endpoints?|middleware|http|rpc|webhooks?|workers?|job queues?|request handlers?",
    "frontend": r"front[- ]?end|browser|components?|client[- ]side",
    "concurrency": r"concurren(?:cy|t|tly)|race conditions?|deadlocks?|async(?:hronous)?|synchroni[sz]ation|mutex|parallel(?:ism)?|worker pools?|thread[- ]safe|semaphores?",
    "hooks": r"hooks?|(?-i:use[A-Z][a-zA-Z]+)",
    "state management": r"state(?: management)?|useState|useReducer|redux|zustand",
    "machine learning": r"machine learning|ml|training|inference|classifi(?:er|cation)|pytorch|tensorflow|scikit-learn",
    "distributed systems": r"distributed (?:systems?|clusters?|services?)|replication|consensus|raft|quorum|cluster nodes?|leader election",
    "operating systems": r"operating systems?|kernel|syscalls?|virtual memory|page faults?|process schedul(?:er|ing)",
    "database": r"databases?|db|sql|sqlite|mysql|postgres(?:ql)?|mariadb",
    "transaction": r"transactions?|rollback|isolation level|savepoints?",
    "react": r"react(?:js|\.js)?|jsx|tsx",
    "python": r"python\d*|\.py|pypi",
    "go": r"(?-i:Go)|golang|\.go|go (?:mod|runtime|compiler|version)|goroutines?",
}
# Competing senses of a technical term. Suppress only the ambiguous expression,
# keeping independent evidence for the domain and explicitly requested qualifiers.
SENSES = {
    "backend": (
        r"compiler|codegen|shader|gpu|cuda|llvm|opencl|glsl|hlsl|inference|rendering|graphics|backend[ _-]selection",
        r"back[- ]?ends?",
    ),
    "operating systems": (
        r"gaussian|polynomial|cuda|gpu|kernel (?:method|function|matrix|trick)",
        r"kernels?",
    ),
}
OTHER_SENSES = {
    "backend": r"\b(?:database|db|storage)[ -]+back[- ]?ends?\b",
    "react": r"\breact (?:to|when|on changes)\b",
    "transaction": r"\b(?:credit card|payment|financial|bank) transactions?\b",
}


@lru_cache(512)
def pattern(term):
    expr = ALIASES.get(term, re.escape(term))
    return re.compile(r"(?<![\w+#])(?:" + expr + r")(?![\w+#])", re.I)


def evidence(term, text):
    if term in OTHER_SENSES:
        text = re.sub(OTHER_SENSES[term], "", text, flags=re.I)
    hit = pattern(term).search(text)
    return hit[0] if hit else None


def issue_fields(term, requested, fields):
    if term not in SENSES:
        return fields
    alternate, ambiguous = SENSES[term]
    context = re.compile(r"\b(?:" + alternate + r")\b", re.I)
    if context.search(" ".join(requested)) or not context.search(" ".join(fields)):
        return fields
    return [re.sub(r"\b(?:" + ambiguous + r")\b", "", s, flags=re.I) for s in fields]


def assess_relevance(c, p):
    title = c["title"]
    labels = " ".join(c["labels"])
    body = re.sub(r"<!--.*?-->|https?://\S+", " ", c["body"] or "", flags=re.S)
    lang = (c["primary_language"] or "").lower()
    dense = float(c["channels"].get("dense", {}).get("score", 0))
    requested = list(dict.fromkeys(p.domains + [x.lower() for x in p.required]))
    hits = {}
    support = []
    missing = []
    strength = 0
    for term in requested:
        if term == lang or evidence(term, c["repo_full_name"]):
            support.append(term)
        fields = issue_fields(
            term, requested, (title, labels, body[:1000], body[1000:])
        )
        for field, text, weight in zip(
            ("title", "labels", "description", "description"),
            fields,
            (1, 0.9, 0.8, 0.45),
            strict=True,
        ):
            match = evidence(term, text)
            if match:
                hits[term] = {"field": field, "text": match}
                strength += weight
                break
        else:
            if term != lang:
                missing.append(term)
    n = max(1, len(requested))
    issue = strength / n
    repo = len(support) / n
    c["relevance"] = {
        "issue": issue,
        "repository": repo,
        "matches": hits,
        "support": support,
        "missing": missing,
        "dense": dense,
        "requested": requested,
    }
    if not requested:
        return None
    if not hits:
        return "technology" if set(c["channels"]) == {"skill"} else "low_relevance"
    if any(
        t in p.technologies or t in ALIASES or t in map(str.lower, p.required)
        for t in missing
    ):
        return "missing_concept"
    if missing and (dense < 0.65 or len(hits) * 3 < 2 * n):
        return "missing_concept"
    if (
        all(h["field"] == "description" for h in hits.values())
        and strength <= 0.45 * len(hits)
        and dense < 0.65
    ):
        return "low_relevance"
    return None
