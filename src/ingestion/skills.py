from __future__ import annotations
import json
import numpy as np
import psycopg
from src.config import settings
from src.retrieval.hybrid_search import tokens,get_embedder
from src.ingestion.live import terms

def clusters(user,previous=()):
    out=[]
    for r in user["repositories"]["nodes"]:
        if r.get("isPrivate"): continue
        topics=[t["topic"]["name"] for t in r["repositoryTopics"]["nodes"]]
        lang=(r["primaryLanguage"] or {}).get("name")
        deps=[]
        try:
            pkg=json.loads((r.get("manifest") or {}).get("text") or "{}")
            deps=list(pkg["dependencies"])[:12]
        except (ValueError,KeyError,TypeError): pass
        tech=([lang] if lang else [])+topics+deps
        if not tech: continue
        out.append(dict(id=r["nameWithOwner"],domain=" ".join(topics[:2]) or lang or deps[0],
         technologies=tech,evidence=r.get("description") or r["nameWithOwner"],recent=r.get("pushedAt"),
         kind="project",confidence=.65 if topics or deps else .25))
    for pr in user["pullRequests"]["nodes"]:
        r=pr["repository"]
        if r["isPrivate"]: continue
        lang=(r["primaryLanguage"] or {}).get("name")
        out.append(dict(id=pr["url"],domain=pr["title"],technologies=[lang] if lang else [],
          evidence=pr["url"],recent=pr["mergedAt"],kind="merged",confidence=.9))
    old={c["text"]:c["vector"] for c in previous}
    missing=[]
    for c in out:
        c["text"]=" ".join([c["domain"],*c["technologies"],c["evidence"]])[:700]
        if c["text"] in old: c["vector"]=old[c["text"]]
        else: missing.append(c)
    if missing:
        for c,v in zip(missing,get_embedder().encode([x["text"] for x in missing])):
            c["vector"]=v.tolist()
    return out

def select(items,query):
    q=set(terms(query))
    def score(c): return len(q.intersection(tokens(c["text"])))
    ranked=sorted(items,key=lambda c:(score(c),c["confidence"],c["recent"] or ""),reverse=True)
    if ranked and score(ranked[0]): ranked=[c for c in ranked if score(c)]
    chosen=[]
    for c in ranked:
        if not any(x["domain"]==c["domain"] for x in chosen): chosen.append(c)
    return chosen[:3]

def profile(username,query):
    with psycopg.connect(settings.database_url) as conn:
        row=conn.execute("SELECT skills,preferences_json,profile_embedding::text FROM developer_profiles WHERE username=%s",(username,)).fetchone()
    if not row: return [],None
    selected=select(row[1].get("clusters",[]),query)
    if not selected: return row[0],json.loads(row[2]) if row[2] else None
    return list(dict.fromkeys(t for c in selected for t in c["technologies"][:4])),np.mean([c["vector"] for c in selected],axis=0).tolist()
