"""Run each provider in a fresh process for independent timing and memory measurements."""

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

from src.embeddings import digest, get_embedder


def evaluate(provider, k, limit):
    items = json.loads(Path("src/evals/replay_dataset.json").read_text())[:limit]
    docs = {}
    queries = []
    for row in items:
        issue = row["ground_truth_issue"]
        key = issue["github_id"]
        docs[key] = (
            f"[{row['repo_full_name']}] {issue['title']} Labels: {', '.join(sorted(issue['labels']))} {(issue['body'] or '')[:2000]}"
        )
        queries.append(
            (
                key,
                " ".join(
                    row["contributor_languages"] + row["contributor_prior_work"][:5]
                ),
            )
        )
    model = get_embedder(provider)
    start = time.perf_counter()
    model.encode_query("warm up the embedding provider")
    init = time.perf_counter() - start
    start = time.perf_counter()
    vectors = model.encode_documents(list(docs.values()))
    elapsed = time.perf_counter() - start
    ranks = []
    latency = []
    for key, query in queries:
        start = time.perf_counter()
        q = model.encode_query(query)
        order = np.argsort(-(vectors @ q), kind="stable")
        latency.append((time.perf_counter() - start) * 1000)
        ranks.append(list(order).index(list(docs).index(key)) + 1)

    def avg(x):
        return sum(x) / len(ranks)

    return dict(
        version=model.version,
        device=getattr(model, "device", "remote"),
        dataset=digest(json.dumps(items, sort_keys=True)),
        queries=len(ranks),
        documents=len(docs),
        k=k,
        recall=avg(int(r <= k) for r in ranks),
        mrr=avg(1 / r for r in ranks),
        ndcg=avg(1 / math.log2(r + 1) if r <= k else 0 for r in ranks),
        init_s=init,
        docs_per_second=len(docs) / elapsed,
        p50_ms=float(np.median(latency)),
        p95_ms=float(np.percentile(latency, 95)),
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["local", "gemini"], default="local")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.provider, args.k, args.limit), indent=2))
