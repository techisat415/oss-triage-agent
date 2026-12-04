from __future__ import annotations
import json
import math
from pathlib import Path
import httpx
import numpy as np
from src.config import settings
from src.retrieval.hybrid_search import get_embedder
from src.agent.tools import generate_patch_plan
from src.agent.schemas import PatchPlan


def ndcg_at_k(ranked_ids: list[str], ground_truth_id: str, k: int = 10) -> float:
    for idx, doc_id in enumerate(ranked_ids[:k]):
        if doc_id == ground_truth_id:
            return 1.0 / math.log2(idx + 2)
    return 0.0


def recall_at_k(ranked_ids: list[str], ground_truth_id: str, k: int = 10) -> float:
    return 1.0 if ground_truth_id in ranked_ids[:k] else 0.0


def tokenize(text: str) -> set[str]:
    return {w.strip(".,:;()[]{}'\"`").lower() for w in text.split() if len(w) > 2}


def run_retrieval_ablation(
    dataset_path: str = "src/evals/replay_dataset.json",
    per_query_output_path: str | None = None,
) -> list[dict]:
    samples = json.loads(Path(dataset_path).read_text())
    embedder = get_embedder()

    # Build corpus of all benchmark issues (representing the pre-PR candidate pool)
    corpus = []
    for s in samples:
        iss = s["ground_truth_issue"]
        doc_text = f"[{s['repo_full_name']}] {iss['title']}\nLabels: {', '.join(iss['labels'])}\n{iss['body']}"
        corpus.append({
            "github_id": iss["github_id"],
            "repo_full_name": s["repo_full_name"],
            "number": iss["number"],
            "title": iss["title"],
            "body": iss["body"],
            "labels": iss["labels"],
            "tokens": tokenize(doc_text),
            "doc_text": doc_text,
        })

    doc_embeddings = embedder.encode([c["doc_text"] for c in corpus], normalize_embeddings=True)

    metrics = {
        "BM25_Only": {"recall@10": [], "ndcg@10": []},
        "Vector_Only": {"recall@10": [], "ndcg@10": []},
        "Hybrid_RRF_Rerank": {"recall@10": [], "ndcg@10": []},
    }
    per_query_rows = []

    for query_index, s in enumerate(samples):
        gt_id = s["ground_truth_issue"]["github_id"]
        # Reconstruct contributor query + profile from prior work BEFORE the PR existed
        prior_context = "; ".join(s["contributor_prior_work"][:5])
        query_text = f"{s['repo_full_name']} {' '.join(s['contributor_languages'])} {prior_context}"
        query_tokens = tokenize(query_text)

        q_vec = embedder.encode(
            f"Represent this sentence for searching relevant passages: {query_text}",
            normalize_embeddings=True,
        )

        # 1. Lexical / BM25-style overlap score
        bm25_scores = []
        for idx, c in enumerate(corpus):
            overlap = len(query_tokens & c["tokens"]) / (math.log(len(c["tokens"]) + 2))
            bm25_scores.append((c["github_id"], overlap))
        bm25_scores.sort(key=lambda x: x[1], reverse=True)
        bm25_ranked = [doc_id for doc_id, _ in bm25_scores]

        # 2. Dense Vector similarity
        sims = np.dot(doc_embeddings, q_vec)
        vec_scores = [(corpus[i]["github_id"], float(sims[i])) for i in range(len(corpus))]
        vec_scores.sort(key=lambda x: x[1], reverse=True)
        vec_ranked = [doc_id for doc_id, _ in vec_scores]
        dense_score_map = dict(vec_scores)

        # 3. Hybrid RRF + Repo/Language Personalization Reranker
        bm25_rank_map = {doc_id: rank + 1 for rank, (doc_id, _) in enumerate(bm25_scores)}
        vec_rank_map = {doc_id: rank + 1 for rank, (doc_id, _) in enumerate(vec_scores)}

        hybrid_scores = []
        for i, c in enumerate(corpus):
            doc_id = c["github_id"]
            rrf = (1.0 / (60 + bm25_rank_map[doc_id])) + (1.0 / (60 + vec_rank_map[doc_id]))
            repo_boost = 0.015 if c["repo_full_name"] == s["repo_full_name"] else 0.0
            hybrid_scores.append((doc_id, rrf + repo_boost))
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        hybrid_ranked = [doc_id for doc_id, _ in hybrid_scores]
        hybrid_rank_map = {
            doc_id: rank + 1 for rank, (doc_id, _) in enumerate(hybrid_scores)
        }
        hybrid_score_map = dict(hybrid_scores)

        for name, ranked_list in [
            ("BM25_Only", bm25_ranked),
            ("Vector_Only", vec_ranked),
            ("Hybrid_RRF_Rerank", hybrid_ranked),
        ]:
            metrics[name]["recall@10"].append(recall_at_k(ranked_list, gt_id, 10))
            metrics[name]["ndcg@10"].append(ndcg_at_k(ranked_list, gt_id, 10))

        bm25_score_map = dict(bm25_scores)
        per_query_rows.append({
            "query_index": query_index,
            "repo_full_name": s["repo_full_name"],
            "pr_created_at": s.get("pr_created_at"),
            "ground_truth_issue_id": gt_id,
            "dense_score": dense_score_map[gt_id],
            "dense_rank": vec_rank_map[gt_id],
            "dense_hit@5": int(vec_rank_map[gt_id] <= 5),
            "dense_hit@10": int(vec_rank_map[gt_id] <= 10),
            "bm25_score": bm25_score_map[gt_id],
            "bm25_rank": bm25_rank_map[gt_id],
            "bm25_hit@5": int(bm25_rank_map[gt_id] <= 5),
            "bm25_hit@10": int(bm25_rank_map[gt_id] <= 10),
            "rrf_score": hybrid_score_map[gt_id],
            "rrf_rank": hybrid_rank_map[gt_id],
            "rrf_hit@5": int(hybrid_rank_map[gt_id] <= 5),
            "rrf_hit@10": int(hybrid_rank_map[gt_id] <= 10),
        })

    if per_query_output_path is not None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Writing per-query Parquet output requires pandas and pyarrow."
            ) from exc
        output_path = Path(per_query_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(per_query_rows).to_parquet(output_path, index=False)
        print(f"Saved per-query retrieval metrics to {output_path}")

    print("\n=== Historical Replay Retrieval Benchmark ===")
    print(f"Total replay queries evaluated: {len(samples)}")
    for name, vals in metrics.items():
        r10 = sum(vals["recall@10"]) / len(vals["recall@10"]) * 100
        n10 = sum(vals["ndcg@10"]) / len(vals["ndcg@10"]) * 100
        print(f"  {name:<20} | Recall@10: {r10:5.1f}% | NDCG@10: {n10:5.1f}%")

    return samples


def run_grounding_eval(samples: list[dict], num_checks: int = 5) -> None:
    headers = {
        "Authorization": f"Bearer {settings.github_token}",
        "Accept": "application/vnd.github+json",
    }
    schema_valid = 0
    total_cited_paths = 0
    grounded_paths = 0

    with httpx.Client(headers=headers, timeout=20.0) as client:
        for s in samples[:num_checks]:
            repo = s["repo_full_name"]
            oid = s["base_commit_oid"]
            iss = s["ground_truth_issue"]

            # Fetch exact git tree BEFORE the PR was merged
            tree_resp = client.get(
                f"https://api.github.com/repos/{repo}/git/trees/{oid}",
                params={"recursive": "1"},
            )
            if tree_resp.status_code != 200:
                continue
            valid_tree = {
                item["path"]
                for item in tree_resp.json().get("tree", [])
                if item.get("type") == "blob"
            }
            sample_paths = sorted(valid_tree)[:350]

            context = (
                f"Issue #{iss['number']}: {iss['title']}\n"
                f"Body: {iss['body'][:1200]}\n"
                f"Valid repository file paths: {sample_paths}"
            )
            raw_json = generate_patch_plan(repo, iss["number"], context)
            plan = PatchPlan.model_validate_json(raw_json)
            schema_valid += 1

            for tf in plan.target_files:
                total_cited_paths += 1
                if tf.file_path in valid_tree:
                    grounded_paths += 1

    print("\n=== Agent Schema & File-Path Grounding Eval ===")
    print(f"  JSON Schema Compliance : {schema_valid}/{num_checks} ({schema_valid / max(num_checks, 1) * 100:.1f}%)")
    ground_pct = (grounded_paths / total_cited_paths * 100) if total_cited_paths else 100.0
    print(f"  File-Path Grounding    : {grounded_paths}/{total_cited_paths} ({ground_pct:.1f}%)")


if __name__ == "__main__":
    samples = run_retrieval_ablation()
    run_grounding_eval(samples, num_checks=5)