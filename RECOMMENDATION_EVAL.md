# Recommendation evaluation

## Fixed candidate replay

Run from the checkout with the normal project dependencies. To compare the original implementation against the same cases, load the baseline code from a temporary directory.

```sh
baseline=$(mktemp -d)
git archive 057de97 src | tar -x -C "$baseline"
PYTHONPATH="$baseline" .venv/bin/python scripts/evaluate_recommendations.py
PYTHONPATH=. .venv/bin/python scripts/evaluate_recommendations.py
```

The nine queries in `tests/ranking_cases.json` each have six synthetic issues. Each row holds a hand-assigned relevance grade (0 irrelevant, 1 topical but broad, 2 directly relevant), an independent actionable flag, title, description and optional difficulty override. These are development cases used during tuning, with judgments by the implementer. They do not estimate population precision. Two directly relevant examples and one broad example per query cap possible P@5 at 0.60.

`tests/ranking_scores.json` freezes scores in row order. Qwen encoded each title plus a space and the description as a document. Dense scores use dot products with the query embedding. Profile scores use the document embedding of "React Python", also used as the generic search query. Lexical scores use the existing in-memory BM25 helper from code retrieval on the six documents and query tokens. This approximates lexical retrieval for the replay. Production PostgreSQL also weights titles and includes labels and repository names.

The script fuses the frozen channels and exercises the recommendation loop, filtering, ranking and selection. GitHub discovery returns no new candidates. Verification accepts each fixture and writes are mocked. Network, embedding and LLM calls during replay are all zero. Per-query replay time is the median of seven runs.

| Measure | 057de97 | Revised |
| --- | ---: | ---: |
| Precision@5, missing slots count as misses | 22/45 | 25/45 |
| Mean NDCG@5, gain 2^grade − 1 | 0.636 | 0.907 |
| Actionable in first five, total | 14 | 16 |
| Accepted after simulated verification | 39 | 25 |
| Explicit technology or difficulty violations / all returned | 4/39 | 0/25 |
| Mean replay time | 0.75 ms | 0.84 ms |

The violation check separately marks wrong technologies and difficulty in the two React cases and Python case. Restricting the denominator to these searches gives 4/14 and 0/9. A topically weak issue can still meet an explicit technology constraint.

| Query | First before | First after |
| --- | --- | --- |
| Backend concurrency | Backend concurrency tracking issue | Race condition in the HTTP request worker pool |
| React hooks and state management | React state management hooks roadmap | React hooks lose state after remount |
| Python machine learning | Python learning resources | Python classifier training crashes |
| Database transactions | Database transaction roadmap | Database transaction leaks on timeout |
| Compiler backend | Compiler backend roadmap | Compiler backend emits invalid bytecode |

The revised list can still rank broad work first. For operating systems, a roadmap outranked the scheduler issue. A frozen candidate cutoff also excluded the page fault issue. Relevance gating cannot recover missing candidates.

## Live smoke tests

The same two requests ran in sequence per revision against fresh isolated pgvector indexes, an empty developer profile, warmed local Qwen and live GitHub. The table reports complete recommendation wall time, API attempts, embedding batches or query calls recorded by the existing trace, and ambiguous-blocker assessments. No patch generation was requested.

| Query | Revision | Seconds | GitHub | Embedding | Blocker assessments | Checked | Verified results |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Backend issues related to concurrency, medium | 057de97 | 6.68 | 11 | 3 | 0 | 1 | 1 |
| Same | Revised | 6.29 | 8 | 3 | 0 | 0 | 0 |
| Beginner issues in React, any | 057de97 | 12.09 | 23 | 10 | 1 | 7 | 5 |
| Same | Revised | 16.15 | 32 | 10 | 2 | 11 | 5 |

The original backend search recommended cross-source join performance tracking. Live candidates changed between runs. The revised run rejected a runtime backend-selection issue before verification. The fixed replay tests the join case against both versions. React still returned the combobox keyboard issue, but verified more candidates. An intermediate React run with a second discovery batch and a Gemini 503 took 44.43 seconds, and a later run took 20.02 seconds. These samples show variable latency. They cannot establish a speedup or isolate the cost of ranking. Scoring itself adds no remote requests. Additional checks can still invoke existing blocker assessment.
