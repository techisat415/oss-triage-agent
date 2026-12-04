from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def paired_bootstrap_ci(
    first: np.ndarray,
    second: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("Paired metrics must be one-dimensional arrays of equal length.")
    if len(first) == 0 or iterations < 1:
        raise ValueError("Bootstrap requires paired observations and at least one iteration.")
    differences = first - second
    rng = np.random.default_rng(seed)
    samples = np.empty(iterations, dtype=float)
    for index in range(iterations):
        samples[index] = rng.choice(differences, size=len(differences), replace=True).mean()
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "mean_difference": float(differences.mean()),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "n": int(len(differences)),
    }


def paired_permutation_test(
    first: np.ndarray,
    second: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, float | int]:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("Paired metrics must be one-dimensional arrays of equal length.")
    if len(first) == 0 or iterations < 1:
        raise ValueError("Permutation test requires paired observations and at least one iteration.")
    differences = first - second
    observed = abs(float(differences.mean()))
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(iterations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(differences))
        exceedances += abs(float(np.mean(differences * signs))) >= observed
    return {
        "observed_absolute_difference": observed,
        "p_value_two_sided": (exceedances + 1) / (iterations + 1),
        "iterations": iterations,
        "n": int(len(differences)),
    }


def retrieval_score_report(
    per_query: pd.DataFrame,
    bootstrap_iterations: int,
    permutation_iterations: int,
    seed: int,
) -> dict[str, object]:
    methods = ("dense", "bm25", "rrf")
    required = {
        f"{method}_{suffix}"
        for method in methods
        for suffix in ("score", "hit@5", "hit@10")
    }
    missing = required.difference(per_query.columns)
    if missing:
        raise ValueError(
            f"Per-query retrieval data is missing columns: {', '.join(sorted(missing))}"
        )
    if per_query.empty:
        raise ValueError("Per-query retrieval data is empty.")

    scores: dict[str, np.ndarray] = {}
    hits: dict[str, np.ndarray] = {}
    method_report: dict[str, dict[str, object]] = {}
    for method in methods:
        method_scores = pd.to_numeric(per_query[f"{method}_score"], errors="coerce").to_numpy()
        hit5 = pd.to_numeric(per_query[f"{method}_hit@5"], errors="coerce").to_numpy()
        hit10 = pd.to_numeric(per_query[f"{method}_hit@10"], errors="coerce").to_numpy()
        if not np.isfinite(method_scores).all():
            raise ValueError(f"{method} retrieval scores contain missing or non-finite values.")
        if not np.isin(hit5, [0, 1]).all() or not np.isin(hit10, [0, 1]).all():
            raise ValueError(f"{method} hit@k columns must contain only binary values.")
        scores[method] = method_scores.astype(float)
        hits[method] = hit5.astype(int)
        hit5_rate_ci = paired_bootstrap_ci(
            hit5, np.zeros_like(hit5), bootstrap_iterations, seed
        )
        method_report[method] = {
            "hit@5_rate": float(hit5.mean()),
            "hit@5_rate_bootstrap_95_ci": {
                "lower": hit5_rate_ci["ci_95_lower"],
                "upper": hit5_rate_ci["ci_95_upper"],
            },
            "hit@10_rate": float(hit10.mean()),
            "hit@5_base_rate": float(hit5.mean()),
            "score_roc_auc_for_hit@5": (
                float(roc_auc_score(hit5, method_scores))
                if len(np.unique(hit5)) > 1
                else None
            ),
            "score_pr_auc_for_hit@5": (
                float(average_precision_score(hit5, method_scores))
                if len(np.unique(hit5)) > 1
                else None
            ),
        }

    comparisons: dict[str, dict[str, object]] = {}
    for comparator in ("dense", "bm25"):
        comparisons[f"rrf_vs_{comparator}_hit@5"] = {
            "paired_bootstrap_95_ci": paired_bootstrap_ci(
                hits["rrf"], hits[comparator], bootstrap_iterations, seed
            ),
            "paired_permutation_test": paired_permutation_test(
                hits["rrf"], hits[comparator], permutation_iterations, seed
            ),
        }
    return {
        "status": "complete",
        "source": "src/evals/run_evals.py per-query retrieval output",
        "n_queries": int(len(per_query)),
        "target": "hit@5",
        "per_method": method_report,
        "paired_comparisons": comparisons,
    }


def cohort_slice_report(
    metadata: pd.DataFrame,
    targets: pd.Series,
    predictions: np.ndarray,
) -> pd.DataFrame:
    if not (len(metadata) == len(targets) == len(predictions)):
        raise ValueError("Metadata, targets, and predictions must have equal lengths.")
    if len(metadata) == 0:
        return pd.DataFrame(
            columns=["cohort_type", "cohort", "n", "positive_rate", "accuracy", "precision"]
        )
    report_rows: list[dict[str, object]] = []
    target_values = np.asarray(targets, dtype=int)
    prediction_values = np.asarray(predictions, dtype=int)

    for cohort_type, values in (
        ("repository", metadata["repo_full_name"].fillna("unknown").astype(str)),
        (
            "label",
            metadata["labels"].map(
                lambda labels: sorted(labels) if isinstance(labels, (list, tuple, set)) else []
            ),
        ),
    ):
        cohorts = values if cohort_type == "repository" else values.explode()
        for cohort in sorted(set(cohorts.dropna().astype(str))):
            mask = values.eq(cohort) if cohort_type == "repository" else values.map(
                lambda labels: cohort in labels
            )
            selected_targets = target_values[np.asarray(mask)]
            selected_predictions = prediction_values[np.asarray(mask)]
            true_positives = int(((selected_targets == 1) & (selected_predictions == 1)).sum())
            predicted_positives = int((selected_predictions == 1).sum())
            report_rows.append(
                {
                    "cohort_type": cohort_type,
                    "cohort": cohort,
                    "n": int(len(selected_targets)),
                    "positive_rate": float(selected_targets.mean()),
                    "accuracy": float((selected_targets == selected_predictions).mean()),
                    "precision": (
                        true_positives / predicted_positives if predicted_positives else None
                    ),
                }
            )
    return pd.DataFrame(report_rows)
