from __future__ import annotations

import numpy as np
import pandas as pd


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
