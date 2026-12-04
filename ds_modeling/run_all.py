from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from lightgbm import LGBMClassifier

from ds_modeling.abstention import (
    calibrate_probabilities,
    fit_probability_calibrator,
    isotonic_risk_coverage,
)
from ds_modeling.config import (
    ARTIFACTS_DIR,
    BOOTSTRAP_ITERATIONS,
    DATABASE_URL,
    PERMUTATION_ITERATIONS,
    RANDOM_SEED,
    REPLAY_DATASET_PATH,
    REPO_HISTORY_SMOOTHING,
    SURVIVAL_DATA_PATH,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from ds_modeling.features import (
    align_feature_columns,
    build_features,
    load_issue_rows,
    select_target,
    temporal_split,
)
from ds_modeling.stats_eval import (
    cohort_slice_report,
    retrieval_score_report,
)
from ds_modeling.survival_model import fit_survival_models, load_survival_data
from src.evals.run_evals import run_retrieval_ablation

sns.set_theme(style="whitegrid", context="talk")


def _empty_plot(path: Path, title: str, message: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    axis.set_title(title)
    axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _write_plots(
    output_dir: Path,
    slice_report: pd.DataFrame,
    test_targets: np.ndarray | None,
    test_probabilities: np.ndarray | None,
    retrieval_abstention: dict[str, Any],
    survival_path: Path | None,
    survival_data_path: str | None,
) -> None:
    calibration_path = output_dir / "calibration.png"
    if (
        test_targets is not None
        and test_probabilities is not None
        and len(np.unique(test_targets)) > 1
    ):
        observed, predicted = calibration_curve(
            test_targets, test_probabilities, n_bins=min(10, max(2, len(test_targets) // 5))
        )
        figure, axis = plt.subplots(figsize=(7, 6))
        axis.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
        axis.plot(predicted, observed, marker="o", linewidth=2, label="Calibrated model")
        axis.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction")
        axis.set_title("Probability calibration (temporal test set)")
        axis.legend()
        figure.tight_layout()
        figure.savefig(calibration_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
    else:
        _empty_plot(calibration_path, "Probability calibration", "Test set needs both target classes.")

    coverage_path = output_dir / "risk_coverage.png"
    retrieval_curves = retrieval_abstention.get("per_method", {})
    plotted_curves = 0
    figure, axis = plt.subplots(figsize=(8, 6))
    for method, result in retrieval_curves.items():
        if result.get("status") != "complete":
            continue
        curve = result["risk_coverage"]
        axis.plot(curve["coverage"], curve["risk"], linewidth=2, label=method.upper())
        plotted_curves += 1
    if plotted_curves:
        axis.set(xlabel="Query coverage", ylabel="Miss rate among accepted queries")
        axis.set_title("Isotonic retrieval-hit risk–coverage")
        axis.legend()
        figure.tight_layout()
        figure.savefig(coverage_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
    else:
        plt.close(figure)
        _empty_plot(coverage_path, "Retrieval risk–coverage", "Per-query retrieval calibration unavailable.")

    cohort_path = output_dir / "cohort_slices.png"
    repo_slices = slice_report[slice_report.get("cohort_type", pd.Series(dtype=str)) == "repository"]
    if not repo_slices.empty:
        figure, axis = plt.subplots(figsize=(10, max(5, 0.45 * len(repo_slices))))
        sns.barplot(data=repo_slices, x="positive_rate", y="cohort", ax=axis, color="#4472C4")
        axis.set(xlabel="Positive target rate", ylabel="Repository")
        axis.set_title("Test-set outcome rate by repository")
        figure.tight_layout()
        figure.savefig(cohort_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
    else:
        _empty_plot(cohort_path, "Cohort slices", "No test-set cohort slices were available.")

    if survival_path is not None:
        _plot_survival(survival_path, str(survival_data_path))


def _plot_survival(path: Path, data_path: str | None) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    try:
        from lifelines import KaplanMeierFitter

        if data_path is None:
            raise ValueError("A survival data path is required to draw the survival plot.")
        survival = load_survival_data(data_path)
        clean = survival.copy()
        clean["duration_days"] = pd.to_numeric(clean["duration_days"], errors="coerce")
        clean["event_observed"] = pd.to_numeric(clean["event_observed"], errors="coerce")
        clean = clean.dropna(subset=["duration_days", "event_observed"])
        clean = clean[(clean["duration_days"] > 0) & clean["event_observed"].isin([0, 1])]
        KaplanMeierFitter().fit(
            clean["duration_days"], event_observed=clean["event_observed"]
        ).plot_survival_function(ax=axis, ci_show=True)
        axis.set(xlabel="Days", ylabel="Probability not yet resolved")
        axis.set_title("Kaplan–Meier resolution curve")
        figure.tight_layout()
        figure.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def _model_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
    return {
        "roc_auc": (
            float(roc_auc_score(targets, probabilities))
            if len(np.unique(targets)) > 1
            else None
        ),
        "pr_auc": (
            float(average_precision_score(targets, probabilities))
            if len(np.unique(targets)) > 1
            else None
        ),
        "brier_score": float(brier_score_loss(targets, probabilities)),
    }


def _retrieval_abstention_report(per_query: pd.DataFrame) -> dict[str, Any]:
    ordered = per_query.copy()
    ordered["pr_created_at"] = pd.to_datetime(
        ordered["pr_created_at"], utc=True, errors="coerce"
    )
    if ordered["pr_created_at"].isna().any():
        raise ValueError("Retrieval per-query rows must have valid pr_created_at timestamps.")
    ordered = ordered.sort_values(
        ["pr_created_at", "query_index"], kind="mergesort"
    ).reset_index(drop=True)
    if len(ordered) < 3:
        raise ValueError("Isotonic retrieval abstention requires at least three queries.")
    boundary_index = min(int(np.ceil(0.70 * len(ordered))) - 1, len(ordered) - 2)
    calibration_cutoff = ordered.loc[boundary_index, "pr_created_at"]
    calibration_rows = ordered[ordered["pr_created_at"] <= calibration_cutoff]
    evaluation_rows = ordered[ordered["pr_created_at"] > calibration_cutoff]
    if calibration_rows.empty or evaluation_rows.empty:
        raise ValueError("Chronological retrieval calibration split is empty.")

    per_method: dict[str, Any] = {}
    for method in ("dense", "bm25", "rrf"):
        per_method[method] = isotonic_risk_coverage(
            calibration_rows[f"{method}_score"].to_numpy(dtype=float),
            calibration_rows[f"{method}_hit@5"].to_numpy(dtype=int),
            evaluation_rows[f"{method}_score"].to_numpy(dtype=float),
            evaluation_rows[f"{method}_hit@5"].to_numpy(dtype=int),
        )
    return {
        "status": "complete",
        "target": "hit@5",
        "calibration_strategy": "chronological 70/30 holdout by PR creation time",
        "calibration_cutoff": calibration_cutoff.isoformat(),
        "per_method": per_method,
    }


def run(
    database_url: str = DATABASE_URL,
    output_dir: Path = ARTIFACTS_DIR,
    survival_data_path: str | None = SURVIVAL_DATA_PATH,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_query_path = output_dir / "retrieval_per_query.parquet"
    run_retrieval_ablation(
        str(REPLAY_DATASET_PATH),
        per_query_output_path=str(per_query_path),
    )
    per_query = pd.read_parquet(per_query_path).sort_values(
        "query_index", kind="mergesort"
    ).reset_index(drop=True)
    retrieval_statistics = retrieval_score_report(
        per_query,
        BOOTSTRAP_ITERATIONS,
        PERMUTATION_ITERATIONS,
        RANDOM_SEED,
    )
    retrieval_abstention = _retrieval_abstention_report(per_query)

    issues = load_issue_rows(database_url)
    target_selection = select_target(issues)
    selected_target = str(target_selection["selected_target"])
    dataset = build_features(
        issues,
        target_column=selected_target,
        repo_history_smoothing=REPO_HISTORY_SMOOTHING,
    )
    splits = temporal_split(dataset, TRAIN_FRACTION, VALIDATION_FRACTION)
    train_x, validation_x, test_x = align_feature_columns(
        splits.train.features, splits.validation.features, splits.test.features
    )
    positive_count = int(dataset.target.sum())
    counts = {
        "all": int(len(dataset.target)),
        "train": int(len(splits.train.target)),
        "validation": int(len(splits.validation.target)),
        "test": int(len(splits.test.target)),
        "positive": positive_count,
        "negative": int(len(dataset.target) - positive_count),
        "positive_rate": float(dataset.target.mean()),
        "retrieval_queries": int(len(per_query)),
    }

    summary: dict[str, Any] = {
        "data": {
            "source": "PostgreSQL issues table (db/init.sql)",
            "target": selected_target,
            "target_selection": target_selection,
            "temporal_split": {
                "strategy": "chronological quantiles",
                "train_fraction_requested": TRAIN_FRACTION,
                "validation_fraction_requested": VALIDATION_FRACTION,
                "test_fraction_requested": 1.0 - TRAIN_FRACTION - VALIDATION_FRACTION,
                "cutoffs": splits.cutoffs,
            },
            "counts": counts,
            "feature_columns": list(train_x.columns),
            "limitations": [
                "Issue rows are current snapshots; the schema has no closed_at or resolved_at timestamp.",
                "Repository historical PR rates use linked-PR labels for strictly earlier issue "
                "creation timestamps; the schema has no time when those labels became known.",
                "Retrieval metrics are generated by the existing replay evaluator; its BM25 channel "
                "is the evaluator's lexical-overlap score, not a new retrieval implementation.",
            ],
        },
        "classification": {"status": "unavailable"},
        "statistics": retrieval_statistics,
        "abstention": retrieval_abstention,
        "survival": {"status": "unavailable"},
    }
    val_targets = np.asarray(splits.validation.target, dtype=int)
    test_targets = np.asarray(splits.test.target, dtype=int)
    val_probabilities: np.ndarray | None = None
    test_probabilities: np.ndarray | None = None
    slice_report = pd.DataFrame(
        columns=["cohort_type", "cohort", "n", "positive_rate", "accuracy", "precision"]
    )

    if len(train_x) == 0 or len(np.unique(splits.train.target)) < 2:
        summary["classification"]["reason"] = (
            "Training split is empty or contains only one target class."
        )
    elif len(validation_x) == 0 or len(test_x) == 0:
        summary["classification"]["reason"] = (
            "Temporal validation and test splits must both contain observations."
        )
    else:
        train_positive = int(splits.train.target.sum())
        train_negative = int(len(splits.train.target) - train_positive)
        scale_pos_weight = (
            train_negative / train_positive if train_positive > 0 else 1.0
        )
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            random_state=RANDOM_SEED,
            scale_pos_weight=scale_pos_weight,
            verbosity=-1,
        )
        model.fit(train_x, splits.train.target)
        raw_validation_probabilities = model.predict_proba(validation_x)[:, 1]
        raw_test_probabilities = model.predict_proba(test_x)[:, 1]
        calibrator, calibration_reason = fit_probability_calibrator(
            raw_validation_probabilities, val_targets
        )
        val_probabilities = calibrate_probabilities(raw_validation_probabilities, calibrator)
        test_probabilities = calibrate_probabilities(raw_test_probabilities, calibrator)
        summary["classification"] = {
            "status": "complete",
            "model": "LightGBM binary classifier",
            "target": selected_target,
            "training_class_balance": {
                "positive": train_positive,
                "negative": train_negative,
                "scale_pos_weight": scale_pos_weight,
            },
            "test_metrics": _model_metrics(test_targets, test_probabilities),
            "calibration": {
                "method": "sigmoid (Platt scaling)",
                "fitted": calibrator is not None,
                "reason": calibration_reason,
            },
        }
        test_predictions = (test_probabilities >= 0.5).astype(int)
        slice_report = cohort_slice_report(
            splits.test.metadata, splits.test.target, test_predictions
        )
        summary["classification"]["cohort_slice_rows"] = int(len(slice_report))

    if survival_data_path:
        survival_rows = load_survival_data(survival_data_path)
        summary["survival"] = fit_survival_models(survival_rows)
        survival_plot_path: Path | None = output_dir / "survival_km.png"
    else:
        summary["survival"] = {
            "status": "skipped",
            "reason": (
                "No DS_SURVIVAL_DATA supplied. The live issues schema and replay artifact do not "
                "contain resolution timestamps; provide CSV/Parquet with duration_days and "
                "event_observed, plus optional text_*, metadata_*, and profile_* covariates."
            ),
        }
        survival_plot_path = None

    slice_report.to_csv(output_dir / "slice_report.csv", index=False)
    _write_plots(
        output_dir,
        slice_report,
        test_targets if len(test_targets) else None,
        test_probabilities,
        retrieval_abstention,
        survival_plot_path,
        survival_data_path,
    )
    summary_path = output_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Data science artifacts written to {output_dir}")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline issue triage statistical analyses.")
    parser.add_argument("--database-url", default=DATABASE_URL)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--survival-data", default=SURVIVAL_DATA_PATH)
    arguments = parser.parse_args()
    run(arguments.database_url, arguments.output_dir, arguments.survival_data)


if __name__ == "__main__":
    main()
