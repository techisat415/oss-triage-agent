from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

def load_survival_data(path: str | Path) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Survival data file does not exist: {data_path}")
    if data_path.suffix.lower() == ".csv":
        return pd.read_csv(data_path)
    if data_path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(data_path)
    raise ValueError("Survival data must be a CSV or Parquet file.")


def fit_survival_models(rows: pd.DataFrame) -> dict[str, Any]:
    required = {"duration_days", "event_observed"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(
            "Survival data requires explicit duration_days and event_observed columns; "
            f"missing: {', '.join(sorted(missing))}."
        )

    from lifelines import CoxPHFitter, KaplanMeierFitter

    clean = rows.copy()
    clean["duration_days"] = pd.to_numeric(clean["duration_days"], errors="coerce")
    clean["event_observed"] = pd.to_numeric(clean["event_observed"], errors="coerce")
    clean = clean.dropna(subset=["duration_days", "event_observed"])
    clean = clean[(clean["duration_days"] > 0) & clean["event_observed"].isin([0, 1])]
    if clean.empty:
        raise ValueError("Survival data has no valid positive durations and binary event indicators.")

    non_outcome = {"duration_days", "event_observed"}
    covariate_columns = [column for column in clean.columns if column not in non_outcome]
    if covariate_columns:
        covariates = pd.get_dummies(
            clean[covariate_columns], drop_first=True, dtype=float
        )
        modeling_data = pd.concat(
            [clean[["duration_days", "event_observed"]], covariates], axis=1
        ).dropna()
        constant_columns = [
            column for column in covariates if modeling_data[column].nunique() <= 1
        ]
        modeling_data = modeling_data.drop(columns=constant_columns)
    else:
        modeling_data = clean[["duration_days", "event_observed"]].copy()

    if modeling_data["event_observed"].sum() == 0:
        raise ValueError("Survival data contains no observed events.")

    km = KaplanMeierFitter().fit(
        modeling_data["duration_days"], event_observed=modeling_data["event_observed"]
    )
    result: dict[str, Any] = {
        "status": "complete",
        "n": int(len(modeling_data)),
        "events": int(modeling_data["event_observed"].sum()),
        "median_duration_days": (
            float(km.median_survival_time_)
            if pd.notna(km.median_survival_time_)
            and math.isfinite(float(km.median_survival_time_))
            else None
        ),
        "modalities": {},
        "ablation": {},
    }
    feature_columns = [
        column for column in modeling_data.columns if column not in non_outcome
    ]
    if not feature_columns:
        result["status"] = "kaplan_meier_only"
        result["ablation_status"] = "No covariates supplied for Cox modality ablation."
        return result

    def fit_cox(columns: list[str]) -> float:
        cox = CoxPHFitter()
        cox.fit(
            modeling_data[["duration_days", "event_observed", *columns]],
            duration_col="duration_days",
            event_col="event_observed",
        )
        return float(cox.concordance_index_)

    result["full_model_concordance"] = fit_cox(feature_columns)
    modality_columns = {
        modality: [column for column in feature_columns if column.startswith(prefix)]
        for modality, prefix in (
            ("text", "text_"),
            ("metadata", "metadata_"),
            ("profile", "profile_"),
        )
    }
    modality_columns = {name: columns for name, columns in modality_columns.items() if columns}
    result["modalities"] = {name: len(columns) for name, columns in modality_columns.items()}
    if not modality_columns:
        result["ablation_status"] = (
            "No text_, metadata_, or profile_ covariate columns; ablation was not run."
        )
        return result

    for modality, columns in modality_columns.items():
        retained = [column for column in feature_columns if column not in columns]
        result["ablation"][f"without_{modality}"] = (
            fit_cox(retained) if retained else None
        )
    return result
