from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ISSUE_QUERY = """
SELECT github_id, repo_full_name, issue_number, title, body, labels,
       has_linked_pr, created_at
FROM issues
"""


@dataclass
class FeatureDataset:
    features: pd.DataFrame
    target: pd.Series
    metadata: pd.DataFrame


@dataclass
class TemporalSplits:
    train: FeatureDataset
    validation: FeatureDataset
    test: FeatureDataset
    cutoffs: dict[str, str]


def load_issue_rows(database_url: str) -> pd.DataFrame:
    """Read the fields available in db/init.sql without importing service settings."""
    import psycopg

    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(ISSUE_QUERY)
            rows = cursor.fetchall()
            columns = [column.name for column in cursor.description]
    return pd.DataFrame(rows, columns=columns)


def build_features(rows: pd.DataFrame) -> FeatureDataset:
    required = {
        "github_id", "repo_full_name", "issue_number", "title", "body",
        "labels", "has_linked_pr", "created_at",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Issue data is missing required columns: {', '.join(sorted(missing))}")
    if rows.empty:
        raise ValueError("Issue data is empty.")

    created_at = pd.to_datetime(rows["created_at"], utc=True, errors="coerce")
    valid = created_at.notna()
    rows = rows.loc[valid].copy()
    created_at = created_at.loc[valid]
    if rows.empty:
        raise ValueError("No issue rows have a valid created_at timestamp.")
    target_values = pd.to_numeric(rows["has_linked_pr"], errors="coerce")
    if target_values.isna().any() or not target_values.isin([0, 1]).all():
        raise ValueError("has_linked_pr must contain only non-null boolean values.")

    titles = rows["title"].fillna("").astype(str)
    bodies = rows["body"].fillna("").astype(str)
    labels = rows["labels"].map(
        lambda value: value if isinstance(value, (list, tuple, set)) else []
    )
    label_features = pd.DataFrame(
        [
            {f"label:{label}": 1 for label in issue_labels if isinstance(label, str)}
            for issue_labels in labels
        ],
        index=rows.index,
    ).fillna(0)
    repos = pd.get_dummies(rows["repo_full_name"].fillna("unknown"), prefix="repo", dtype=float)

    features = pd.DataFrame(index=rows.index)
    features["issue_number"] = pd.to_numeric(rows["issue_number"], errors="coerce").fillna(0)
    features["title_chars"] = titles.str.len()
    features["body_chars"] = bodies.str.len()
    features["title_words"] = titles.str.split().str.len()
    features["body_words"] = bodies.str.split().str.len()
    features["created_year"] = created_at.dt.year
    features["created_month"] = created_at.dt.month
    features["created_weekday"] = created_at.dt.weekday
    features = pd.concat([features, repos, label_features], axis=1).fillna(0)
    target = target_values.astype(int).rename("has_linked_pr")
    metadata_columns = [
        column for column in ("github_id", "repo_full_name", "labels", "created_at")
        if column in rows
    ]
    metadata = rows[metadata_columns].copy()
    metadata["created_at"] = created_at
    return FeatureDataset(features=features, target=target, metadata=metadata)


def temporal_split(
    dataset: FeatureDataset,
    train_end: str,
    validation_end: str,
) -> TemporalSplits:
    train_cutoff = pd.to_datetime(train_end, utc=True)
    validation_cutoff = pd.to_datetime(validation_end, utc=True)
    if train_cutoff >= validation_cutoff:
        raise ValueError("train_end must be earlier than validation_end.")

    created_at = pd.to_datetime(dataset.metadata["created_at"], utc=True)
    masks = {
        "train": created_at < train_cutoff,
        "validation": (created_at >= train_cutoff) & (created_at < validation_cutoff),
        "test": created_at >= validation_cutoff,
    }

    def subset(mask: pd.Series) -> FeatureDataset:
        return FeatureDataset(
            features=dataset.features.loc[mask].copy(),
            target=dataset.target.loc[mask].copy(),
            metadata=dataset.metadata.loc[mask].copy(),
        )

    return TemporalSplits(
        train=subset(masks["train"]),
        validation=subset(masks["validation"]),
        test=subset(masks["test"]),
        cutoffs={"train_end": train_cutoff.isoformat(), "validation_end": validation_cutoff.isoformat()},
    )


def align_feature_columns(
    train: pd.DataFrame,
    *others: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    columns = train.columns
    aligned: list[pd.DataFrame] = [train.reindex(columns=columns, fill_value=0)]
    aligned.extend(frame.reindex(columns=columns, fill_value=0) for frame in others)
    return tuple(aligned)
