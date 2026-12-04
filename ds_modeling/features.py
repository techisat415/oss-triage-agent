from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ISSUE_QUERY = """
SELECT github_id, repo_full_name, issue_number, title, body, labels,
       state, has_linked_pr, comment_count, maintainer_replied, created_at
FROM issues
"""

_CODE_BLOCK_RE = re.compile(r"```|~~~")
_STACK_TRACE_RE = re.compile(
    r"Traceback \(most recent call last\)|\b(?:Exception|Error):|\bpanic:|^\s+at\s+[\w.$]+\(",
    re.IGNORECASE | re.MULTILINE,
)
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_FILE_PATH_RE = re.compile(r"(?<![\w:/])(?:[\w.-]+/)+[\w.-]+(?:\.[A-Za-z0-9]+)?")
_LABEL_WORD_RE = re.compile(r"[^a-z0-9]+")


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


def select_target(rows: pd.DataFrame, sparse_threshold: float = 0.02) -> dict[str, object]:
    required = {"has_linked_pr", "state", "comment_count", "maintainer_replied"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Issue data is missing target-check columns: {', '.join(sorted(missing))}")
    if rows.empty:
        raise ValueError("Issue data is empty.")

    prevalence = {
        "has_linked_pr": float(rows["has_linked_pr"].fillna(False).astype(bool).mean()),
        "state_closed": float(rows["state"].fillna("").astype(str).str.lower().eq("closed").mean()),
        "maintainer_replied": float(
            rows["maintainer_replied"].fillna(False).astype(bool).mean()
        ),
        "commented": float(
            pd.to_numeric(rows["comment_count"], errors="coerce").fillna(0).gt(0).mean()
        ),
    }
    selected = "has_linked_pr"
    reason = "The primary has_linked_pr target meets the minimum prevalence."
    if prevalence[selected] < sparse_threshold:
        reason = (
            f"has_linked_pr prevalence is below {sparse_threshold:.1%}; "
            "selecting the first available non-degenerate engagement outcome."
        )
        for candidate in ("state_closed", "maintainer_replied", "commented"):
            rate = prevalence[candidate]
            if sparse_threshold <= rate <= 1 - sparse_threshold:
                selected = candidate
                break
        else:
            selected = "has_linked_pr"
            reason += " No alternative outcome has sufficient prevalence."
    return {
        "selected_target": selected,
        "positive_rates": prevalence,
        "sparse_threshold": sparse_threshold,
        "reason": reason,
    }


def _normalized_labels(value: object) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return [
        _LABEL_WORD_RE.sub(" ", label.lower()).strip()
        for label in value
        if isinstance(label, str)
    ]


def _label_flags(labels: list[str]) -> dict[str, int]:
    return {
        "has_bug_label": int(any(re.search(r"\bbug\b", label) for label in labels)),
        "has_enhancement_label": int(
            any(re.search(r"\b(enhancement|feature)\b", label) for label in labels)
        ),
        "has_priority_label": int(
            any(re.search(r"\bpriority\b|\bp[0-3]\b", label) for label in labels)
        ),
        "has_good_first_issue_label": int(
            any("good first issue" in label or "first timers only" in label for label in labels)
        ),
    }


def _repo_history_features(
    rows: pd.DataFrame,
    created_at: pd.Series,
    linked_pr: pd.Series,
    smoothing: float,
) -> pd.DataFrame:
    if smoothing <= 0:
        raise ValueError("Repository history smoothing must be positive.")
    history = pd.DataFrame(
        {
            "row_position": np.arange(len(rows)),
            "repo_full_name": rows["repo_full_name"].fillna("unknown").astype(str).to_numpy(),
            "created_at": created_at.to_numpy(),
            "has_linked_pr": linked_pr.to_numpy(),
        }
    )
    grouped = (
        history.groupby(["repo_full_name", "created_at"], as_index=False, sort=True)
        .agg(issue_count=("has_linked_pr", "size"), linked_pr_count=("has_linked_pr", "sum"))
        .sort_values(["repo_full_name", "created_at"], kind="mergesort")
    )
    repo_groups = grouped.groupby("repo_full_name", sort=False)
    grouped["repo_historical_issue_count"] = (
        repo_groups["issue_count"].cumsum() - grouped["issue_count"]
    )
    grouped["repo_historical_pr_count"] = (
        repo_groups["linked_pr_count"].cumsum() - grouped["linked_pr_count"]
    )
    history = history.merge(
        grouped[
            [
                "repo_full_name",
                "created_at",
                "repo_historical_issue_count",
                "repo_historical_pr_count",
            ]
        ],
        on=["repo_full_name", "created_at"],
        how="left",
        validate="many_to_one",
    ).sort_values("row_position")
    result = pd.DataFrame(index=rows.index)
    result["repo_historical_issue_count"] = history[
        "repo_historical_issue_count"
    ].to_numpy(dtype=float)
    result["repo_historical_pr_rate"] = (
        history["repo_historical_pr_count"].to_numpy(dtype=float) + smoothing * 0.5
    ) / (history["repo_historical_issue_count"].to_numpy(dtype=float) + smoothing)
    return result


def _target_values(rows: pd.DataFrame, target_column: str) -> pd.Series:
    if target_column == "state_closed":
        return rows["state"].fillna("").astype(str).str.lower().eq("closed").astype(int)
    if target_column == "commented":
        return (
            pd.to_numeric(rows["comment_count"], errors="coerce").fillna(0).gt(0).astype(int)
        )
    if target_column not in {"has_linked_pr", "maintainer_replied"}:
        raise ValueError(f"Unsupported target column: {target_column}")
    values = pd.to_numeric(rows[target_column], errors="coerce")
    if values.isna().any() or not values.isin([0, 1]).all():
        raise ValueError(f"{target_column} must contain only non-null boolean values.")
    return values.astype(int)


def build_features(
    rows: pd.DataFrame,
    target_column: str = "has_linked_pr",
    repo_history_smoothing: float = 5.0,
) -> FeatureDataset:
    required = {
        "github_id", "repo_full_name", "title", "body", "labels", "state",
        "has_linked_pr", "comment_count", "maintainer_replied", "created_at",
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
    target_values = _target_values(rows, target_column)
    titles = rows["title"].fillna("").astype(str)
    bodies = rows["body"].fillna("").astype(str)
    labels = rows["labels"].map(_normalized_labels)
    linked_pr_values = (
        target_values
        if target_column == "has_linked_pr"
        else _target_values(rows, "has_linked_pr")
    )

    features = pd.DataFrame(index=rows.index)
    features["title_chars"] = titles.str.len()
    features["body_chars"] = bodies.str.len()
    features["title_words"] = titles.str.split().str.len()
    features["body_words"] = bodies.str.split().str.len()
    all_text = titles + "\n" + bodies
    features["has_code_block"] = all_text.str.contains(_CODE_BLOCK_RE).astype(int)
    features["has_stack_trace"] = all_text.str.contains(_STACK_TRACE_RE).astype(int)
    features["has_url"] = all_text.str.contains(_URL_RE).astype(int)
    features["file_path_mentions_count"] = all_text.map(
        lambda text: len(_FILE_PATH_RE.findall(text))
    )
    features["label_count"] = labels.map(len)
    label_flags = pd.DataFrame(
        [_label_flags(issue_labels) for issue_labels in labels], index=rows.index
    )
    features = pd.concat(
        [
            features,
            label_flags,
            _repo_history_features(
                rows, created_at, linked_pr_values, repo_history_smoothing
            ),
        ],
        axis=1,
    )
    target = target_values.rename(target_column)
    metadata_columns = [
        column for column in ("github_id", "repo_full_name", "labels", "created_at")
        if column in rows
    ]
    metadata = rows[metadata_columns].copy()
    metadata["created_at"] = created_at
    return FeatureDataset(features=features, target=target, metadata=metadata)


def temporal_split(
    dataset: FeatureDataset,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> TemporalSplits:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one.")
    if not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("validation_fraction must be positive and leave a non-empty test fraction.")
    created_at = pd.to_datetime(dataset.metadata["created_at"], utc=True)
    ordered = created_at.sort_values(kind="mergesort").reset_index(drop=True)
    if ordered.empty:
        raise ValueError("Cannot split an empty feature dataset.")
    train_boundary = min(math.ceil(train_fraction * len(ordered)) - 1, len(ordered) - 1)
    validation_boundary = min(
        math.ceil((train_fraction + validation_fraction) * len(ordered)) - 1,
        len(ordered) - 1,
    )
    train_cutoff = ordered.iloc[max(train_boundary, 0)]
    validation_cutoff = ordered.iloc[max(validation_boundary, 0)]
    masks = {
        "train": created_at <= train_cutoff,
        "validation": (created_at > train_cutoff) & (created_at <= validation_cutoff),
        "test": created_at > validation_cutoff,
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
        cutoffs={
            "train_end": train_cutoff.isoformat(),
            "validation_end": validation_cutoff.isoformat(),
        },
    )


def align_feature_columns(
    train: pd.DataFrame,
    *others: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    columns = train.columns
    aligned: list[pd.DataFrame] = [train.reindex(columns=columns, fill_value=0)]
    aligned.extend(frame.reindex(columns=columns, fill_value=0) for frame in others)
    return tuple(aligned)
