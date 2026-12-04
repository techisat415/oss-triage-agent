from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_probability_calibrator(
    validation_probabilities: np.ndarray,
    validation_targets: np.ndarray,
) -> tuple[LogisticRegression | None, str | None]:
    targets = np.asarray(validation_targets, dtype=int)
    if len(np.unique(targets)) < 2:
        return None, "validation data has only one target class"
    calibrator = LogisticRegression(random_state=0)
    calibrator.fit(_logit(validation_probabilities), targets)
    return calibrator, None


def calibrate_probabilities(
    probabilities: np.ndarray,
    calibrator: LogisticRegression | None,
) -> np.ndarray:
    if calibrator is None:
        return np.asarray(probabilities, dtype=float)
    return calibrator.predict_proba(_logit(probabilities))[:, 1]


def select_precision_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    target_precision: float,
) -> dict[str, float | int | bool]:
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if len(probabilities) != len(targets):
        raise ValueError("Probabilities and targets must have equal lengths.")
    if not 0 < target_precision <= 1:
        raise ValueError("target_precision must be in the interval (0, 1].")
    if len(targets) == 0:
        return {
            "threshold": 1.0,
            "achieved_precision": 0.0,
            "coverage": 0.0,
            "selected": 0,
            "target_met": False,
        }

    best: tuple[int, float, float] | None = None
    for threshold in np.unique(probabilities)[::-1]:
        selected = probabilities >= threshold
        count = int(selected.sum())
        precision = float(targets[selected].mean())
        if precision >= target_precision and (best is None or count > best[0]):
            best = (count, float(threshold), precision)
    if best is None:
        return {
            "threshold": float(np.nextafter(probabilities.max(), np.inf)),
            "achieved_precision": 0.0,
            "coverage": 0.0,
            "selected": 0,
            "target_met": False,
        }
    count, threshold, precision = best
    return {
        "threshold": threshold,
        "achieved_precision": precision,
        "coverage": count / len(targets),
        "selected": count,
        "target_met": True,
    }


def risk_coverage_curve(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if len(probabilities) != len(targets):
        raise ValueError("Probabilities and targets must have equal lengths.")
    if len(targets) == 0:
        return np.array([]), np.array([])
    order = np.argsort(-probabilities)
    errors = 1 - targets[order]
    cumulative = np.cumsum(errors)
    coverage = np.arange(1, len(targets) + 1) / len(targets)
    risk = cumulative / np.arange(1, len(targets) + 1)
    return coverage, risk
