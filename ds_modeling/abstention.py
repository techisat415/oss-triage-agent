from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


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


def isotonic_risk_coverage(
    training_scores: np.ndarray,
    training_targets: np.ndarray,
    evaluation_scores: np.ndarray,
    evaluation_targets: np.ndarray,
) -> dict[str, object]:
    training_scores = np.asarray(training_scores, dtype=float)
    training_targets = np.asarray(training_targets, dtype=int)
    evaluation_scores = np.asarray(evaluation_scores, dtype=float)
    evaluation_targets = np.asarray(evaluation_targets, dtype=int)
    if len(training_scores) != len(training_targets):
        raise ValueError("Isotonic calibration scores and targets must have equal lengths.")
    if len(evaluation_scores) != len(evaluation_targets):
        raise ValueError("Evaluation scores and targets must have equal lengths.")
    if len(training_scores) < 2 or len(evaluation_scores) == 0:
        raise ValueError("Isotonic risk-coverage requires at least two calibration and one evaluation rows.")
    if not np.isfinite(training_scores).all() or not np.isfinite(evaluation_scores).all():
        raise ValueError("Isotonic calibration scores must be finite.")
    if not np.isin(training_targets, [0, 1]).all() or not np.isin(
        evaluation_targets, [0, 1]
    ).all():
        raise ValueError("Isotonic calibration targets must be binary.")

    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(training_scores, training_targets)
    calibrated_probabilities = calibrator.predict(evaluation_scores)
    coverage, risk = risk_coverage_curve(calibrated_probabilities, evaluation_targets)
    area = float(
        trapezoid(
            np.concatenate(([risk[0]], risk)),
            np.concatenate(([0.0], coverage)),
        )
    )
    return {
        "status": "complete",
        "calibrator": "isotonic regression",
        "calibration_n": int(len(training_scores)),
        "evaluation_n": int(len(evaluation_scores)),
        "calibration_hit@5_rate": float(training_targets.mean()),
        "evaluation_hit@5_rate": float(evaluation_targets.mean()),
        "evaluation_probabilities": calibrated_probabilities.tolist(),
        "risk_coverage": {
            "coverage": coverage.tolist(),
            "risk": risk.tolist(),
            "area_under_curve": area,
        },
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
    order = np.argsort(-probabilities, kind="mergesort")
    errors = 1 - targets[order]
    cumulative = np.cumsum(errors)
    coverage = np.arange(1, len(targets) + 1) / len(targets)
    risk = cumulative / np.arange(1, len(targets) + 1)
    return coverage, risk
