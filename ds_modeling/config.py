from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = Path(os.getenv("DS_ARTIFACTS_DIR", ROOT_DIR / "ds_modeling" / "artifacts"))
REPLAY_DATASET_PATH = Path(
    os.getenv("DS_REPLAY_DATASET", ROOT_DIR / "src" / "evals" / "replay_dataset.json")
)
SURVIVAL_DATA_PATH = os.getenv("DS_SURVIVAL_DATA")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://triage:triage_dev_password@localhost:5432/oss_triage",
)
RANDOM_SEED = int(os.getenv("DS_RANDOM_SEED", "42"))
BOOTSTRAP_ITERATIONS = int(os.getenv("DS_BOOTSTRAP_ITERATIONS", "5000"))
PERMUTATION_ITERATIONS = int(os.getenv("DS_PERMUTATION_ITERATIONS", "10000"))
TARGET_PRECISION = float(os.getenv("DS_TARGET_PRECISION", "0.80"))


@dataclass(frozen=True)
class TemporalCutoffs:
    train_end: str = os.getenv("DS_TRAIN_END", "2025-01-01")
    validation_end: str = os.getenv("DS_VALIDATION_END", "2026-01-01")


CUTOFFS = TemporalCutoffs()
