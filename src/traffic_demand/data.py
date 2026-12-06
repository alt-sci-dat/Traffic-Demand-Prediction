"""Loading, schema validation and the history / target-day split."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "Index",
    "geohash",
    "day",
    "timestamp",
    "RoadType",
    "NumberofLanes",
    "LargeVehicles",
    "Landmarks",
    "Temperature",
    "Weather",
]
TARGET = "demand"


class SchemaError(ValueError):
    """Raised when an input file does not match the expected schema."""


def parse_slot(timestamp: pd.Series) -> pd.Series:
    """Convert ``'H:M'`` strings (e.g. ``'7:30'``, ``'0:0'``) to a 0-95 slot index."""
    parts = timestamp.astype(str).str.split(":", expand=True)
    if parts.shape[1] != 2:
        raise SchemaError("timestamp must look like 'H:M'")
    hour = pd.to_numeric(parts[0], errors="raise").astype(int)
    minute = pd.to_numeric(parts[1], errors="raise").astype(int)
    if not (hour.between(0, 23).all() and minute.isin([0, 15, 30, 45]).all()):
        raise SchemaError("timestamp out of range: hours 0-23, minutes in {0,15,30,45}")
    return (hour * 4 + minute // 15).astype(np.int16)


def validate(df: pd.DataFrame, *, has_target: bool, name: str) -> pd.DataFrame:
    required = FEATURE_COLUMNS + ([TARGET] if has_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")
    if df["Index"].duplicated().any():
        raise SchemaError(f"{name}: duplicate Index values")
    if df["geohash"].isna().any():
        raise SchemaError(f"{name}: null geohash")
    if has_target:
        if df[TARGET].isna().any():
            raise SchemaError(f"{name}: null target values")
        if not df[TARGET].between(0, 1).all():
            raise SchemaError(f"{name}: target outside [0, 1]")
    return df


def load_csv(path: Path, *, has_target: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df, has_target=has_target, name=path.name)
    df = df.copy()
    df["slot"] = parse_slot(df["timestamp"])
    log.info("loaded %s: %d rows x %d cols", path.name, *df.shape)
    return df


@dataclass(frozen=True)
class Datasets:
    """The three frames the problem decomposes into."""

    history: pd.DataFrame  # day 48, all slots, labelled  -> "yesterday"
    observed: pd.DataFrame  # day 49, early slots, labelled -> "today so far" + training targets
    test: pd.DataFrame  # day 49, later slots, unlabelled -> forecast

    @property
    def forecast_origin(self) -> int:
        """First slot that is not observed on the target day."""
        return int(self.observed["slot"].max()) + 1


def split(train: pd.DataFrame, test: pd.DataFrame, history_day: int, target_day: int) -> Datasets:
    history = train[train["day"] == history_day].reset_index(drop=True)
    observed = train[train["day"] == target_day].reset_index(drop=True)
    if history.empty or observed.empty:
        raise SchemaError("train must contain both the history day and the target day")
    if not (test["day"] == target_day).all():
        raise SchemaError("test rows must all be on the target day")
    if observed["slot"].max() >= test["slot"].min():
        raise SchemaError("observed target-day slots overlap the test slots")
    log.info(
        "history day %d: %d rows | observed day %d slots %d-%d: %d rows | test slots %d-%d: %d rows",
        history_day,
        len(history),
        target_day,
        observed.slot.min(),
        observed.slot.max(),
        len(observed),
        test.slot.min(),
        test.slot.max(),
        len(test),
    )
    return Datasets(history=history, observed=observed, test=test.reset_index(drop=True))
