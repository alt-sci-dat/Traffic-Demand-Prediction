"""Competition metric and ensemble weighting."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """HackerEarth metric: ``max(0, 100 * R^2)``."""
    return float(max(0.0, 100.0 * r2_score(y_true, y_pred)))


def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "score": competition_score(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def blend_weights(preds: dict[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
    """Non-negative least-squares weights over model predictions, normalised to sum to 1."""
    names = list(preds)
    if len(names) == 1:
        return {names[0]: 1.0}
    A = np.column_stack([preds[n] for n in names])
    w, _ = nnls(A, y)
    if w.sum() <= 0:
        w = np.ones(len(names))
    w = w / w.sum()
    return {n: float(v) for n, v in zip(names, w, strict=True)}


def blend(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return np.clip(sum(weights[n] * preds[n] for n in weights), 0.0, 1.0)
