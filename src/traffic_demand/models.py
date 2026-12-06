"""Gradient-boosting model wrappers with one common interface."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES


class Regressor(Protocol):
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class FittedModel:
    name: str
    model: Any
    best_iteration: int
    feature_names: list[str]
    target_transform: str = "none"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names]
        if self.name == "catboost":
            X = _cat_ready(X)
        raw = np.asarray(self.model.predict(X), dtype=float)
        return np.clip(inverse_transform(raw, self.target_transform), 0.0, 1.0)

    def feature_importance(self) -> pd.Series:
        if self.name == "lightgbm":
            vals = self.model.booster_.feature_importance(importance_type="gain")
        elif self.name == "xgboost":
            score = self.model.get_booster().get_score(importance_type="gain")
            vals = [score.get(f, 0.0) for f in self.feature_names]
        else:
            vals = self.model.get_feature_importance()
        s = pd.Series(vals, index=self.feature_names, dtype=float)
        return s / s.sum() if s.sum() > 0 else s


def forward_transform(y: np.ndarray, kind: str) -> np.ndarray:
    if kind == "none":
        return y
    if kind == "sqrt":
        return np.sqrt(np.clip(y, 0, None))
    raise ValueError(f"unknown target_transform {kind!r}")


def inverse_transform(y: np.ndarray, kind: str) -> np.ndarray:
    if kind == "none":
        return y
    if kind == "sqrt":
        return np.square(np.clip(y, 0, None))
    raise ValueError(f"unknown target_transform {kind!r}")


def _cat_ready(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL_FEATURES:
        if c in X:
            X[c] = X[c].astype(int)
    return X


def fit_model(
    name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    seed: int,
    X_valid: pd.DataFrame | None = None,
    y_valid: np.ndarray | None = None,
    early_stopping_rounds: int = 200,
    n_iterations: int | None = None,
    target_transform: str = "none",
) -> FittedModel:
    """Fit one model. With a validation set, early-stop; otherwise use ``n_iterations``."""
    features = list(X_train.columns)
    cats = [c for c in CATEGORICAL_FEATURES if c in features]
    yt = forward_transform(y_train, target_transform)
    yv = forward_transform(y_valid, target_transform) if y_valid is not None else None
    has_valid = X_valid is not None
    p = dict(params)

    if name == "lightgbm":
        import lightgbm as lgb

        if n_iterations:
            p["n_estimators"] = n_iterations
        m = lgb.LGBMRegressor(**p, random_state=seed)
        kw: dict[str, Any] = {"categorical_feature": cats}
        if has_valid:
            kw["eval_set"] = [(X_valid, yv)]
            kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        with warnings.catch_warnings():
            # LightGBM >= 4.7 deprecates eval_set in favour of eval_X/eval_y; keep the
            # portable form so the package works across 4.x releases.
            warnings.filterwarnings("ignore", message=".*eval_set.*", category=FutureWarning)
            warnings.filterwarnings("ignore", message=".*eval_set.*", category=DeprecationWarning)
            m.fit(X_train, yt, **kw)
        best = int(m.best_iteration_ or p["n_estimators"])
    elif name == "xgboost":
        import xgboost as xgb

        if n_iterations:
            p["n_estimators"] = n_iterations
        if has_valid:
            p["early_stopping_rounds"] = early_stopping_rounds
        m = xgb.XGBRegressor(**p, random_state=seed)
        m.fit(X_train, yt, eval_set=[(X_valid, yv)] if has_valid else None, verbose=False)
        best = int(m.best_iteration + 1) if has_valid else int(p["n_estimators"])
    elif name == "catboost":
        from catboost import CatBoostRegressor

        if n_iterations:
            p["iterations"] = n_iterations
        m = CatBoostRegressor(
            **p, random_seed=seed, cat_features=cats, allow_writing_files=False, thread_count=-1
        )
        m.fit(
            _cat_ready(X_train),
            yt,
            eval_set=(_cat_ready(X_valid), yv) if has_valid else None,
            early_stopping_rounds=early_stopping_rounds if has_valid else None,
            use_best_model=has_valid,
        )
        best = int(m.get_best_iteration() + 1) if has_valid else int(p["iterations"])
    else:
        raise ValueError(f"unknown model {name!r}")

    return FittedModel(name, m, best, features, target_transform)
