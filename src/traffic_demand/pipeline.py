"""End-to-end training, validation and inference."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

from .config import Config
from .data import TARGET, Datasets, load_csv, split
from .features import FeatureBuilder, make_training_rows
from .metrics import blend, blend_weights, regression_report
from .models import FittedModel, fit_model

log = logging.getLogger(__name__)

BASELINES = {
    "persistence (yesterday, same slot)": "lag_filled",
    "drift-adjusted persistence": "lag_drift_adj",
}


@dataclass
class RunResult:
    run_dir: Path
    metrics: dict
    submission: pd.DataFrame
    weights: dict[str, float]
    models: dict[str, FittedModel] = field(repr=False)


def _enabled(cfg: Config) -> dict[str, dict]:
    return {n: s.params for n, s in cfg.models.specs.items() if s.enabled}


def load_datasets(cfg: Config) -> Datasets:
    train = load_csv(cfg.paths.train, has_target=True)
    test = load_csv(cfg.paths.test, has_target=False)
    return split(train, test, cfg.data.history_day, cfg.data.target_day)


def _training_frame(cfg: Config, observed: pd.DataFrame) -> pd.DataFrame:
    return make_training_rows(
        observed, augment=cfg.training.augment_origins, max_origins=cfg.training.max_origins_per_row
    )


# --------------------------------------------------------------- validation
def forward_validation(cfg: Config, ds: Datasets) -> dict[str, Any]:
    """Rolling-origin validation inside the target day.

    For each cutoff ``c``: the feature builder sees target-day labels for slots < c
    only; models train on those slots and are scored on slots >= c with origin = c.
    That is the same information set the test predictions use.
    """
    models = _enabled(cfg)
    fold_preds: dict[str, list[np.ndarray]] = {n: [] for n in models}
    fold_baselines: dict[str, list[np.ndarray]] = {b: [] for b in BASELINES}
    ys: list[np.ndarray] = []
    best_iters: dict[str, list[int]] = {n: [] for n in models}
    folds: list[dict[str, Any]] = []

    for c in cfg.validation.cutoffs:
        obs_tr = ds.observed[ds.observed["slot"] < c]
        val = ds.observed[ds.observed["slot"] >= c].copy()
        val["origin"] = c
        fb = FeatureBuilder(cfg.features, cfg.data.slots_per_day).fit(ds.history, obs_tr)
        tr = _training_frame(cfg, obs_tr)
        X_tr, X_val = fb.transform(tr), fb.transform(val)
        y_tr, y_val = tr[TARGET].values, val[TARGET].values
        ys.append(y_val)
        fold_models: dict[str, dict[str, float]] = {}
        for b, col in BASELINES.items():
            if col in X_val:
                fold_baselines[b].append(X_val[col].fillna(0).clip(0, 1).values)
        for name, params in models.items():
            m = fit_model(
                name,
                params,
                X_tr,
                y_tr,
                X_valid=X_val,
                y_valid=y_val,
                seed=cfg.seed,
                early_stopping_rounds=cfg.models.early_stopping_rounds,
                target_transform=cfg.training.target_transform,
            )
            p = m.predict(X_val)
            fold_preds[name].append(p)
            best_iters[name].append(m.best_iteration)
            fold_models[name] = {**regression_report(y_val, p), "best_iteration": m.best_iteration}
        log.info(
            "forward cutoff %d | %s", c, "  ".join(f"{n}={v['score']:.2f}" for n, v in fold_models.items())
        )
        folds.append({"cutoff": c, "n_train": len(tr), "n_valid": len(val), "models": fold_models})

    y = np.concatenate(ys)
    preds = {n: np.concatenate(v) for n, v in fold_preds.items()}
    weights = blend_weights(preds, y)
    blend_report = regression_report(y, blend(preds, weights))
    out: dict[str, Any] = {
        "scheme": "forward",
        "folds": folds,
        "models": {n: regression_report(y, p) for n, p in preds.items()},
        "baselines": {b: regression_report(y, np.concatenate(v)) for b, v in fold_baselines.items() if v},
        "blend": blend_report,
        "weights": weights,
        "best_iterations": {n: int(np.mean(v)) for n, v in best_iters.items()},
    }
    log.info(
        "forward validation blend score %.2f  weights %s",
        blend_report["score"],
        {k: round(v, 3) for k, v in weights.items()},
    )
    return out


def random_kfold_validation(cfg: Config, ds: Datasets) -> dict[str, Any]:
    """Shuffled K-fold on target-day rows (the original project's scheme).

    Reported for comparison only: training and validation rows share the same
    hours, so this overstates accuracy on later, unseen hours.
    """
    models = _enabled(cfg)
    obs = ds.observed.copy()
    obs["origin"] = obs["slot"]
    fb = FeatureBuilder(cfg.features, cfg.data.slots_per_day).fit(ds.history, ds.observed)
    X, y = fb.transform(obs), obs[TARGET].values
    oof = {n: np.zeros(len(obs)) for n in models}
    kf = KFold(cfg.validation.kfold_splits, shuffle=True, random_state=cfg.seed)
    for tr, va in kf.split(X):
        for name, params in models.items():
            m = fit_model(
                name,
                params,
                X.iloc[tr],
                y[tr],
                X_valid=X.iloc[va],
                y_valid=y[va],
                seed=cfg.seed,
                early_stopping_rounds=cfg.models.early_stopping_rounds,
                target_transform=cfg.training.target_transform,
            )
            oof[name][va] = m.predict(X.iloc[va])
    w = blend_weights(oof, y)
    blend_report = regression_report(y, blend(oof, w))
    res = {
        "scheme": "random_kfold",
        "models": {n: regression_report(y, p) for n, p in oof.items()},
        "blend": blend_report,
        "weights": w,
    }
    log.info("random k-fold blend score %.2f (optimistic, comparison only)", blend_report["score"])
    return res


# ------------------------------------------------------------------ training
def fit_final(cfg: Config, ds: Datasets, best_iterations: dict[str, int]):
    fb = FeatureBuilder(cfg.features, cfg.data.slots_per_day).fit(ds.history, ds.observed)
    tr = _training_frame(cfg, ds.observed)
    X_tr, y_tr = fb.transform(tr), tr[TARGET].values
    fitted = {}
    for name, params in _enabled(cfg).items():
        n_iter = max(50, int(best_iterations[name] * cfg.models.final_iterations_multiplier))
        fitted[name] = fit_model(
            name,
            params,
            X_tr,
            y_tr,
            seed=cfg.seed,
            n_iterations=n_iter,
            target_transform=cfg.training.target_transform,
        )
        log.info("final %s fitted with %d iterations on %d rows", name, n_iter, len(X_tr))
    return fb, fitted


def predict(
    fb: FeatureBuilder,
    models: dict[str, FittedModel],
    weights: dict[str, float],
    frame: pd.DataFrame,
    origin: int,
) -> np.ndarray:
    f = frame.copy()
    f["origin"] = origin
    X = fb.transform(f)
    return blend({n: m.predict(X) for n, m in models.items()}, weights)


def make_submission(test: pd.DataFrame, preds: np.ndarray, sample_path: Path) -> pd.DataFrame:
    sample = pd.read_csv(sample_path)
    sub = pd.DataFrame({"Index": test["Index"].values, "demand": preds})
    if list(sub.columns) != list(sample.columns):
        raise ValueError(f"submission columns {list(sub.columns)} != sample {list(sample.columns)}")
    if len(sub) != len(test) or sub["demand"].isna().any():
        raise ValueError("submission has wrong length or missing predictions")
    if not sub["demand"].between(0, 1).all():
        raise ValueError("predictions outside [0, 1]")
    return sub


# ------------------------------------------------------------------- run all
def run(cfg: Config, run_name: str | None = None) -> RunResult:
    t0 = time.time()
    np.random.seed(cfg.seed)
    run_dir = cfg.paths.artifacts_dir / (run_name or time.strftime("run-%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    ds = load_datasets(cfg)
    metrics: dict = {"forecast_origin_slot": ds.forecast_origin}
    metrics["forward_validation"] = forward_validation(cfg, ds)
    if cfg.validation.report_random_kfold:
        metrics["random_kfold_validation"] = random_kfold_validation(cfg, ds)

    weights = metrics["forward_validation"]["weights"]
    fb, models = fit_final(cfg, ds, metrics["forward_validation"]["best_iterations"])
    preds = predict(fb, models, weights, ds.test, origin=ds.forecast_origin)
    sub = make_submission(ds.test, preds, cfg.paths.sample_submission)
    sub.to_csv(run_dir / "submission.csv", index=False)

    imp = pd.DataFrame({n: m.feature_importance() for n, m in models.items()})
    imp["mean"] = imp.mean(axis=1)
    imp.sort_values("mean", ascending=False).to_csv(run_dir / "feature_importance.csv")
    joblib.dump(
        {"feature_builder": fb, "models": models, "weights": weights, "origin": ds.forecast_origin},
        run_dir / "model_bundle.joblib",
    )

    metrics["runtime_seconds"] = round(time.time() - t0, 1)
    metrics["prediction_summary"] = {k: float(v) for k, v in sub["demand"].describe().items()}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _maybe_mlflow(cfg, run_dir, metrics)
    log.info("run complete in %.0fs -> %s", metrics["runtime_seconds"], run_dir)
    return RunResult(run_dir, metrics, sub, weights, models)


def _maybe_mlflow(cfg: Config, run_dir: Path, metrics: dict) -> None:
    if not cfg.tracking.mlflow:
        return
    try:
        import mlflow
    except ImportError:
        log.warning("tracking.mlflow is true but mlflow is not installed; skipping")
        return
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params(
            {
                "seed": cfg.seed,
                "augment_origins": cfg.training.augment_origins,
                "target_transform": cfg.training.target_transform,
                "models": ",".join(_enabled(cfg)),
            }
        )
        fv = metrics["forward_validation"]
        mlflow.log_metric("forward_blend_score", fv["blend"]["score"])
        for n, r in fv["models"].items():
            mlflow.log_metric(f"forward_{n}_score", r["score"])
        mlflow.log_artifacts(str(run_dir))
