"""Accuracy by forecast horizon under forward validation.

For each cutoff, fit on target-day slots < cutoff and score slots >= cutoff, then pool
scores by horizon (slots ahead of the cutoff). Compares the model blend with two naive
references: yesterday's value at the same slot, and the last value observed today.

Usage: python scripts/horizon_analysis.py [config] [--cutoffs 2 3]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from traffic_demand.config import load_config
from traffic_demand.features import FeatureBuilder
from traffic_demand.metrics import competition_score
from traffic_demand.models import fit_model
from traffic_demand.pipeline import _enabled, _training_frame, load_datasets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", nargs="?", default="configs/default.yaml")
    ap.add_argument("--cutoffs", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--out", default="artifacts/horizon.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = load_config(args.config)
    ds = load_datasets(cfg)
    frames = []
    for c in args.cutoffs:
        obs = ds.observed[ds.observed["slot"] < c]
        val = ds.observed[ds.observed["slot"] >= c].copy()
        val["origin"] = c
        fb = FeatureBuilder(cfg.features, cfg.data.slots_per_day).fit(ds.history, obs)
        tr = _training_frame(cfg, obs)
        X_tr, X_val = fb.transform(tr), fb.transform(val)
        preds = [
            fit_model(
                name,
                params,
                X_tr,
                tr["demand"].values,
                X_valid=X_val,
                y_valid=val["demand"].values,
                seed=cfg.seed,
                early_stopping_rounds=cfg.models.early_stopping_rounds,
            ).predict(X_val)
            for name, params in _enabled(cfg).items()
        ]
        frames.append(
            pd.DataFrame(
                {
                    "horizon": (val["slot"] - c + 1).values,
                    "y": val["demand"].values,
                    "model": np.mean(preds, axis=0),
                    "yesterday_same_slot": X_val["lag_filled"].values,
                    "last_observed_today": X_val["last_obs"].fillna(X_val["lag_filled"]).values,
                }
            )
        )

    df = pd.concat(frames)
    df = df[df["horizon"] <= df.groupby("horizon").size().loc[lambda s: s > 500].index.max()]
    result = {
        str(int(h)): {
            "n": len(g),
            **{
                k: round(competition_score(g["y"], g[k]), 2)
                for k in ("model", "last_observed_today", "yesterday_same_slot")
            },
        }
        for h, g in df.groupby("horizon")
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    for h, r in result.items():
        print(h, r)


if __name__ == "__main__":
    main()
