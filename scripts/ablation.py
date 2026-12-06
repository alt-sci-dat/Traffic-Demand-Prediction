"""Ablation study: what each component contributes under forward validation."""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
from pathlib import Path

from traffic_demand.config import load_config
from traffic_demand.features import FeatureBuilder
from traffic_demand.pipeline import forward_validation, load_datasets

DRIFT_COLS = [
    "geo_drift",
    "prefix_drift",
    "global_drift",
    "drift",
    "drift_n",
    "last_obs",
    "last_obs_gap",
    "last_obs_ratio",
    "lag_drift_adj",
    "horizon",
]


class NoDrift(FeatureBuilder):
    def transform(self, df):
        return super().transform(df).drop(columns=DRIFT_COLS)


def main(config: str = "configs/default.yaml") -> None:
    logging.basicConfig(level=logging.WARNING)
    import traffic_demand.pipeline as P

    base = load_config(config)
    no_kfold = dataclasses.replace(base.validation, report_random_kfold=False)
    base = dataclasses.replace(base, validation=no_kfold)
    ds = load_datasets(base)
    variants = {
        "full pipeline": (base, FeatureBuilder),
        "no origin augmentation": (
            dataclasses.replace(base, training=dataclasses.replace(base.training, augment_origins=False)),
            FeatureBuilder,
        ),
        "no same-day drift features (~original approach)": (
            dataclasses.replace(base, training=dataclasses.replace(base.training, augment_origins=False)),
            NoDrift,
        ),
        "sqrt target": (
            dataclasses.replace(base, training=dataclasses.replace(base.training, target_transform="sqrt")),
            FeatureBuilder,
        ),
    }
    rows = {}
    for name, (cfg, fb_cls) in variants.items():
        P.FeatureBuilder = fb_cls
        r = forward_validation(cfg, ds)
        rows[name] = {
            "blend": round(r["blend"]["score"], 2),
            **{m: round(v["score"], 2) for m, v in r["models"].items()},
        }
        print(f"{name:52s} {rows[name]}", flush=True)
        if name == "full pipeline":
            rows["_baselines"] = {k: round(v["score"], 2) for k, v in r["baselines"].items()}
    P.FeatureBuilder = FeatureBuilder
    print(rows["_baselines"])
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
