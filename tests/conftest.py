"""Small synthetic dataset shaped like the competition data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

GEOS = ["qp02z1", "qp02zt", "qp08bj", "qp03wc", "qp09d9", "qp0dhg"]


def _frame(day: int, slots: range, rng: np.random.Generator, with_target: bool, start_index: int):
    rows = []
    for g_i, g in enumerate(GEOS):
        for s in slots:
            rows.append(
                {
                    "geohash": g,
                    "day": day,
                    "timestamp": f"{s // 4}:{(s % 4) * 15}",
                    "RoadType": ["Residential", "Street", "Highway", None][g_i % 4],
                    "NumberofLanes": 1 + g_i % 3,
                    "LargeVehicles": "Allowed" if g_i % 2 else "Not Allowed",
                    "Landmarks": "Yes" if g_i % 3 else "No",
                    "Temperature": float(rng.normal(25, 3)) if s % 7 else np.nan,
                    "Weather": ["Sunny", "Rainy", "Foggy", "Snowy"][s % 4],
                    "demand": float(
                        np.clip(
                            0.05 + 0.1 * g_i / len(GEOS) + 0.05 * np.sin(s / 10) + rng.normal(0, 0.01), 0, 1
                        )
                    ),
                }
            )
    df = pd.DataFrame(rows)
    df.insert(0, "Index", range(start_index, start_index + len(df)))
    return df if with_target else df.drop(columns="demand")


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    d48 = _frame(48, range(0, 40), rng, True, 0)
    d49 = _frame(49, range(0, 9), rng, True, len(d48))
    test = _frame(49, range(9, 20), rng, False, 0)
    data = tmp_path / "data"
    data.mkdir()
    pd.concat([d48, d49]).to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    pd.DataFrame({"Index": [0, 1], "demand": [0.1, 0.2]}).to_csv(data / "sample_submission.csv", index=False)

    cfg = yaml.safe_load(Path(__file__).parents[1].joinpath("configs/default.yaml").read_text())
    cfg["paths"] = {
        "train": "data/train.csv",
        "test": "data/test.csv",
        "sample_submission": "data/sample_submission.csv",
        "artifacts_dir": "artifacts",
    }
    cfg["validation"]["cutoffs"] = [5, 7]
    cfg["validation"]["kfold_splits"] = 3
    for m in ("lightgbm", "xgboost", "catboost"):
        key = "iterations" if m == "catboost" else "n_estimators"
        cfg["models"][m]["params"][key] = 60
    cfg["models"]["lightgbm"]["params"]["min_child_samples"] = 2
    cfg["models"]["early_stopping_rounds"] = 10
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path
