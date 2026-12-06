import json

import numpy as np
import pandas as pd

from traffic_demand.cli import main
from traffic_demand.config import load_config
from traffic_demand.metrics import blend_weights, competition_score
from traffic_demand.pipeline import run


def test_competition_score_clamps_at_zero():
    y = np.array([0.1, 0.2, 0.3])
    assert competition_score(y, y) == 100.0
    assert competition_score(y, np.array([0.3, 0.2, 0.1])) == 0.0


def test_blend_weights_non_negative_and_normalised():
    y = np.linspace(0, 1, 50)
    w = blend_weights({"good": y + 0.01, "bad": y[::-1]}, y)
    assert abs(sum(w.values()) - 1) < 1e-9
    assert all(v >= 0 for v in w.values())
    assert w["good"] > w["bad"]


def test_end_to_end_run(project, monkeypatch):
    monkeypatch.chdir(project)
    cfg = load_config(project / "config.yaml", root=project)
    res = run(cfg, run_name="smoke")
    test = pd.read_csv(project / "data/test.csv")
    sub = pd.read_csv(res.run_dir / "submission.csv")
    assert list(sub.columns) == ["Index", "demand"]
    assert sub["Index"].tolist() == test["Index"].tolist()
    assert sub["demand"].between(0, 1).all()
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert "forward_validation" in metrics and "random_kfold_validation" in metrics
    for f in ("config.yaml", "feature_importance.csv", "model_bundle.joblib"):
        assert (res.run_dir / f).exists()

    # The saved bundle reproduces the submission through the CLI.
    out = project / "preds.csv"
    assert (
        main(
            [
                "predict",
                "--bundle",
                str(res.run_dir / "model_bundle.joblib"),
                "--input",
                "data/test.csv",
                "--sample",
                "data/sample_submission.csv",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    np.testing.assert_allclose(pd.read_csv(out)["demand"], sub["demand"], rtol=1e-6)
