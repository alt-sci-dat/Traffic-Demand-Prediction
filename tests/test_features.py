import numpy as np
import pandas as pd
import pytest

from traffic_demand.config import FeatureConfig
from traffic_demand.data import load_csv, split
from traffic_demand.features import FeatureBuilder, make_training_rows


@pytest.fixture()
def ds(project):
    train = load_csv(project / "data/train.csv", has_target=True)
    test = load_csv(project / "data/test.csv", has_target=False)
    return split(train, test, 48, 49)


def _features(ds, observed, frame):
    return FeatureBuilder(FeatureConfig()).fit(ds.history, observed).transform(frame)


def test_no_lookahead_leakage(ds):
    """Changing target-day labels at or after a row's origin must not change its features."""
    frame = ds.observed[ds.observed["slot"] >= 4].copy()
    frame["origin"] = 4
    before = _features(ds, ds.observed, frame)

    tampered = ds.observed.copy()
    future = tampered["slot"] >= 4
    tampered.loc[future, "demand"] = np.random.default_rng(1).uniform(0, 1, future.sum())
    after = _features(ds, tampered, frame)
    pd.testing.assert_frame_equal(before, after)


def test_own_label_never_used(ds):
    frame = ds.observed.copy()
    frame["origin"] = frame["slot"]
    before = _features(ds, ds.observed, frame)
    tampered = ds.observed.copy()
    tampered["demand"] = tampered["demand"] + 0.3 * (tampered["slot"] == 8)
    after = _features(ds, tampered, frame)
    rows = frame["slot"] == 8
    pd.testing.assert_frame_equal(before[rows], after[rows])


def test_origin_after_slot_is_rejected(ds):
    frame = ds.observed.head(3).copy()
    frame["origin"] = frame["slot"] + 1
    with pytest.raises(ValueError, match="look-ahead"):
        _features(ds, ds.observed, frame)


def test_transform_requires_fit(ds):
    with pytest.raises(RuntimeError):
        FeatureBuilder(FeatureConfig()).transform(ds.test.assign(origin=9))


def test_test_features_complete(ds):
    X = _features(ds, ds.observed, ds.test.assign(origin=9))
    assert len(X) == len(ds.test)
    assert X["horizon"].min() == 1 and X["horizon"].max() == ds.test["slot"].max() - 8
    for col in ["lag_filled", "drift", "temperature", "lat", "lon"]:
        assert X[col].notna().all(), col


def test_augmentation_horizons(ds):
    tr = make_training_rows(ds.observed, augment=True, max_origins=3)
    assert (tr["origin"] <= tr["slot"]).all()
    per_row = tr.groupby("Index").size()
    assert per_row.max() == 3
    plain = make_training_rows(ds.observed, augment=False, max_origins=3)
    assert len(plain) == len(ds.observed) and (plain["origin"] == plain["slot"]).all()
