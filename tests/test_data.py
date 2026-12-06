import pandas as pd
import pytest

from traffic_demand.data import SchemaError, parse_slot, split, validate


def test_parse_slot_maps_quarter_hours():
    s = parse_slot(pd.Series(["0:0", "0:15", "2:15", "13:45", "23:45"]))
    assert s.tolist() == [0, 1, 9, 55, 95]


@pytest.mark.parametrize("bad", ["24:0", "7:10", "7-30"])
def test_parse_slot_rejects_bad_values(bad):
    with pytest.raises((SchemaError, ValueError)):
        parse_slot(pd.Series([bad]))


def test_validate_flags_missing_columns():
    with pytest.raises(SchemaError, match="missing columns"):
        validate(pd.DataFrame({"Index": [1]}), has_target=False, name="x")


def test_validate_flags_target_out_of_range(project):
    df = pd.read_csv(project / "data/train.csv")
    df.loc[0, "demand"] = 1.5
    with pytest.raises(SchemaError, match="outside"):
        validate(df, has_target=True, name="train")


def test_split_rejects_overlapping_slots(project):
    from traffic_demand.data import load_csv

    train = load_csv(project / "data/train.csv", has_target=True)
    test = load_csv(project / "data/test.csv", has_target=False)
    ds = split(train, test, 48, 49)
    assert ds.forecast_origin == 9
    overlap = test.copy()
    overlap.loc[0, "slot"] = 3
    with pytest.raises(SchemaError, match="overlap"):
        split(train, overlap, 48, 49)
