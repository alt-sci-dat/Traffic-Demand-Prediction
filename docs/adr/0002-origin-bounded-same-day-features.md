# 0002. Same-day drift features bounded by a per-row forecast origin

**Status:** Accepted

## Context

Yesterday's demand at the same location and slot is a weak predictor on its own (persistence
score 62.78). Two hours of today's data show whether each location is running above or below
yesterday, which is useful for the rest of the morning. But any feature built from target-day
labels can leak if a row is allowed to see its own label or later ones.

## Decision

- Every row carries an explicit `origin`: the first slot whose label is unknown.
- `FeatureBuilder.fit` precomputes, for each origin `o`, cumulative day-49 and day-48 demand per
  geohash, per 4-character region and city-wide, over slots `< o`. It also records the last
  observed value and its slot.
- `transform` looks features up by `(geohash, origin)` and falls back from geohash to region,
  then city, then no drift. It rejects any row with `origin > slot`.
- Training rows are replicated over earlier origins (multi-origin augmentation), so the model
  sees horizons from 1 to 9 instead of always 1.

## Consequences

- Forward-validation gain: **+1.99** from the drift features and **+0.24** from augmentation.
- Two tests (`test_no_lookahead_leakage`, `test_own_label_never_used`) enforce the contract.
  A future feature that breaks it fails CI.
- Augmentation roughly quadruples the training rows (7.9k → 32.8k), which is still fast at
  about 100 s per full run on 2 cores.
- Accuracy still drops with horizon, since the value of the latest same-day reading fades.
  See `docs/approach.md` §4.
