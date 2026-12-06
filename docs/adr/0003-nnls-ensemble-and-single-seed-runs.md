# 0003. NNLS-weighted ensemble; no best-of-N run selection

**Status:** Accepted

## Context

The original solution grid-searched a two-model blend weight on one seed's out-of-fold
predictions and applied it to an average over three seeds. A helper script (`multi_run.py`)
then ran the whole pipeline eight times and kept whichever run had the highest CV score.

Choosing the maximum of several noisy CV estimates biases the reported score upward and
overfits to the validation folds.

## Decision

- Blend weights are fitted by **non-negative least squares** on pooled forward-validation
  predictions, then normalised to sum to 1. The weights and the predictions they are applied to
  come from the same model set.
- Each run uses one fixed seed. There is no best-of-N selection. Any change in score comes from
  a change in code or config, recorded in the run's `config.yaml`.
- All three gradient-boosting libraries stay in the config. A model that earns zero weight
  (currently LightGBM) is kept, so the choice can be revisited if the data changes.

## Consequences

- Current weights: XGBoost 0.71, CatBoost 0.29, LightGBM 0.00. Blend 94.74 against the best single
  model at 94.71: a small gain, but not a selection artifact.
- Results are deterministic: two runs with the same config give identical scores and predictions.
