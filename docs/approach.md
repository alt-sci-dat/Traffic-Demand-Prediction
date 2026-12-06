# Approach and results

## 1. What the data actually is

| Split | Day | Slots (15 min) | Clock time | Rows |
|---|---|---|---|---|
| train, history | 48 | 0–95 | full day | 69,427 |
| train, observed | 49 | 0–8 | 00:00–02:00 | 7,872 |
| test | 49 | 9–55 | 02:15–13:45 | 41,778 |

1,249 geohashes in train, 1,190 in test; 10 test geohashes never appear in train. 88.9% of test
(geohash, slot) pairs have an exact day-48 match. The target is right-skewed in [0, 1]
(median 0.048, mean 0.094).

The task is a same-day forecast made at 02:15.

## 2. Validation

**Rolling forecast origin.** For cutoffs c ∈ {4, 5, 6}: the feature builder is fitted with day-49
labels for slots < c only, models train on those slots, and they are scored on slots ≥ c with the
origin fixed at c. Scores are pooled across folds. Early-stopping iterations and ensemble weights
both come from this procedure.

**Shuffled K-fold** (the original project's scheme) is still computed and reported, but never used
for decisions. In it, training and validation rows come from the same hours, so it overstates
forecasting accuracy.

| Model | Forward validation | Shuffled K-fold |
|---|---|---|
| Original submission (LGBM + XGB, 41 features) | — | 95.29 (reproduced) |
| Original feature set, re-implemented | 92.75 | — |
| LightGBM | 94.48 | — |
| XGBoost | 94.71 | — |
| CatBoost | 94.35 | — |
| **Blend (XGB 0.71 / CatBoost 0.29, NNLS)** | **94.74** | 95.40 |

LightGBM gets weight 0 in the blend: once XGBoost and CatBoost are in, it adds nothing out of fold.
It stays in the config so it can be re-enabled or swapped.

## 3. Ablation (forward validation, blend score)

| Variant | Score | Δ |
|---|---|---|
| Full pipeline | 94.74 | — |
| Without multi-origin augmentation | 94.50 | −0.24 |
| Without same-day drift features (≈ original approach) | 92.75 | −1.99 |
| sqrt target transform | 94.55 | −0.19 |
| Persistence baseline: yesterday's value | 62.78 | |

## 4. Accuracy by horizon

Pooled over forward cutoffs at slots 2 and 3, blend of the enabled models
(`scripts/horizon_analysis.py`):

| Slots ahead | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Model | 95.8 | 94.4 | 93.4 | 92.1 | 90.8 | 89.3 | 87.6 |
| Last observed value today | 94.5 | 91.1 | 88.6 | 86.1 | 82.9 | 78.1 | 72.0 |
| Yesterday, same slot | 43.7 | 48.8 | 54.5 | 59.9 | 63.5 | 66.9 | 68.7 |

![Accuracy by forecast horizon](assets/horizon_decay.png)

The model beats both naive references at every horizon. As the horizon grows, it relies less on
the latest same-day reading and more on yesterday's pattern. Removing the "last observed" features
or all same-day features makes every horizon worse, so the drop comes from the task getting harder,
not from leakage. The test set extends to 47 slots ahead, so the leaderboard score should be lower
than the validation score.

## 5. Problems in the original code, and what replaced them

| Original | Issue | Now |
|---|---|---|
| Shuffled 5-fold CV on day-49 rows | Validation and test cover different hours, so the score is inflated | Rolling-origin validation that mirrors the test information set |
| `multi_run.py` ran the script 8 times and kept the best CV score | Selecting on noisy CV overfits the validation set | Single seeded run; deterministic output |
| CatBoost imported, extended day-49 feature matrix built, then never used | Dead code, misleading | Removed; CatBoost is a real ensemble member |
| Day-49 "domain weights" from a test-vs-train classifier | Fitted on test features, so it tunes to the test set; small effect | Dropped |
| Blend weights grid-searched on the last seed's OOF, applied to a multi-seed average | Weights and predictions came from different models | NNLS weights from forward folds, applied to the final refit |
| One 500-line script, globals, hard-coded paths | Not testable or reusable | Package with typed config, CLI, tests, saved model bundle |

## 6. Reproducibility

`pip install -e . && traffic-demand train` reproduces section 2 (seed 42, Python 3.10+,
LightGBM 4.x, XGBoost 2–3.x, CatBoost 1.2). `scripts/ablation.py` reproduces section 3 and `scripts/horizon_analysis.py` section 4.
