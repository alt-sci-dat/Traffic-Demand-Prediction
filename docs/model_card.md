# Model card: traffic demand forecaster v1.0.0

## Overview

| | |
|---|---|
| Task | Regression: normalised traffic demand in [0, 1] per (geohash, 15-minute slot) |
| Setting | Same-day forecast issued at 02:15 for 02:15–13:45, given the previous full day and today's 00:00–02:00 |
| Model | Blend of XGBoost (0.71) and CatBoost (0.29) gradient-boosted trees, NNLS-weighted; LightGBM trained but weighted 0 |
| Inputs | 56 engineered features: time, location, road/weather context, previous-day lags and aggregates, same-day drift |
| Output | Point prediction clipped to [0, 1] |
| Version | 1.0.0, seed 42, config `configs/default.yaml` |

## Intended use

A portfolio and competition model for Gridlock Hackathon 2.0, showing time-correct forecasting
practice. It is not validated for operational traffic management. It was trained on two days
from one city, with no information on holidays, events or incidents.

## Data

| Split | Rows | Coverage |
|---|---|---|
| History (day 48) | 69,427 | all 96 slots, 1,249 geohashes |
| Observed (day 49) | 7,872 | slots 0–8 |
| Test (day 49) | 41,778 | slots 9–55, 1,190 geohashes (10 unseen) |

Missing values: RoadType 0.8%, Temperature 3.2%, Weather 1.0%. Temperature is imputed from the
history-day median for that weather condition. Categorical missing values get their own code.

## Evaluation

Metric: `max(0, 100 × R²)`. Primary scheme: rolling-origin validation (cutoffs 4, 5, 6).

| | Score | RMSE | MAE |
|---|---|---|---|
| **Blend** | **94.74** | 0.033 | 0.022 |
| XGBoost | 94.71 | | |
| LightGBM | 94.48 | | |
| CatBoost | 94.35 | | |
| Persistence baseline | 62.78 | 0.088 | 0.051 |

Score by horizon (slots ahead of the forecast origin), pooled over cutoffs 2 and 3:

| Horizon | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Model | 95.8 | 94.4 | 93.4 | 92.1 | 90.8 | 89.3 | 87.6 |

## Limitations and risks

- **Horizon extrapolation.** Validation only reaches about 7 slots ahead; the test reaches 47.
  Expect lower accuracy at long horizons than the validation score suggests.
- **Thin history.** One previous day gives no weekly, seasonal or holiday signal. Unusual days
  will be forecast as if they were normal.
- **Feature importance is gain-based.** Gain favours features used near the top of trees, such as
  road type and road-type × slot means. Read it as a description of the model, not as causal
  drivers of demand.
- **Unseen locations.** The 10 test geohashes with no history rely on neighbour (BallTree)
  and regional fallbacks, so their predictions are less certain.

## Reproduction

```bash
pip install -e .
traffic-demand train --run-name v1.0.0
python scripts/ablation.py && python scripts/horizon_analysis.py && python scripts/make_figures.py
```
