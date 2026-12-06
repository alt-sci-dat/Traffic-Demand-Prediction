# Traffic Demand Forecasting

[![CI](https://github.com/alt-sci-dat/Traffic-Demand-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/alt-sci-dat/Traffic-Demand-Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![Type checked: mypy](https://img.shields.io/badge/type%20checked-mypy-2a6db2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Same-day traffic demand forecasting for 1,200+ city locations at 15-minute resolution, built for
**Gridlock Hackathon 2.0 (HackerEarth)**. A config-driven, leakage-tested gradient-boosting
ensemble (XGBoost + CatBoost), validated with a rolling forecast origin so that the reported
score reflects the real forecasting task.

![Validation scores](docs/assets/validation_scores.png)

| | Score (100 × R²) |
|---|---|
| Naive persistence (yesterday, same location and time) | 62.78 |
| Original feature set, time-based validation | 92.75 |
| **This pipeline, time-based validation** | **94.74** (RMSE 0.033, MAE 0.022) |
| This pipeline, shuffled K-fold (optimistic, comparison only) | 95.40 |

---

## Key ideas

**1. The task is a forecast, so it's validated like one.**
The data covers day 48 in full and day 49 from 00:00 to 02:00. The test set is day 49 from 02:15
to 13:45. Shuffled K-fold mixes training and validation rows from the same night, which inflates
scores by about 2.5 points. Every decision here uses rolling-origin validation: fit on slots
`< c`, score slots `≥ c`, with same-day information cut off at `c`.
→ [ADR 0001](docs/adr/0001-forecast-framing-and-forward-validation.md)

**2. Same-day drift, bounded by a forecast-origin contract.**
How each location is running today compared with yesterday (with geohash → region → city
fallback) is the biggest gain: **+2.0 points**. Each row carries an `origin`, and features only
read labels before it. Tests change every future label and assert the features don't move.
→ [ADR 0002](docs/adr/0002-origin-bounded-same-day-features.md)

**3. Training covers the horizons the test needs.**
Each labelled row is replicated across earlier forecast origins, so the model learns 1–9 slots
ahead, not only the next slot (+0.24).

**4. An ensemble without selection bias.**
NNLS blend weights come from the forward folds, and runs are single-seed and deterministic.
There is no best-of-N run picking.
→ [ADR 0003](docs/adr/0003-nnls-ensemble-and-single-seed-runs.md)

## Results

![Accuracy by forecast horizon](docs/assets/horizon_decay.png)

Accuracy falls with horizon, from 95.8 one slot ahead to 87.6 seven slots ahead, but the model
beats both naive references at every step. The test set reaches 47 slots ahead, further than any
labelled data can validate, so expect the leaderboard score to come in below the validation score.

| Ablation (forward validation) | Score | Δ |
|---|---|---|
| Full pipeline | 94.74 | — |
| − multi-origin augmentation | 94.50 | −0.24 |
| − same-day drift features (≈ original approach) | 92.75 | −1.99 |
| sqrt target transform | 94.55 | −0.19 |

<details>
<summary>Feature importance</summary>

![Feature importance](docs/assets/feature_importance.png)

Gain-based importance favours features used near the top of trees, so read it as a description
of the model, not as causal drivers of demand.
</details>

Full write-up: [docs/approach.md](docs/approach.md) · Model card:
[docs/model_card.md](docs/model_card.md) · Design: [docs/architecture.md](docs/architecture.md)

## Quick start

```bash
git clone https://github.com/alt-sci-dat/Traffic-Demand-Prediction.git
cd Traffic-Demand-Prediction
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# put train.csv, test.csv and sample_submission.csv from the competition in dataset/

traffic-demand train --run-name v1.0.0      # validate, fit, write artifacts/v1.0.0/
```

| Command | What it does |
|---|---|
| `traffic-demand train` | Forward + K-fold validation, final fit, submission and artifacts |
| `traffic-demand validate` | Forward validation only |
| `traffic-demand predict --bundle … --input … --output …` | Score a CSV with a saved model bundle |
| `python scripts/ablation.py` | Reproduce the ablation table |
| `python scripts/horizon_analysis.py` | Reproduce accuracy by horizon |
| `python scripts/make_figures.py` | Re-render the figures in `docs/assets/` |
| `make check` | Lint, type-check and test |

Docker:

```bash
docker build -t traffic-demand .
docker run --rm -v "$PWD/dataset:/app/dataset" -v "$PWD/artifacts:/app/artifacts" traffic-demand
```

Each run writes `artifacts/<run>/`: `submission.csv`, `metrics.json` (per fold, per model,
baselines, blend weights), `feature_importance.csv`, `model_bundle.joblib` and the resolved
`config.yaml`. Set `tracking.mlflow: true` to also log to MLflow. A full run takes about
100 seconds on 2 CPU cores.

## Project structure

```
├── configs/default.yaml          all tunables: features, CV, model params, tracking
├── src/traffic_demand/
│   ├── config.py                 typed, frozen config loaded from YAML
│   ├── data.py                   schema validation, slot parsing, history / observed / test split
│   ├── features.py               origin-aware FeatureBuilder + multi-origin augmentation
│   ├── models.py                 LightGBM / XGBoost / CatBoost behind one interface
│   ├── metrics.py                competition metric, NNLS blend weights
│   ├── pipeline.py               validation, final fit, prediction, artifacts, MLflow
│   └── cli.py                    traffic-demand train | validate | predict
├── tests/                        schema, leakage, augmentation, metric, end-to-end CLI
├── scripts/                      ablation, horizon analysis, figure rendering
├── docs/
│   ├── architecture.md           data flow, module boundaries, origin contract
│   ├── approach.md               full methodology and results
│   ├── model_card.md             intended use, evaluation, limitations
│   ├── adr/                      architecture decision records
│   └── assets/                   figures used in this README
├── legacy/                       original competition code, kept for comparison
├── dataset/                      competition CSVs (not committed)
└── artifacts/                    run outputs (not committed)
```

## Development

```bash
pip install -e ".[dev]"
pre-commit install         # ruff lint + format on every commit
make check                 # ruff, mypy, pytest
```

CI runs lint, type checks and the test suite (93% line coverage) on Python 3.10 and 3.12 for every push.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations

- **Horizon gap.** Labelled same-day data ends at 02:00, so validation covers horizons up to
  about 2 hours, while the test runs up to about 11.5 hours ahead.
- **Two days of history.** There is no weekly, seasonal or holiday signal. `FeatureBuilder` is
  designed to take more history days (see [architecture](docs/architecture.md#extension-points)).

## License

[MIT](LICENSE). Competition data belongs to HackerEarth and is not redistributed here.
