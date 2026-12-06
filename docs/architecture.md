# Architecture

## Design goals

1. **Time-correct by construction.** No feature can read a label from after a row's forecast
   origin. This is enforced in code (`origin <= slot`, origin-bounded drift tables) and checked
   by tests, rather than left to convention.
2. **Validation mirrors deployment.** The code path that scores a validation fold is the same
   one that produces the submission. Only the cutoff changes.
3. **Configuration over code.** Feature offsets, CV cutoffs, model hyperparameters and tracking
   all live in one YAML file. A run saves the resolved config next to its outputs.
4. **Reproducible artifacts.** A fixed seed and deterministic folds mean `traffic-demand train`
   produces identical scores and predictions on every run.

## Data flow

```mermaid
flowchart LR
    subgraph Inputs
        TR[train.csv]
        TE[test.csv]
    end
    TR --> V[data.load_csv<br/>schema validation<br/>slot parsing]
    TE --> V
    V --> S{data.split}
    S -->|day 48, all slots| H[history]
    S -->|day 49, slots 0-8| O[observed]
    S -->|day 49, slots 9-55| T[test]

    H --> FB[FeatureBuilder.fit<br/>lag tables, aggregates,<br/>BallTree, drift tables]
    O --> FB

    O --> AUG[make_training_rows<br/>multi-origin augmentation]
    AUG --> FX[FeatureBuilder.transform]
    T -->|origin = 9| FX
    FB --> FX

    FX --> FV[forward_validation<br/>cutoffs 4,5,6]
    FV -->|best iterations,<br/>NNLS weights| FF[fit_final]
    FX --> FF
    FF --> P[predict + blend]
    P --> SUB[make_submission<br/>format checks]
    SUB --> ART[(artifacts/run/<br/>submission, metrics,<br/>importance, bundle, config)]
```

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `config` | Frozen dataclasses parsed from YAML; path resolution; serialisation for run records | — |
| `data` | Schema validation, `H:M` → slot parsing, the history / observed / test split and its invariants | — |
| `features` | `FeatureBuilder` (fit/transform) and `make_training_rows` (origin augmentation) | `config` |
| `models` | One `fit_model` interface over LightGBM, XGBoost and CatBoost; target transforms; importance | `features` (categorical list) |
| `metrics` | Competition metric, regression report, NNLS blend weights | — |
| `pipeline` | Orchestration: validation schemes, final fit, prediction, artifact writing, optional MLflow | all of the above |
| `cli` | `train`, `validate` and `predict` sub-commands | `pipeline` |

Dependencies only point downward. `data`, `metrics` and `config` have no internal
dependencies, which keeps them easy to test on their own.

## The forecast-origin contract

Every frame passed to `FeatureBuilder.transform` carries an `origin` column: the first
target-day slot whose label is unknown for that row.

| Context | Origin |
|---|---|
| Test rows | 9 (02:15), the first unobserved slot |
| Forward-validation rows | the fold cutoff `c` |
| Training rows | any value `<= slot`; with augmentation, several per row |

Same-day drift features are precomputed per `(geohash, origin)` from observed rows with
`slot < origin`, so the cutoff applies at lookup time rather than relying on callers to
filter. `transform` refuses any row with `origin > slot`. The tests
`test_no_lookahead_leakage` and `test_own_label_never_used` change future and own labels
and assert that the features stay identical.

## Extension points

- **More history days.** `FeatureBuilder.fit` takes a single history frame. Making it accept
  several days and adding same-weekday lags only touches `features.py` and `DataConfig`.
- **New models.** Add a branch to `models.fit_model` and an entry under `models:` in the YAML.
  The NNLS blender picks it up automatically.
- **Experiment tracking.** Set `tracking.mlflow: true`. Params, forward-validation metrics and
  the whole run directory are logged.
- **Serving.** `model_bundle.joblib` holds the fitted `FeatureBuilder`, the models, blend
  weights and origin. `traffic-demand predict` is the reference consumer, and a FastAPI
  wrapper would load the same bundle.
