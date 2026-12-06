# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-07

### Added
- `traffic_demand` package with a typed YAML config, CLI (`train`, `validate`, `predict`)
  and a saved model bundle.
- Rolling-origin (forward) validation that mirrors the test information set.
- Origin-bounded same-day drift features with geohash → region → city fallback.
- Multi-origin training augmentation covering forecast horizons 1–9.
- CatBoost alongside XGBoost and LightGBM; NNLS blend weights from forward folds.
- Spatial nearest-neighbour fallback (BallTree, haversine) for locations with no history.
- Leakage tests, schema tests and an end-to-end CLI test; CI on Python 3.10 and 3.12.
- Architecture docs, ADRs, model card, ablation and horizon-analysis scripts, README figures.
- Optional MLflow tracking and a Dockerfile.

### Changed
- Model selection now uses forward validation (94.74) instead of shuffled K-fold. The original
  feature set scores 92.75 under the new scheme, against 95.29 under the old one.

### Removed
- Best-of-N run selection (`multi_run.py`), test-fitted domain weights and unused
  extended-feature code. The original scripts are kept in `legacy/`.

## [0.1.0] - 2026-06

### Added
- Original competition submission: LightGBM + XGBoost on 41 features, shuffled 5-fold CV
  (reported 95.28).
