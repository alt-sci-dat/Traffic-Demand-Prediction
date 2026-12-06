"""Typed configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    train: Path
    test: Path
    sample_submission: Path
    artifacts_dir: Path


@dataclass(frozen=True)
class DataConfig:
    history_day: int = 48
    target_day: int = 49
    slots_per_day: int = 96


@dataclass(frozen=True)
class FeatureConfig:
    lag_offsets: tuple[int, ...] = (-12, -8, -4, -2, -1, 1, 2, 4, 8, 12)
    window_offsets: tuple[int, ...] = (-8, -4, -1, 0, 1, 4, 8)
    geo_prefix_len: int = 4
    knn_neighbours: int = 5
    drift_clip: tuple[float, float] = (0.2, 5.0)


@dataclass(frozen=True)
class TrainingConfig:
    augment_origins: bool = True
    max_origins_per_row: int = 8
    target_transform: str = "none"


@dataclass(frozen=True)
class ValidationConfig:
    scheme: str = "forward"
    cutoffs: tuple[int, ...] = (4, 5, 6)
    report_random_kfold: bool = True
    kfold_splits: int = 5


@dataclass(frozen=True)
class ModelSpec:
    enabled: bool
    params: dict[str, Any]


@dataclass(frozen=True)
class ModelsConfig:
    specs: dict[str, ModelSpec]
    early_stopping_rounds: int = 200
    final_iterations_multiplier: float = 1.1


@dataclass(frozen=True)
class TrackingConfig:
    mlflow: bool = False
    experiment: str = "traffic-demand"


@dataclass(frozen=True)
class Config:
    seed: int
    paths: Paths
    data: DataConfig
    features: FeatureConfig
    training: TrainingConfig
    validation: ValidationConfig
    models: ModelsConfig
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict[str, Any]:
        def _conv(o: Any) -> Any:
            if isinstance(o, Path):
                try:  # keep saved configs portable: store paths relative to the CWD
                    return str(o.relative_to(Path.cwd()))
                except ValueError:
                    return str(o)
            if isinstance(o, dict):
                return {k: _conv(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_conv(v) for v in o]
            return o

        return _conv(asdict(self))


_MODEL_NAMES = ("lightgbm", "xgboost", "catboost")


def load_config(path: str | Path, root: str | Path | None = None) -> Config:
    """Load a YAML config. Relative paths resolve against ``root`` (default: CWD)."""
    raw = yaml.safe_load(Path(path).read_text())
    base = Path(root) if root else Path.cwd()

    def _p(key: str) -> Path:
        p = Path(raw["paths"][key])
        return p if p.is_absolute() else base / p

    models_raw = raw.get("models", {})
    specs = {
        name: ModelSpec(
            enabled=bool(models_raw[name].get("enabled", True)),
            params=dict(models_raw[name].get("params", {})),
        )
        for name in _MODEL_NAMES
        if name in models_raw
    }
    f = raw.get("features", {})
    v = raw.get("validation", {})
    return Config(
        seed=int(raw.get("seed", 42)),
        paths=Paths(**{k: _p(k) for k in ("train", "test", "sample_submission", "artifacts_dir")}),
        data=DataConfig(**raw.get("data", {})),
        features=FeatureConfig(
            lag_offsets=tuple(f.get("lag_offsets", FeatureConfig.lag_offsets)),
            window_offsets=tuple(f.get("window_offsets", FeatureConfig.window_offsets)),
            geo_prefix_len=int(f.get("geo_prefix_len", 4)),
            knn_neighbours=int(f.get("knn_neighbours", 5)),
            drift_clip=tuple(f.get("drift_clip", (0.2, 5.0))),
        ),
        training=TrainingConfig(**raw.get("training", {})),
        validation=ValidationConfig(
            scheme=v.get("scheme", "forward"),
            cutoffs=tuple(v.get("cutoffs", (4, 5, 6))),
            report_random_kfold=bool(v.get("report_random_kfold", True)),
            kfold_splits=int(v.get("kfold_splits", 5)),
        ),
        models=ModelsConfig(
            specs=specs,
            early_stopping_rounds=int(models_raw.get("early_stopping_rounds", 200)),
            final_iterations_multiplier=float(models_raw.get("final_iterations_multiplier", 1.1)),
        ),
        tracking=TrackingConfig(**raw.get("tracking", {})),
    )
