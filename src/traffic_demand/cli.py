"""Command-line entry point: ``traffic-demand train | predict | validate``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib

from .config import load_config
from .data import load_csv
from .pipeline import forward_validation, load_datasets, make_submission, predict, run


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="traffic-demand", description=__doc__)
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="validate, fit final models, write submission + artifacts")
    t.add_argument("--config", default="configs/default.yaml")
    t.add_argument("--run-name", default=None)

    v = sub.add_parser("validate", help="forward validation only (no final fit)")
    v.add_argument("--config", default="configs/default.yaml")

    p = sub.add_parser("predict", help="score a CSV with a saved model bundle")
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--sample", default="dataset/sample_submission.csv", type=Path)
    p.add_argument("--output", required=True, type=Path)

    args = ap.parse_args(argv)
    _setup_logging(args.log_level)

    if args.cmd == "train":
        res = run(load_config(args.config), args.run_name)
        fv = res.metrics["forward_validation"]
        print(
            json.dumps(
                {
                    "run_dir": str(res.run_dir),
                    "forward_blend": fv["blend"],
                    "baselines": fv["baselines"],
                    "weights": res.weights,
                },
                indent=2,
            )
        )
    elif args.cmd == "validate":
        cfg = load_config(args.config)
        print(json.dumps(forward_validation(cfg, load_datasets(cfg)), indent=2, default=float))
    elif args.cmd == "predict":
        bundle = joblib.load(args.bundle)
        frame = load_csv(args.input, has_target=False)
        preds = predict(
            bundle["feature_builder"], bundle["models"], bundle["weights"], frame, origin=bundle["origin"]
        )
        make_submission(frame, preds, args.sample).to_csv(args.output, index=False)
        print(f"wrote {len(preds)} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
