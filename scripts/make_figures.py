"""Render the README figures from saved run artifacts.

Usage: python scripts/make_figures.py [run_dir] [--out docs/assets]
Reads <run_dir>/metrics.json and <run_dir>/feature_importance.csv from a training run,
artifacts/ablation.json (scripts/ablation.py) and artifacts/horizon.json
(scripts/horizon_analysis.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _title(ax, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=4)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")


def validation_comparison(metrics: dict, ablation: dict, out: Path) -> None:
    fv = metrics["forward_validation"]
    rows = [
        ("Yesterday's value, same slot (baseline)", list(fv["baselines"].values())[0]["score"], False),
        (
            "Original features, time-based validation",
            ablation["no same-day drift features (~original approach)"]["blend"],
            False,
        ),
        ("This pipeline, time-based validation", fv["blend"]["score"], True),
        (
            "This pipeline, shuffled K-fold (optimistic)",
            metrics["random_kfold_validation"]["blend"]["score"],
            False,
        ),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    for i, (_label, score, hero) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.hlines(y, 55, score, color=GRID, lw=1.5, zorder=1)
        ax.scatter(
            score, y, s=90, color=SERIES[0] if hero else MUTED, edgecolor="white", linewidth=2, zorder=3
        )
        ax.text(
            score + 0.9,
            y,
            f"{score:.2f}",
            va="center",
            fontsize=10,
            color=TEXT,
            fontweight="bold" if hero else "normal",
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(55, 101)
    ax.set_xlabel("Score (100 × R²)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    _title(
        ax,
        "Validation scores",
        "Forward validation mirrors the test: train on earlier slots, score later ones",
    )
    fig.savefig(out / "validation_scores.png")
    plt.close(fig)


def horizon_decay(horizon: dict, out: Path) -> None:
    h = sorted(int(k) for k in horizon)
    series = [
        ("model", "Model (blend)"),
        ("last_observed_today", "Last value observed today"),
        ("yesterday_same_slot", "Yesterday, same slot"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for color, (key, label) in zip(SERIES, series, strict=True):
        ys = [horizon[str(x)][key] for x in h]
        ax.plot(h, ys, color=color, lw=2, marker="o", ms=6.5, mec="white", mew=1.5, label=label)
        ax.text(h[-1] + 0.15, ys[-1], f"{label}  {ys[-1]:.1f}", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(h, [f"{x}\n({x * 15} min)" for x in h], fontsize=8.5)
    ax.set_xlim(h[0] - 0.3, h[-1] + 0.3)
    ax.set_ylim(40, 100)
    ax.set_xlabel("Forecast horizon (slots ahead)")
    ax.set_ylabel("Score (100 × R²)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=9, ncols=3, bbox_to_anchor=(0, -0.42))
    _title(
        ax,
        "Accuracy by forecast horizon",
        "Pooled over forward cutoffs at slots 2 and 3; test spans 1-47 slots ahead",
    )
    fig.savefig(out / "horizon_decay.png")
    plt.close(fig)


def feature_importance(imp: pd.DataFrame, out: Path, top: int = 12) -> None:
    s = imp["mean"].sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.barh(range(len(s)), s.values * 100, color=SERIES[0], height=0.62, edgecolor="white", linewidth=1)
    for i, v in enumerate(s.values * 100):
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(s)), s.index, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of total gain, averaged over models (%)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    _title(ax, f"Top {top} features", "Final models, normalised gain importance")
    fig.savefig(out / "feature_importance.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", nargs="?", default="artifacts/v1.0.0", type=Path)
    ap.add_argument("--ablation", default="artifacts/ablation.json", type=Path)
    ap.add_argument("--horizon", default="artifacts/horizon.json", type=Path)
    ap.add_argument("--out", default="docs/assets", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((args.run_dir / "metrics.json").read_text())
    ablation = json.loads(args.ablation.read_text())
    validation_comparison(metrics, ablation, args.out)
    horizon_decay(json.loads(args.horizon.read_text()), args.out)
    feature_importance(pd.read_csv(args.run_dir / "feature_importance.csv", index_col=0), args.out)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
