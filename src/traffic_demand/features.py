"""Feature engineering.

Every feature is computed from information that would really be available at
forecast time:

* **History-day features** come only from day 48 ("yesterday"), which is fully
  observed before the target day starts.
* **Same-day drift features** come only from target-day rows whose slot is
  strictly earlier than the row's *forecast origin*. For the test set the origin
  is the first unobserved slot (02:15), so they use 00:00-02:00. For training rows
  the origin is set at or before the row's own slot, so a row never sees its own
  label or anything after it.

The ``FeatureBuilder`` is fitted on (history, observed) frames and transforms any
frame that carries ``geohash``, ``slot``, context columns and an ``origin`` column.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pygeohash as pgh
from sklearn.neighbors import BallTree

from .config import FeatureConfig

log = logging.getLogger(__name__)

ROAD_CODES = {"Residential": 0, "Street": 1, "Highway": 2}
WEATHER_CODES = {"Sunny": 0, "Rainy": 1, "Foggy": 2, "Snowy": 3}
CATEGORICAL_FEATURES = ["period", "road_type", "weather", "large_vehicles", "landmarks"]
_EPS = 1e-6
_DRIFT_SMOOTHING = 0.05  # pseudo-demand added to both sides of the drift ratio


def _decode(geohashes: pd.Index) -> pd.DataFrame:
    coords = [pgh.decode(h) for h in geohashes]
    return pd.DataFrame(coords, index=geohashes, columns=["lat", "lon"]).astype(float)


@dataclass
class FeatureBuilder:
    cfg: FeatureConfig
    slots_per_day: int = 96
    _fitted: bool = field(default=False, init=False)

    # ------------------------------------------------------------------ fit
    def fit(self, history: pd.DataFrame, observed: pd.DataFrame) -> FeatureBuilder:
        h = history.copy()
        h["prefix"] = h["geohash"].str[: self.cfg.geo_prefix_len]
        self.global_mean_ = float(h["demand"].mean())

        # Temperature imputation uses history only
        self.temp_by_weather_ = h.groupby("Weather")["Temperature"].median()
        self.temp_global_ = float(h["Temperature"].median())

        # (geohash, slot) -> demand on the history day
        self.hist_lookup_ = h.groupby(["geohash", "slot"])["demand"].mean()

        g = h.groupby("geohash")["demand"]
        self.geo_stats_ = pd.DataFrame(
            {
                "h_geo_mean": g.mean(),
                "h_geo_std": g.std(),
                "h_geo_min": g.min(),
                "h_geo_max": g.max(),
                "h_geo_n": g.size(),
            }
        )
        s = h.groupby("slot")["demand"]
        self.slot_stats_ = pd.DataFrame({"h_slot_mean": s.mean(), "h_slot_std": s.std()})
        self.prefix_stats_ = h.groupby("prefix")["demand"].agg(h_prefix_mean="mean", h_prefix_std="std")
        self.prefix_slot_ = h.groupby(["prefix", "slot"])["demand"].mean().rename("h_prefix_slot_mean")
        self.road_slot_ = h.groupby(["RoadType", "slot"])["demand"].mean().rename("h_road_slot_mean")
        self.lanes_slot_ = h.groupby(["NumberofLanes", "slot"])["demand"].mean().rename("h_lanes_slot_mean")
        self.weather_slot_ = h.groupby(["Weather", "slot"])["demand"].mean().rename("h_weather_slot_mean")

        # Spatial index over history geohashes for neighbour-based fallbacks
        self.hist_geos_ = pd.Index(sorted(h["geohash"].unique()))
        coords = _decode(self.hist_geos_)
        self.tree_ = BallTree(np.radians(coords[["lat", "lon"]].values), metric="haversine")

        self._fit_drift(observed)
        self._fitted = True
        return self

    def _fit_drift(self, observed: pd.DataFrame) -> None:
        """Cumulative same-day vs history-day demand, for every possible origin.

        ``drift_[(geohash, origin)]`` summarises target-day rows with slot < origin.
        """
        obs = observed[["geohash", "slot", "demand"]].copy()
        obs["prefix"] = obs["geohash"].str[: self.cfg.geo_prefix_len]
        obs["h_demand"] = self.hist_lookup_.reindex(pd.MultiIndex.from_frame(obs[["geohash", "slot"]])).values
        paired = obs.dropna(subset=["h_demand"])
        self.max_origin_ = int(obs["slot"].max()) + 1 if len(obs) else 0

        geo_rows, pre_rows, glob_rows = [], [], []
        for origin in range(1, self.max_origin_ + 1):
            seen = paired[paired["slot"] < origin]
            if seen.empty:
                continue
            gg = seen.groupby("geohash").agg(
                d_sum=("demand", "sum"), h_sum=("h_demand", "sum"), d_n=("demand", "size")
            )
            last = obs[obs["slot"] < origin].sort_values("slot").groupby("geohash").tail(1)
            last = last.set_index("geohash")[["slot", "demand", "h_demand"]].rename(
                columns={"slot": "last_slot", "demand": "last_obs", "h_demand": "last_obs_hist"}
            )
            gg = gg.join(last, how="outer")
            gg["origin"] = origin
            geo_rows.append(gg)

            pp = seen.groupby("prefix").agg(p_d_sum=("demand", "sum"), p_h_sum=("h_demand", "sum"))
            pp["origin"] = origin
            pre_rows.append(pp)
            glob_rows.append(
                {"origin": origin, "g_d_sum": seen["demand"].sum(), "g_h_sum": seen["h_demand"].sum()}
            )

        lo, hi = self.cfg.drift_clip
        if geo_rows:
            geo = pd.concat(geo_rows).reset_index().rename(columns={"index": "geohash"})
            geo["geo_drift"] = ((geo["d_sum"] + _DRIFT_SMOOTHING) / (geo["h_sum"] + _DRIFT_SMOOTHING)).clip(
                lo, hi
            )
            self.drift_geo_ = geo.set_index(["geohash", "origin"])
            pre = pd.concat(pre_rows).reset_index()
            pre["prefix_drift"] = (
                (pre["p_d_sum"] + _DRIFT_SMOOTHING) / (pre["p_h_sum"] + _DRIFT_SMOOTHING)
            ).clip(lo, hi)
            self.drift_prefix_ = pre.set_index(["prefix", "origin"])["prefix_drift"]
            glob = pd.DataFrame(glob_rows)
            glob["global_drift"] = (glob["g_d_sum"] / glob["g_h_sum"].clip(lower=_EPS)).clip(lo, hi)
            self.drift_global_ = glob.set_index("origin")["global_drift"]
        else:
            self.drift_geo_ = None

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FeatureBuilder.transform called before fit")
        if "origin" not in df.columns:
            raise ValueError("frame must carry an 'origin' column (first unobserved slot)")
        if (df["origin"] > df["slot"]).any():
            raise ValueError("origin must be <= slot for every row (no look-ahead)")

        x = pd.DataFrame(index=df.index)
        geo, slot = df["geohash"], df["slot"].astype(int)
        prefix = geo.str[: self.cfg.geo_prefix_len]

        # --- time
        x["slot"] = slot
        x["hour"] = slot // 4
        ang = 2 * np.pi * slot / self.slots_per_day
        x["slot_sin"], x["slot_cos"] = np.sin(ang), np.cos(ang)
        x["period"] = pd.cut(x["hour"], bins=[-1, 5, 11, 17, 20, 24], labels=False).astype(int)
        x["horizon"] = slot - df["origin"] + 1

        # --- location
        coords = _decode(pd.Index(geo.unique())).reindex(geo.values)
        x["lat"], x["lon"] = coords["lat"].values, coords["lon"].values

        # --- context
        x["road_type"] = df["RoadType"].map(ROAD_CODES).fillna(3).astype(int)
        x["weather"] = df["Weather"].map(WEATHER_CODES).fillna(4).astype(int)
        x["large_vehicles"] = (df["LargeVehicles"] == "Allowed").astype(int)
        x["landmarks"] = (df["Landmarks"] == "Yes").astype(int)
        x["lanes"] = df["NumberofLanes"].astype(int)
        temp = df["Temperature"].fillna(df["Weather"].map(self.temp_by_weather_))
        x["temperature"] = temp.fillna(self.temp_global_).values
        x["temperature_missing"] = df["Temperature"].isna().astype(int)

        # --- history-day aggregates
        x = x.join(self.geo_stats_.reindex(geo.values).set_index(df.index))
        x = x.join(self.slot_stats_.reindex(slot.values).set_index(df.index))
        x = x.join(self.prefix_stats_.reindex(prefix.values).set_index(df.index))
        for table, keys in (
            (self.prefix_slot_, [prefix, slot]),
            (self.road_slot_, [df["RoadType"], slot]),
            (self.lanes_slot_, [df["NumberofLanes"], slot]),
            (self.weather_slot_, [df["Weather"], slot]),
        ):
            x[table.name] = table.reindex(pd.MultiIndex.from_arrays(keys)).values
        x["h_geo_vs_prefix"] = (x["h_geo_mean"] / (x["h_prefix_mean"] + _EPS)).clip(0, 10)
        x["h_geo_cv"] = (x["h_geo_std"] / (x["h_geo_mean"] + _EPS)).clip(0, 10)

        # --- history-day lags at the same and neighbouring slots
        x["lag_0"] = self._lag(geo, slot)
        x["has_lag"] = x["lag_0"].notna().astype(int)
        x["knn_lag_0"] = self._knn_lag(geo, slot)
        for off in self.cfg.lag_offsets:
            x[f"lag_{off:+d}"] = self._lag(geo, (slot + off).clip(0, self.slots_per_day - 1))
        win = np.column_stack([x["lag_0"] if o == 0 else x[f"lag_{o:+d}"] for o in self.cfg.window_offsets])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            x["lag_win_mean"] = np.nanmean(win, axis=1)
            x["lag_win_std"] = np.nanstd(win, axis=1)
        x["lag_filled"] = (
            x["lag_0"].fillna(x["knn_lag_0"]).fillna(x["h_prefix_slot_mean"]).fillna(x["h_slot_mean"])
        )
        x["lag_vs_geo_mean"] = (x["lag_filled"] / (x["h_geo_mean"] + _EPS)).clip(0, 10)

        # --- same-day drift (causal w.r.t. origin)
        x = self._add_drift(x, geo, prefix, df["origin"].astype(int), slot)
        return x

    def _lag(self, geo: pd.Series, slot: pd.Series) -> np.ndarray:
        return self.hist_lookup_.reindex(pd.MultiIndex.from_arrays([geo, slot])).values

    def _knn_lag(self, geo: pd.Series, slot: pd.Series) -> np.ndarray:
        """Mean history-day demand of the k nearest *other* geohashes at the same slot."""
        k = self.cfg.knn_neighbours
        uniq = pd.Index(geo.unique())
        q = np.radians(_decode(uniq)[["lat", "lon"]].values)
        _, idx = self.tree_.query(q, k=min(k + 1, len(self.hist_geos_)))
        pairs = pd.DataFrame(
            {
                "geohash": np.repeat(uniq.values, idx.shape[1]),
                "nb": self.hist_geos_.values[idx.ravel()],
            }
        )
        pairs = pairs[pairs["geohash"] != pairs["nb"]].groupby("geohash").head(k)
        rows = pd.DataFrame({"geohash": geo.values, "slot": slot.values, "_row": np.arange(len(geo))})
        m = rows.merge(pairs, on="geohash", how="left")
        m["v"] = self.hist_lookup_.reindex(pd.MultiIndex.from_arrays([m["nb"], m["slot"]])).values
        return m.groupby("_row")["v"].mean().reindex(np.arange(len(geo))).values

    def _add_drift(self, x: pd.DataFrame, geo, prefix, origin, slot) -> pd.DataFrame:
        cols = [
            "geo_drift",
            "prefix_drift",
            "global_drift",
            "drift",
            "drift_n",
            "last_obs",
            "last_obs_gap",
            "last_obs_ratio",
            "lag_drift_adj",
        ]
        if self.drift_geo_ is None:
            for c in cols:
                x[c] = np.nan
            return x
        o = origin.clip(upper=self.max_origin_)
        g = self.drift_geo_.reindex(pd.MultiIndex.from_arrays([geo, o]))
        x["geo_drift"] = g["geo_drift"].values
        x["drift_n"] = g["d_n"].fillna(0).values
        x["prefix_drift"] = self.drift_prefix_.reindex(pd.MultiIndex.from_arrays([prefix, o])).values
        x["global_drift"] = self.drift_global_.reindex(o.values).values
        # Hierarchical fallback: geohash -> region -> global -> no drift
        x["drift"] = x["geo_drift"].fillna(x["prefix_drift"]).fillna(x["global_drift"]).fillna(1.0)
        x["last_obs"] = g["last_obs"].values
        x["last_obs_gap"] = slot.values - g["last_slot"].values
        x["last_obs_ratio"] = g["last_obs"].values / (g["last_obs_hist"].values + _EPS)
        x["last_obs_ratio"] = x["last_obs_ratio"].clip(*self.cfg.drift_clip)
        x["lag_drift_adj"] = (x["lag_filled"] * x["drift"]).clip(0, 1)
        return x


def make_training_rows(
    observed: pd.DataFrame,
    *,
    augment: bool,
    max_origins: int,
    min_origin: int = 1,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Attach forecast origins to labelled target-day rows.

    Without augmentation each row's origin equals its own slot (horizon 1). With
    augmentation a row at slot ``s`` is replicated for origins in ``[min_origin, s]``
    (capped at ``max_origins`` most-recent origins), exposing the model to longer
    horizons. Rows with slot < ``min_origin`` keep origin = slot.
    """
    if not augment:
        out = observed.copy()
        out["origin"] = out["slot"]
        return out
    parts = []
    for s, grp in observed.groupby("slot"):
        lo = max(min_origin, int(s) - max_origins + 1)
        origins = range(lo, int(s) + 1) if s >= min_origin else [int(s)]
        for o in origins:
            g = grp.copy()
            g["origin"] = o
            parts.append(g)
    return pd.concat(parts, ignore_index=True)
