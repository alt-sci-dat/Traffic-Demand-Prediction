import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import pygeohash as pgh
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
import xgboost as xgb

SEED = 42
DATA_DIR = 'dataset'

# ── 1. Load ──────────────────────────────────────────────────────────────────

train = pd.read_csv(f'{DATA_DIR}/train.csv')
test  = pd.read_csv(f'{DATA_DIR}/test.csv')

day48       = train[train['day'] == 48].copy().reset_index(drop=True)
day49_train = train[train['day'] == 49].copy().reset_index(drop=True)

print(f"day48 train : {day48.shape}")
print(f"day49 train : {day49_train.shape}")
print(f"test        : {test.shape}")


# ── 2. Build day-48 lookup tables (source of all lag features) ────────────────

# Direct lookup: (geohash, timestamp) → mean demand on day 48
d48_direct = (day48
              .groupby(['geohash', 'timestamp'])['demand']
              .mean()
              .rename('lag_demand')
              .reset_index())

# Slot-indexed version for adjacent-slot lags
day48_slot = day48.copy()
parts = day48_slot['timestamp'].str.split(':', expand=True).astype(int)
day48_slot['time_slot'] = parts[0] * 4 + parts[1] // 15

slot_lookup = (day48_slot
               .groupby(['geohash', 'time_slot'])['demand']
               .mean())   # Series indexed by (geohash, time_slot)

# Geohash-level stats on day 48
geo_stats = (day48
             .groupby('geohash')['demand']
             .agg(geo_mean='mean', geo_std='std', geo_max='max', geo_min='min')
             .reset_index())

# Timestamp-level stats on day 48
ts_stats = (day48
            .groupby('timestamp')['demand']
            .agg(ts_mean='mean', ts_std='std', ts_max='max')
            .reset_index())

# RoadType × timestamp mean on day 48
rt_ts = (day48
         .groupby(['RoadType', 'timestamp'])['demand']
         .mean()
         .rename('rt_ts_mean')
         .reset_index())

# NumberOfLanes × timestamp mean on day 48
lanes_ts = (day48
            .groupby(['NumberofLanes', 'timestamp'])['demand']
            .mean()
            .rename('lanes_ts_mean')
            .reset_index())

# Geohash prefix (4-char region) stats on day 48
day48['geo_prefix'] = day48['geohash'].str[:4]
prefix_stats = (day48
                .groupby('geo_prefix')['demand']
                .agg(prefix_mean='mean', prefix_std='std')
                .reset_index())

# Geohash prefix × timestamp mean on day 48
prefix_ts = (day48
             .groupby(['geo_prefix', 'timestamp'])['demand']
             .mean()
             .rename('prefix_ts_mean')
             .reset_index())

GLOBAL_MEAN = day48['demand'].mean()

# Temperature imputation table
weather_temp = day48.groupby('Weather')['Temperature'].median()
GLOBAL_TEMP  = day48['Temperature'].median()


# ── 3. Feature engineering ───────────────────────────────────────────────────

_geo_cache = {}
def _decode(h):
    if h not in _geo_cache:
        _geo_cache[h] = pgh.decode(h)
    return _geo_cache[h]

def build_features(df, include_lag=True):
    df = df.copy()

    # Temporal
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['hour']      = parts[0]
    df['minute']    = parts[1]
    df['time_slot'] = df['hour'] * 4 + df['minute'] // 15
    df['hour_sin']  = np.sin(2 * np.pi * df['hour']      / 24)
    df['hour_cos']  = np.cos(2 * np.pi * df['hour']      / 24)
    df['slot_sin']  = np.sin(2 * np.pi * df['time_slot'] / 96)
    df['slot_cos']  = np.cos(2 * np.pi * df['time_slot'] / 96)

    # Period of day: night/morning/afternoon/evening
    bins   = [-1, 5, 11, 17, 20, 24]
    labels = [0,   1,  2,  3,  4]
    df['period'] = pd.cut(df['hour'], bins=bins, labels=labels).astype(np.int8)

    # Spatial
    decoded    = df['geohash'].map(_decode)
    df['lat']  = decoded.map(lambda x: x[0])
    df['lon']  = decoded.map(lambda x: x[1])

    # Categoricals
    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(np.int8)
    df['Landmarks_bin']     = (df['Landmarks']     == 'Yes'    ).astype(np.int8)
    road_map    = {'Residential': 0, 'Street': 1, 'Highway': 2}
    weather_map = {'Sunny': 0, 'Rainy': 1, 'Foggy': 2, 'Snowy': 3}
    # Use 3 / 4 for missing (not -1) so LightGBM categorical_feature works cleanly
    df['RoadType_enc'] = df['RoadType'].map(road_map).fillna(3).astype(np.int8)
    df['Weather_enc']  = df['Weather'].map(weather_map).fillna(4).astype(np.int8)

    # Temperature imputation
    mask = df['Temperature'].isnull()
    if mask.any():
        df.loc[mask, 'Temperature'] = df.loc[mask, 'Weather'].map(weather_temp)
    df['Temperature'] = df['Temperature'].fillna(GLOBAL_TEMP)

    # Geohash prefix → region label (first 4 chars covers ~45km² cell)
    df['geo_prefix'] = df['geohash'].str[:4]

    # Aggregation features (from day 48 — no leakage for day 49 / test)
    df = df.merge(geo_stats,    on='geohash',                      how='left')
    df = df.merge(ts_stats,     on='timestamp',                    how='left')
    df = df.merge(rt_ts,        on=['RoadType', 'timestamp'],      how='left')
    df = df.merge(lanes_ts,     on=['NumberofLanes', 'timestamp'], how='left')
    df = df.merge(prefix_stats, on='geo_prefix',                   how='left')
    df = df.merge(prefix_ts,    on=['geo_prefix', 'timestamp'],    how='left')

    for col in ['geo_mean', 'geo_std', 'geo_max', 'geo_min',
                'ts_mean', 'ts_std', 'ts_max', 'rt_ts_mean', 'lanes_ts_mean',
                'prefix_mean', 'prefix_std', 'prefix_ts_mean']:
        df[col] = df[col].fillna(GLOBAL_MEAN)

    # Ratio: how much does this geohash deviate from its region average
    df['geo_vs_prefix'] = (df['geo_mean'] / df['prefix_mean'].replace(0, 1e-6)).clip(0, 10)

    # Lag features (day 48 → day 49 / test)
    if include_lag:
        # Direct lag
        df = df.merge(d48_direct, on=['geohash', 'timestamp'], how='left')
        df['lag_demand'] = df['lag_demand'].fillna(df['geo_mean'])
        df['has_lag'] = np.int8(1)

        # Adjacent-slot lags on day 48 (±15 min, ±1h, ±2h, ±3h)
        for delta, name in [
            (-1,  'lag_slot_m1'),  ( 1,  'lag_slot_p1'),
            (-4,  'lag_slot_m4'),  ( 4,  'lag_slot_p4'),
            (-8,  'lag_slot_m8'),  ( 8,  'lag_slot_p8'),
            (-12, 'lag_slot_m12'), ( 12, 'lag_slot_p12'),
        ]:
            adj_slot = (df['time_slot'] + delta).clip(0, 95)
            idx = pd.MultiIndex.from_arrays([df['geohash'], adj_slot])
            df[name] = slot_lookup.reindex(idx).values
            df[name] = df[name].fillna(df['geo_mean'])

        # Rolling stats: mean/std of lag over ±2h window
        window_names = ['lag_slot_m8', 'lag_slot_m4', 'lag_slot_m1',
                        'lag_demand',
                        'lag_slot_p1', 'lag_slot_p4', 'lag_slot_p8']
        window_arr = df[window_names].values
        df['lag_window_mean'] = window_arr.mean(axis=1)
        df['lag_window_std']  = window_arr.std(axis=1)

    else:
        df['lag_demand']  = df['geo_mean']
        df['has_lag']     = np.int8(0)
        for name in ['lag_slot_m1', 'lag_slot_p1', 'lag_slot_m4', 'lag_slot_p4',
                     'lag_slot_m8', 'lag_slot_p8', 'lag_slot_m12', 'lag_slot_p12']:
            df[name] = df['ts_mean']
        df['lag_window_mean'] = df['ts_mean']
        df['lag_window_std']  = 0.0

    return df


# ── 4. Build feature matrices ─────────────────────────────────────────────────

print("\nBuilding features...")
day49_fe = build_features(day49_train, include_lag=True)
test_fe  = build_features(test,        include_lag=True)

FEATURE_COLS = [
    'hour', 'minute', 'time_slot', 'period',
    'hour_sin', 'hour_cos', 'slot_sin', 'slot_cos',
    'lat', 'lon',
    'NumberofLanes', 'Temperature',
    'LargeVehicles_bin', 'Landmarks_bin', 'RoadType_enc', 'Weather_enc',
    'lag_demand', 'has_lag',
    'lag_slot_m1', 'lag_slot_p1',
    'lag_slot_m4', 'lag_slot_p4',
    'lag_slot_m8', 'lag_slot_p8',
    'lag_slot_m12', 'lag_slot_p12',
    'lag_window_mean', 'lag_window_std',
    'geo_mean', 'geo_std', 'geo_max', 'geo_min',
    'ts_mean', 'ts_std', 'ts_max',
    'rt_ts_mean', 'lanes_ts_mean',
    'prefix_mean', 'prefix_std', 'prefix_ts_mean', 'geo_vs_prefix',
]

X_49   = day49_fe[FEATURE_COLS].values
y_49   = day49_fe['demand'].values
X_test = test_fe[FEATURE_COLS].values

print(f"Train (day49): {X_49.shape}  |  Test: {X_test.shape}")


# ── 5. Cross-validation ───────────────────────────────────────────────────────

LGBM_PARAMS = dict(
    objective         = 'regression',
    metric            = 'rmse',
    n_estimators      = 5000,
    learning_rate     = 0.02,
    num_leaves        = 127,
    min_child_samples = 10,
    feature_fraction  = 0.8,
    bagging_fraction  = 0.8,
    bagging_freq      = 5,
    lambda_l1         = 0.05,
    lambda_l2         = 0.1,
    verbose           = -1,
    random_state      = SEED,
)

XGB_PARAMS = dict(
    objective         = 'reg:squarederror',
    n_estimators      = 5000,
    learning_rate     = 0.02,
    max_depth         = 6,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_weight  = 5,
    reg_alpha         = 0.05,
    reg_lambda        = 0.1,
    verbosity         = 0,
    random_state      = SEED,
    device            = 'cpu',
    early_stopping_rounds = 100,
)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

# --- LightGBM CV on day49 only ---
print("\n── LightGBM 5-Fold CV (day49 train) ────────────────────────────────")
lgbm_oof   = np.zeros(len(X_49))
lgbm_test  = np.zeros(len(X_test))

# Tell LightGBM which columns are categoricals (by position in FEATURE_COLS)
CAT_COLS = ['period', 'LargeVehicles_bin', 'Landmarks_bin', 'RoadType_enc', 'Weather_enc']
cat_positions = [FEATURE_COLS.index(c) for c in CAT_COLS]

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_49), 1):
    X_tr, X_val = X_49[tr_idx], X_49[val_idx]
    y_tr, y_val = y_49[tr_idx], y_49[val_idx]

    lgbm_model = lgb.LGBMRegressor(**LGBM_PARAMS)
    lgbm_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_positions,
        callbacks=[
            lgb.early_stopping(150, verbose=False),
            lgb.log_evaluation(1000),
        ],
    )
    lgbm_oof[val_idx] = lgbm_model.predict(X_val)
    lgbm_test += lgbm_model.predict(X_test) / 5

    score = max(0, 100 * r2_score(y_val, lgbm_oof[val_idx]))
    print(f"  Fold {fold}: {score:.2f}  (best_iter={lgbm_model.best_iteration_})")

lgbm_oof_score = max(0, 100 * r2_score(y_49, lgbm_oof))
print(f"LightGBM OOF : {lgbm_oof_score:.2f}")

# --- XGBoost CV on day49 only ---
print("\n── XGBoost 5-Fold CV (day49 train) ─────────────────────────────────")
xgb_oof   = np.zeros(len(X_49))
xgb_test  = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_49), 1):
    X_tr, X_val = X_49[tr_idx], X_49[val_idx]
    y_tr, y_val = y_49[tr_idx], y_49[val_idx]

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    xgb_oof[val_idx] = model.predict(X_val)
    xgb_test += model.predict(X_test) / 5

    score = max(0, 100 * r2_score(y_val, xgb_oof[val_idx]))
    print(f"  Fold {fold}: {score:.2f}  (best_iter={model.best_iteration})")

xgb_oof_score = max(0, 100 * r2_score(y_49, xgb_oof))
print(f"XGBoost OOF  : {xgb_oof_score:.2f}")


# ── 6. Ensemble ───────────────────────────────────────────────────────────────

# Grid-search blend weight on OOF predictions
best_score, best_w = -1, 0.5
for w in np.arange(0.3, 0.75, 0.05):
    blended = w * lgbm_oof + (1 - w) * xgb_oof
    s = max(0, 100 * r2_score(y_49, blended))
    if s > best_score:
        best_score, best_w = s, w

print(f"\nBest blend (LGB weight={best_w:.2f}): {best_score:.2f}")

final_preds = best_w * lgbm_test + (1 - best_w) * xgb_test
final_preds = np.clip(final_preds, 0, 1)


# ── 7. Feature importance ─────────────────────────────────────────────────────

lgbm_imp = pd.DataFrame({
    'feature'   : FEATURE_COLS,
    'importance': lgbm_model.feature_importances_,
}).sort_values('importance', ascending=False)
print("\nTop 15 features (LightGBM last fold):")
print(lgbm_imp.head(15).to_string(index=False))


# ── 8. Save submission ────────────────────────────────────────────────────────

submission = pd.DataFrame({'Index': test['Index'], 'demand': final_preds})
submission.to_csv('submission.csv', index=False)

print(f"\nSubmission saved → submission.csv  ({submission.shape[0]} rows)")
print(submission.head())
print(f"\nFinal expected competition score: ~{best_score:.2f}")
