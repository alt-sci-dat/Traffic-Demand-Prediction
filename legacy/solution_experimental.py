import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import pygeohash as pgh
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors as _NNS
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool as CB_Pool

SEED = 42
DATA_DIR = 'dataset'
TEST_SLOT_MIN = 9   # 2:15
TEST_SLOT_MAX = 55  # 13:45

# ── 1. Load ──────────────────────────────────────────────────────────────────

train = pd.read_csv(f'{DATA_DIR}/train.csv')
test  = pd.read_csv(f'{DATA_DIR}/test.csv')

day48       = train[train['day'] == 48].copy().reset_index(drop=True)
day49_train = train[train['day'] == 49].copy().reset_index(drop=True)

print(f"day48: {day48.shape}  day49_train: {day49_train.shape}  test: {test.shape}")

_p48 = day48['timestamp'].str.split(':', expand=True).astype(int)
day48['_slot'] = _p48[0] * 4 + _p48[1] // 15


# ── 2. Lookup tables ──────────────────────────────────────────────────────────

day49_train['geo_prefix'] = day49_train['geohash'].str[:4]
day48['geo_prefix']       = day48['geohash'].str[:4]

# Day-48 test-range stats (same time-of-day as test)
d48_tr = day48[(day48['_slot'] >= TEST_SLOT_MIN) & (day48['_slot'] <= TEST_SLOT_MAX)]
D48_TR_GLOBAL = d48_tr['demand'].mean()
d48_tr_geo    = (d48_tr.groupby('geohash')['demand']
                 .agg(d48_tr_geo_mean='mean', d48_tr_geo_std='std',
                      d48_tr_geo_max='max', d48_tr_geo_min='min').reset_index())
d48_tr_prefix = (d48_tr.groupby('geo_prefix')['demand']
                 .mean().rename('d48_tr_prefix_mean').reset_index())
# Day-48 nighttime stats
d48_night     = day48[day48['_slot'] <= 8]
d48_night_geo = d48_night.groupby('geohash')['demand'].mean().rename('d48_night_geo_mean').reset_index()
D48_NIGHT_GLOBAL = d48_night['demand'].mean()

# Day-48 all-day stats
d48_ts       = (day48.groupby('timestamp')['demand']
                .agg(d48_ts_mean='mean', d48_ts_std='std',
                     d48_ts_min='min',   d48_ts_max='max').reset_index())
d48_geo      = (day48.groupby('geohash')['demand']
                .agg(d48_geo_mean='mean', d48_geo_std='std',
                     d48_geo_max='max', d48_geo_min='min').reset_index())
d48_prefix   = (day48.groupby('geo_prefix')['demand']
                .agg(d48_prefix_mean='mean', d48_prefix_std='std').reset_index())
d48_rt_ts    = day48.groupby(['RoadType','timestamp'])['demand'].mean().rename('d48_rt_ts_mean').reset_index()
d48_lanes_ts = day48.groupby(['NumberofLanes','timestamp'])['demand'].mean().rename('d48_lanes_ts_mean').reset_index()

slot_lookup = day48.groupby(['geohash','_slot'])['demand'].mean()
d48_direct  = day48.groupby(['geohash','timestamp'])['demand'].mean().rename('lag_demand').reset_index()

# Spatial KNN: for missing-lag rows, interpolate from nearest day-48 geohashes
_d48_geo_list   = sorted(day48['geohash'].unique())
_d48_geo_coords = np.array([pgh.decode(h) for h in _d48_geo_list])
_knn5 = _NNS(n_neighbors=5, algorithm='ball_tree', metric='haversine')
_knn5.fit(np.radians(_d48_geo_coords))
_d48_nb = d48_direct.rename(columns={'geohash': 'nb_geo', 'lag_demand': 'nb_demand'})

def _build_knn_lag(fe_df):
    """Average demand of up to 3 nearest day-48 geohashes at the same timestamp."""
    unique_geos = sorted(fe_df['geohash'].unique())
    geo_coords  = np.array([pgh.decode(h) for h in unique_geos])
    _, idxs     = _knn5.kneighbors(np.radians(geo_coords), n_neighbors=5)
    nb_df = pd.DataFrame({
        'geohash': np.repeat(unique_geos, 5),
        'nb_geo':  [_d48_geo_list[i] for row in idxs for i in row],
    })
    fe_nb = (fe_df[['geohash','timestamp']].reset_index()
             .merge(nb_df, on='geohash', how='left')
             .merge(_d48_nb, on=['nb_geo','timestamp'], how='left'))
    return (fe_nb.groupby('index')['nb_demand'].mean()
            .reindex(range(len(fe_df))).values)

D48_GLOBAL_MEAN = day48['demand'].mean()
weather_temp    = day48.groupby('Weather')['Temperature'].median()
GLOBAL_TEMP     = day48['Temperature'].median()

# Weather × timestamp demand on day-48 (captures weather-conditional time patterns)
d48_weather_ts    = (day48.groupby(['Weather', 'timestamp'])['demand']
                     .mean().rename('d48_weather_ts_mean').reset_index())

print(f"d48_tr_geo coverage   : {test['geohash'].isin(d48_tr_geo['geohash']).mean()*100:.1f}%")


# ── 3. Feature engineering ───────────────────────────────────────────────────

_geo_cache = {}
def _decode(h):
    if h not in _geo_cache:
        _geo_cache[h] = pgh.decode(h)
    return _geo_cache[h]

def build_features(df, include_d48_lag=True):
    df = df.copy()
    df['geo_prefix'] = df['geohash'].str[:4]

    # Temporal
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['hour']      = parts[0]
    df['minute']    = parts[1]
    df['time_slot'] = df['hour'] * 4 + df['minute'] // 15
    df['hour_sin']  = np.sin(2 * np.pi * df['hour']      / 24)
    df['hour_cos']  = np.cos(2 * np.pi * df['hour']      / 24)
    df['slot_sin']  = np.sin(2 * np.pi * df['time_slot'] / 96)
    df['slot_cos']  = np.cos(2 * np.pi * df['time_slot'] / 96)
    df['period'] = pd.cut(df['hour'], bins=[-1,5,11,17,20,24], labels=[0,1,2,3,4]).astype(np.int8)

    # Spatial
    dec = df['geohash'].map(_decode)
    df['lat'] = dec.map(lambda x: x[0])
    df['lon'] = dec.map(lambda x: x[1])

    # Categoricals
    df['LargeVehicles_bin'] = (df['LargeVehicles'] == 'Allowed').astype(np.int8)
    df['Landmarks_bin']     = (df['Landmarks']     == 'Yes'    ).astype(np.int8)
    df['RoadType_enc'] = df['RoadType'].map({'Residential':0,'Street':1,'Highway':2}).fillna(3).astype(np.int8)
    df['Weather_enc']  = df['Weather'].map({'Sunny':0,'Rainy':1,'Foggy':2,'Snowy':3}).fillna(4).astype(np.int8)

    # Temperature
    mask = df['Temperature'].isnull()
    if mask.any():
        df.loc[mask, 'Temperature'] = df.loc[mask, 'Weather'].map(weather_temp)
    df['Temperature'] = df['Temperature'].fillna(GLOBAL_TEMP)

    # Day-48 test-range stats
    df = df.merge(d48_tr_geo,    on='geohash',    how='left')
    df = df.merge(d48_tr_prefix, on='geo_prefix', how='left')
    df = df.merge(d48_night_geo, on='geohash',    how='left')
    df['d48_tr_geo_mean']    = df['d48_tr_geo_mean'].fillna(df['d48_tr_prefix_mean']).fillna(D48_TR_GLOBAL)
    df['d48_tr_geo_std']     = df['d48_tr_geo_std'].fillna(0)
    df['d48_tr_geo_max']     = df['d48_tr_geo_max'].fillna(df['d48_tr_prefix_mean']).fillna(D48_TR_GLOBAL)
    df['d48_tr_geo_min']     = df['d48_tr_geo_min'].fillna(df['d48_tr_prefix_mean']).fillna(D48_TR_GLOBAL)
    df['d48_tr_prefix_mean'] = df['d48_tr_prefix_mean'].fillna(D48_TR_GLOBAL)
    df['d48_night_geo_mean'] = df['d48_night_geo_mean'].fillna(D48_NIGHT_GLOBAL)
    df['d48_night_to_tr_ratio'] = (
        df['d48_tr_geo_mean'] / df['d48_night_geo_mean'].replace(0, 1e-6)
    ).clip(0, 10)

    # Day-48 all-day stats (needed before interaction features)
    df = df.merge(d48_geo,     on='geohash',                      how='left')
    df = df.merge(d48_ts,      on='timestamp',                    how='left')
    df = df.merge(d48_prefix,  on='geo_prefix',                   how='left')
    df = df.merge(d48_rt_ts,   on=['RoadType', 'timestamp'],      how='left')
    df = df.merge(d48_lanes_ts,on=['NumberofLanes', 'timestamp'], how='left')
    for col in ['d48_geo_mean','d48_geo_std','d48_geo_max','d48_geo_min',
                'd48_ts_mean','d48_ts_std','d48_ts_min','d48_ts_max',
                'd48_prefix_mean','d48_prefix_std',
                'd48_rt_ts_mean','d48_lanes_ts_mean']:
        df[col] = df[col].fillna(D48_GLOBAL_MEAN)

    # Interaction / ratio features
    df['geo_x_slot']       = (df['d48_tr_geo_mean'] * df['d48_ts_mean'] / D48_TR_GLOBAL).clip(0, 1)
    df['d48_ts_norm']      = (df['d48_ts_mean'] / D48_TR_GLOBAL).clip(0, 5)
    df['ts_vs_global']     = (df['d48_ts_mean'] / D48_GLOBAL_MEAN).clip(0, 5)
    df['geo_prefix_ratio'] = (df['d48_geo_mean'] / df['d48_prefix_mean'].replace(0, 1e-6)).clip(0, 5)
    df['d48_geo_cv']       = (df['d48_geo_std']  / df['d48_geo_mean'].replace(0, 1e-6)).clip(0, 5)

    # Weather × timestamp demand on day-48 (direct benchmark for weather-conditional demand)
    df = df.merge(d48_weather_ts, on=['Weather', 'timestamp'], how='left')
    df['d48_weather_ts_mean'] = df['d48_weather_ts_mean'].fillna(D48_TR_GLOBAL)

    # Spatial KNN lag: average demand of nearest day-48 geohashes at same timestamp.
    # Used as a smarter fallback for rows missing a direct day-48 lag.
    knn_vals    = _build_knn_lag(df)
    df['knn_lag'] = np.where(np.isnan(knn_vals), df['d48_tr_geo_mean'].values, knn_vals)

    # Day-48 lag features
    if include_d48_lag:
        df = df.merge(d48_direct, on=['geohash','timestamp'], how='left')
        df['has_lag']    = (~df['lag_demand'].isnull()).astype(np.int8)
        # knn_lag as primary fallback (spatial interpolation), geo_x_slot as secondary
        df['lag_demand'] = (df['lag_demand']
                            .fillna(pd.Series(df['knn_lag'].values, index=df.index))
                            .fillna(df['geo_x_slot']))
        for delta, name in [
            (-1,'lag_m1'),(1,'lag_p1'),(-2,'lag_m2'),(2,'lag_p2'),
            (-4,'lag_m4'),(4,'lag_p4'),(-6,'lag_m6'),(6,'lag_p6'),
            (-8,'lag_m8'),(8,'lag_p8'),(-12,'lag_m12'),(12,'lag_p12'),
        ]:
            adj = (df['time_slot'] + delta).clip(0,95)
            idx = pd.MultiIndex.from_arrays([df['geohash'], adj])
            df[name] = slot_lookup.reindex(idx).values
            df[name] = df[name].fillna(df['d48_tr_geo_mean'])
        w = df[['lag_m8','lag_m4','lag_m1','lag_demand','lag_p1','lag_p4','lag_p8']].values
        df['lag_win_mean']    = w.mean(axis=1)
        df['lag_win_std']     = w.std(axis=1)
        df['lag_vs_geo_mean'] = (df['lag_demand'] / df['d48_geo_mean'].replace(0, 1e-6)).clip(0, 10)
    else:
        df['lag_demand'] = df['d48_geo_mean']
        df['has_lag']    = np.int8(0)
        for n in ['lag_m1','lag_p1','lag_m2','lag_p2','lag_m4','lag_p4',
                  'lag_m6','lag_p6','lag_m8','lag_p8','lag_m12','lag_p12']:
            df[n] = df['d48_ts_mean']
        df['lag_win_mean']    = df['d48_ts_mean']
        df['lag_win_std']     = 0.0
        df['lag_vs_geo_mean'] = (df['d48_ts_mean'] / df['d48_geo_mean'].replace(0, 1e-6)).clip(0, 10)

    return df


# ── 4. Build feature matrices ─────────────────────────────────────────────────

print("\nBuilding features...")
day48_fe = build_features(day48,       include_d48_lag=False)
day49_fe = build_features(day49_train, include_d48_lag=True)
test_fe  = build_features(test,        include_d48_lag=True)

FEATURE_COLS = [
    # Temporal (8)
    'hour','minute','time_slot','period',
    'hour_sin','hour_cos','slot_sin','slot_cos',
    # Spatial (2)
    'lat','lon',
    # Road / weather (6)
    'NumberofLanes','Temperature',
    'LargeVehicles_bin','Landmarks_bin','RoadType_enc','Weather_enc',
    # Day-48 all-day stats (10)
    'd48_geo_mean','d48_geo_std','d48_geo_max','d48_geo_min',
    'd48_ts_mean','d48_ts_std',
    'd48_prefix_mean','d48_prefix_std',
    'd48_rt_ts_mean','d48_lanes_ts_mean',
    # Ratio (1)
    'geo_prefix_ratio',
    # Day-48 lag features — ±15min, ±1hr, ±2hr, ±3hr (13)
    'lag_demand','has_lag',
    'lag_m1','lag_p1',
    'lag_m4','lag_p4',
    'lag_m8','lag_p8',
    'lag_m12','lag_p12',
    'lag_win_mean','lag_win_std','lag_vs_geo_mean',
]

X_d49  = day49_fe[FEATURE_COLS].values;  y_d49 = day49_fe['demand'].values
X_d48  = day48_fe[FEATURE_COLS].values;  y_d48 = day48_fe['demand'].values
X_test = test_fe[FEATURE_COLS].values

# Define KFold here so OOF and CV use identical splits (no cross-contamination)
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

print(f"Base features: {len(FEATURE_COLS)}  |  d49 train: {X_d49.shape}  |  test: {X_test.shape}")


# ── 4b. OOF day-49 geo encoding + adjacent-slot day-49 lags ─────────────────
#
# The day-49 training rows are from different time slots than the test rows.
# Two leak-free signals we add:
#   (a) d49_geo_mean_oof   – geohash-level day-49 mean, computed OOF so CV is honest
#   (b) d49_vs_d48_ratio   – how much demand shifted at each geohash day-48→49
#   (c) lag49_p/m slots    – actual day-49 demand at adjacent time slots from training rows

print("\nBuilding OOF day-49 features...")

day49_train['geo_prefix'] = day49_train['geohash'].str[:4]
D49_GLOBAL_MEAN  = day49_train['demand'].mean()
_d49_full_geo    = day49_train.groupby('geohash')['demand'].mean()
_d49_full_pre    = day49_train.groupby('geo_prefix')['demand'].mean()

# (a) OOF geohash-level mean + std for day-49 training rows
#     Use SAME kf splits as main CV → no cross-contamination
oof_d49_geo = np.full(len(day49_fe), D49_GLOBAL_MEAN)
oof_d49_std = np.full(len(day49_fe), 0.0)
for tr_i, val_i in kf.split(day49_fe):
    tr_sub  = day49_fe.iloc[tr_i]
    geo_m   = tr_sub.groupby('geohash')['demand'].mean()
    geo_s   = tr_sub.groupby('geohash')['demand'].std().fillna(0)
    pre_m   = tr_sub.groupby('geo_prefix')['demand'].mean()
    val_sub = day49_fe.iloc[val_i]
    oof_d49_geo[val_i] = (
        val_sub['geohash'].map(geo_m)
        .fillna(val_sub['geo_prefix'].map(pre_m))
        .fillna(D49_GLOBAL_MEAN)
    ).values
    oof_d49_std[val_i] = val_sub['geohash'].map(geo_s).fillna(0).values

def _lookup_d49_geo(fe_df):
    return (fe_df['geohash'].map(_d49_full_geo)
            .fillna(fe_df['geo_prefix'].map(_d49_full_pre))
            .fillna(D49_GLOBAL_MEAN)).values

test_d49_geo = _lookup_d49_geo(test_fe)
d48_d49_geo  = _lookup_d49_geo(day48_fe)

# (b) d49/d48 ratio per geohash
_d48_full_geo = day48.groupby('geohash')['demand'].mean()
def _d49_ratio(d49_arr, geo_ser):
    d48 = geo_ser.map(_d48_full_geo).fillna(D48_GLOBAL_MEAN).values.clip(1e-6)
    return np.clip(d49_arr / d48, 0, 5)

oof_ratio  = _d49_ratio(oof_d49_geo,   day49_fe['geohash'])
test_ratio = _d49_ratio(test_d49_geo,  test_fe['geohash'])
d48_ratio  = _d49_ratio(d48_d49_geo,   day48_fe['geohash'])

# (c) Slot-8 lookup: 2:00 on day-49 — 15 min before test starts, strongest proximity signal
_p49s = day49_train['timestamp'].str.split(':', expand=True).astype(int)
day49_train['_slot'] = _p49s[0] * 4 + _p49s[1] // 15
d49_s8_ser = day49_train[day49_train['_slot'] == 8].groupby('geohash')['demand'].mean()
d48_s8_ser = day48[day48['_slot'] == 8].groupby('geohash')['demand'].mean()

def _slot8_feat(fe_df, oof_geo_arr):
    s8 = fe_df['geohash'].map(d49_s8_ser).values.astype(float)
    return np.where(np.isnan(s8), oof_geo_arr, s8)

oof_s8  = _slot8_feat(day49_fe, oof_d49_geo)
test_s8 = _slot8_feat(test_fe,  test_d49_geo)
d48_s8  = _slot8_feat(day48_fe, d48_d49_geo)

def _s8_ratio(s8_arr, geo_ser):
    d48 = geo_ser.map(d48_s8_ser).fillna(D48_GLOBAL_MEAN).values.clip(1e-6)
    return np.clip(s8_arr / d48, 0, 5)

oof_s8_ratio  = _s8_ratio(oof_s8,  day49_fe['geohash'])
test_s8_ratio = _s8_ratio(test_s8, test_fe['geohash'])
d48_s8_ratio  = _s8_ratio(d48_s8,  day48_fe['geohash'])

# (d) d49_est_tr_oof: OOF night mean × day-48 night→testrange uplift ratio
#     Restores the original d49_est_tr feature, now computed with OOF geo mean
oof_est_tr  = (oof_d49_geo  * day49_fe['d48_night_to_tr_ratio'].values).clip(0, 1)
test_est_tr = (test_d49_geo * test_fe['d48_night_to_tr_ratio'].values).clip(0, 1)
d48_est_tr  = (d48_d49_geo  * day48_fe['d48_night_to_tr_ratio'].values).clip(0, 1)

# lag_scaled: day-48 lag × day48→49 geohash shift ratio → adjusted demand estimate
_lag_idx        = FEATURE_COLS.index('lag_demand')
oof_lag_scaled  = (X_d49[:, _lag_idx] * oof_ratio).clip(0, 1)
d48_lag_scaled  = (X_d48[:, _lag_idx] * d48_ratio).clip(0, 1)
test_lag_scaled = (X_test[:, _lag_idx] * test_ratio).clip(0, 1)

# Assemble extended matrices (+7 extra columns)
def _ext(base, geo, ratio, s8, s8r, std, est, lag_s):
    return np.column_stack([base,
                            geo.reshape(-1,1),  ratio.reshape(-1,1),
                            s8.reshape(-1,1),   s8r.reshape(-1,1),
                            std.reshape(-1,1),  est.reshape(-1,1),
                            lag_s.reshape(-1,1)])

X_d49_ext  = _ext(X_d49, oof_d49_geo,  oof_ratio,  oof_s8,  oof_s8_ratio,  oof_d49_std,  oof_est_tr,  oof_lag_scaled)
X_d48_ext  = _ext(X_d48, d48_d49_geo,  d48_ratio,  d48_s8,  d48_s8_ratio,  np.zeros(len(X_d48)), d48_est_tr, d48_lag_scaled)
X_all_ext  = np.vstack([X_d48_ext, X_d49_ext])
X_test_ext = _ext(X_test, test_d49_geo, test_ratio, test_s8, test_s8_ratio, np.zeros(len(X_test)), test_est_tr, test_lag_scaled)
y_all      = np.concatenate([y_d48, y_d49])

print(f"Extended feature dim: {X_d49_ext.shape[1]}  |  X_all: {X_all_ext.shape}  |  X_test: {X_test_ext.shape}")

# Column names for the extended feature matrix (used by CatBoost Pool)
_ext_col_names = (FEATURE_COLS +
                  ['d49_geo_mean_oof', 'd49_vs_d48_ratio',
                   'd49_slot8', 'd49_slot8_ratio',
                   'd49_geo_std_oof', 'd49_est_tr_oof',
                   'lag_scaled_oof'])

def _cb_pool(X, y=None, weights=None):
    """Build a CatBoost Pool from a numpy array, casting cat columns to int."""
    df = pd.DataFrame(X, columns=_ext_col_names)
    for c in CAT_COLS:
        df[c] = df[c].astype(int)
    return CB_Pool(df, label=y, cat_features=CAT_COLS, weight=weights)


# ── 5. Model params ───────────────────────────────────────────────────────────

LGBM_PARAMS = dict(
    objective='regression', metric='rmse',
    n_estimators=3000, learning_rate=0.02,
    num_leaves=63, min_child_samples=5,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    lambda_l1=0.05, lambda_l2=0.1,
    verbose=-1, random_state=SEED,
)

XGB_PARAMS = dict(
    objective='reg:squarederror',
    n_estimators=3000, learning_rate=0.02,
    max_depth=6, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=3, reg_alpha=0.05, reg_lambda=0.1,
    verbosity=0, random_state=SEED, device='cpu',
    early_stopping_rounds=100,
)

CB_PARAMS = dict(
    iterations=3000, learning_rate=0.02,
    depth=6, l2_leaf_reg=3, min_data_in_leaf=5,
    random_seed=SEED, verbose=False,
    early_stopping_rounds=100,
)

CAT_COLS      = ['period','LargeVehicles_bin','Landmarks_bin','RoadType_enc','Weather_enc']
cat_positions = [FEATURE_COLS.index(c) for c in CAT_COLS]


# ── 5b. Domain adaptation weights ────────────────────────────────────────────
# Day-49 training is night (slots 0-8); test is morning (slots 9-55).
# Non-temporal features (temperature, weather, road) may differ in distribution.
# We train a binary classifier to distinguish training vs test rows on these
# features, then use P(test|x)/P(train|x) as sample weights so the model
# focuses on conditions that resemble the test distribution.

# Non-temporal feature indices (skip time features, use contextual only)
_da_names = ['lat','lon','NumberofLanes','Temperature',
             'LargeVehicles_bin','Landmarks_bin','RoadType_enc','Weather_enc']
_da_idx   = [FEATURE_COLS.index(c) for c in _da_names]

X_d49_da  = X_d49[:, _da_idx]
X_test_da = X_test[:, _da_idx]

X_da = np.vstack([X_d49_da, X_test_da])
y_da = np.concatenate([np.zeros(len(X_d49)), np.ones(len(X_test))])

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_da_s = scaler.fit_transform(X_da)
da_clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
da_clf.fit(X_da_s, y_da)

p_test_given_x = da_clf.predict_proba(scaler.transform(X_d49_da))[:, 1]
p_test_given_x = np.clip(p_test_given_x, 0.02, 0.98)
domain_weights = p_test_given_x / (1 - p_test_given_x)
domain_weights = domain_weights / domain_weights.mean()
domain_weights = np.clip(domain_weights, 0.1, 10.0)

print(f"\nDomain weights — mean: {domain_weights.mean():.3f}"
      f"  min: {domain_weights.min():.3f}  max: {domain_weights.max():.3f}"
      f"  std: {domain_weights.std():.3f}")


# ── 6. Multi-seed KFold CV — 3 seeds × 5 folds = 15 models each ──────────────
# Running multiple KFold seeds averages out seed-specific variance in test
# predictions. A single 5-fold run can be unlucky; 3 seeds gives stable output.

KFOLD_SEEDS = [42, 7, 123]
lgbm_test_acc = np.zeros(len(X_test))
xgb_test_acc  = np.zeros(len(X_test))
lgbm_oof_last = np.zeros(len(X_d49))   # OOF from last seed for blend search
xgb_oof_last  = np.zeros(len(X_d49))

for ki, kseed in enumerate(KFOLD_SEEDS):
    print(f"\n── KFold seed {kseed} ────────────────────────────────────────────")
    kf_s = KFold(n_splits=5, shuffle=True, random_state=kseed)
    lgbm_oof_s = np.zeros(len(X_d49));  lgbm_test_s = np.zeros(len(X_test))
    xgb_oof_s  = np.zeros(len(X_d49));  xgb_test_s  = np.zeros(len(X_test))

    for fold, (tr, val) in enumerate(kf_s.split(X_d49), 1):
        m = lgb.LGBMRegressor(**LGBM_PARAMS)
        m.fit(X_d49[tr], y_d49[tr],
              sample_weight=domain_weights[tr],
              eval_set=[(X_d49[val], y_d49[val])],
              categorical_feature=cat_positions,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        lgbm_oof_s[val] = m.predict(X_d49[val])
        lgbm_test_s    += m.predict(X_test) / 5

        m2 = xgb.XGBRegressor(**XGB_PARAMS)
        m2.fit(X_d49[tr], y_d49[tr],
               sample_weight=domain_weights[tr],
               eval_set=[(X_d49[val], y_d49[val])], verbose=False)
        xgb_oof_s[val] = m2.predict(X_d49[val])
        xgb_test_s    += m2.predict(X_test) / 5

        lgb_s = max(0, 100*r2_score(y_d49[val], lgbm_oof_s[val]))
        xgb_s = max(0, 100*r2_score(y_d49[val], xgb_oof_s[val]))
        print(f"  fold {fold}: LGB={lgb_s:.2f}  XGB={xgb_s:.2f}")

    print(f"  OOF — LGB: {max(0,100*r2_score(y_d49,lgbm_oof_s)):.2f}"
          f"  XGB: {max(0,100*r2_score(y_d49,xgb_oof_s)):.2f}")
    lgbm_test_acc += lgbm_test_s / len(KFOLD_SEEDS)
    xgb_test_acc  += xgb_test_s  / len(KFOLD_SEEDS)
    lgbm_oof_last  = lgbm_oof_s
    xgb_oof_last   = xgb_oof_s

# Blend search on last seed's OOF
best_score, best_w = -1, (0.35, 0.65)
for wl in np.arange(0.05, 0.96, 0.05):
    wx = 1 - wl
    s = max(0, 100*r2_score(y_d49, wl*lgbm_oof_last + wx*xgb_oof_last))
    if s > best_score:
        best_score, best_w = s, (wl, wx)
wl, wx = best_w
print(f"\nBlend (last seed OOF): {best_score:.2f}  (LGB {wl:.2f} / XGB {wx:.2f})")


# ── 7. Final predictions ──────────────────────────────────────────────────────

final_preds = np.clip(wl*lgbm_test_acc + wx*xgb_test_acc, 0, 1)


# ── 8. Save ───────────────────────────────────────────────────────────────────

submission = pd.DataFrame({'Index': test['Index'], 'demand': final_preds})
submission.to_csv('submission.csv', index=False)
print(f"\nSubmission saved  ({submission.shape[0]} rows)")
print(submission.head())
print(f"\nKFold OOF : {best_score:.2f}  (LGB {wl:.2f} / XGB {wx:.2f})")
