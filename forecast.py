"""CS771 MP1 - Part 5 submission: next-day (24 h) PM2.5 forecast for the 468 Bihar stations.

forecast(history, issue_time) rebuilds the 50 engineered features for every station at issue_time,
applies each fitted component of model.pkl (delta models add back the persistence value x_t),
blends with the stored weights and clips at 0. Nothing is refitted here.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
BUNDLE = joblib.load(HERE / "model.pkl")                   # loaded once, at import
STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str})
IDS = list(STATIONS["sensor_id"])
S = len(IDS)
MAX_WINDOW = 720                                           # 30 days of hourly history is all the features need

# ---- static spatial weights (positions only), same recipe as the notebook ----
_x = (STATIONS["longitude"].to_numpy() - 85.5) * 100.3
_y = (STATIONS["latitude"].to_numpy() - 25.7) * 110.6
_xy = np.column_stack([_x, _y])
_, _nn = cKDTree(_xy).query(_xy, k=11)
W_NN = np.zeros((S, S))
W_NN[np.arange(S)[:, None], _nn[:, 1:]] = 0.1
_dist = np.sqrt(((_xy[:, None, :] - _xy[None, :, :]) ** 2).sum(-1))


def _radius_weights(r_km):
    Wr = ((_dist <= r_km) & (_dist > 0)).astype(float)
    empty = Wr.sum(axis=1) == 0
    Wr[empty] = W_NN[empty]                                # no station within r: fall back to the 10-NN mean
    return Wr / Wr.sum(axis=1, keepdims=True)


W_R25 = _radius_weights(BUNDLE["radii_km"][0])
W_R60 = _radius_weights(BUNDLE["radii_km"][1])


def _tail_mean(X, t, w):
    """Mean of rows max(0, t-w+1) .. t (inclusive) of X."""
    return X[max(0, t - w + 1): t + 1].mean(axis=0)


def build_features_window(Aw, issue_hour):
    """Aw: (n_hours, S) hourly values ending at the issue time (last row = issue time), n_hours >= 169.
    Returns the (S, 50) feature matrix in the notebook's column order."""
    t = Aw.shape[0] - 1
    M = Aw @ W_NN.T
    R25 = Aw @ W_R25.T
    R60 = Aw @ W_R60.T
    N = Aw.mean(axis=1)
    xt = Aw[t]
    ones = np.ones(S)
    cols = []
    cols += [Aw[t - k] for k in range(24)]                                         # own24
    win = Aw[t - 23: t + 1]
    cols += [win.mean(0), win.min(0), win.max(0), xt - Aw[t - 6], xt - Aw[t - 12], xt - Aw[t - 23]]  # recent
    cols += [Aw[t - 24], Aw[t - 48], Aw[t - 72], Aw[t - 168]]                      # samehour
    cols += [Aw[t - 47: t - 23].mean(0), Aw[t - 71: t - 47].mean(0),
             _tail_mean(Aw, t, 168), _tail_mean(Aw, t, 720)]                       # multiday
    cols += [M[t], M[t - 23: t + 1].mean(0), R25[t], R60[t], R25[t - 24], R60[t - 24]]  # neighbourhood
    cols += [N[t] * ones, (N[t] - N[t - 24]) * ones, N[t - 23: t + 1].mean() * ones,
             _tail_mean(N, t, 168) * ones]                                         # network
    cols += [np.sin(2 * np.pi * issue_hour / 24) * ones, np.cos(2 * np.pi * issue_hour / 24) * ones]  # hour_enc
    return np.column_stack(cols).astype(np.float32)


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
    every hour up to and including issue_time. issue_time: 12:00 (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations)."""
    issue_time = pd.Timestamp(issue_time)
    H = history.copy()
    H.columns = H.columns.astype(str)
    H = H.reindex(columns=IDS)                             # stations-file order
    H = H.loc[H.index <= issue_time]                       # never use anything after the issue time
    pos = H.index.get_loc(issue_time)                      # positional index of the issue time
    Aw = H.iloc[max(0, pos - MAX_WINDOW + 1): pos + 1].to_numpy(dtype=np.float64)
    if np.isnan(Aw).any():                                 # defensive: forward/backward fill any gap in the window
        Aw = pd.DataFrame(Aw).ffill().bfill().fillna(0.0).to_numpy()
    xt = Aw[-1]
    if Aw.shape[0] < 169:                                  # not enough history for the features: persistence
        pred = xt
    else:
        X = build_features_window(Aw, issue_time.hour)
        pred = np.zeros(S)
        for name, model in BUNDLE["components"].items():
            p = model.predict(X[:, BUNDLE["feature_cols"][name]])
            if BUNDLE["delta_target"][name]:
                p = p + xt                                 # delta models predict y - x_t
            p = np.clip(p, 0, None)                         # match the notebook's component-level clipping
            pred += BUNDLE["weights"][name] * p
    pred = np.clip(np.nan_to_num(pred, nan=0.0), 0, None)
    return pd.Series(pred, index=pd.Index(IDS, name="sensor_id"), name="pm25_forecast")
