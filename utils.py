"""Shared helpers: data paths, splits, metrics, statistical tests."""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

import config as C


# ----------------------------------------------------------------------------------------------
# Run mode
# ----------------------------------------------------------------------------------------------
DEMO = "--demo" in sys.argv
QUICK = "--quick" in sys.argv     # tiny budgets, for checking the code runs
# --growth: ML models learn 100*log(y_t / y_{t-s}) (about % growth; the x100 keeps XGBoost's
# gamma/min_child_weight search ranges meaningful), s = 12*ceil(h/12) (the seasonal lag, known at the
# forecast origin), and forecasts are converted back to GWh. Results go to outputs/results_growth.
GROWTH = "--growth" in sys.argv or getattr(C, "TARGET_MODE", "level") == "growth"


def seasonal_lag(h):
    return 12 * int(np.ceil(h / 12))


def to_target(y, base):
    """Level -> training target (identity in level mode)."""
    return 100 * np.log(np.asarray(y, float) / np.asarray(base, float)) if GROWTH else np.asarray(y, float)


def from_target(z, base):
    """Model output -> GWh."""
    return np.asarray(base, float) * np.exp(np.asarray(z, float) / 100) if GROWTH else np.asarray(z, float)


def input_dir():
    return C.DATA / "demo" if DEMO else C.INPUT


def weather_file():
    return (C.DATA / "demo" if DEMO else C.PROCESSED) / "weather_disco_monthly.csv"


def out_dir(h=None):
    base = C.OUTPUTS / (("DEMO_NOT_FOR_PUBLICATION" if DEMO else "results") + ("_growth" if GROWTH else ""))
    p = base / f"h{h}" if h is not None else base
    p.mkdir(parents=True, exist_ok=True)
    return p


def feat_file(h):
    return (C.PROCESSED / ("demo" if DEMO else "real")) / f"features_h{h}.pkl"


def budget():
    """(optuna trials for XGBoost, trials for other models, seeds)"""
    if QUICK:
        return 6, 3, C.SEEDS[:2]
    return C.N_OPTUNA_TRIALS, max(10, C.N_OPTUNA_TRIALS // 3), C.SEEDS


# ----------------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------------
def split_masks(df):
    d = df["date"]
    tr = d <= pd.Timestamp(C.TRAIN_END)
    va = (d > pd.Timestamp(C.TRAIN_END)) & (d <= pd.Timestamp(C.VAL_END))
    te = (d > pd.Timestamp(C.VAL_END)) & (d <= pd.Timestamp(C.TEST_END))
    return tr, va, te


def expanding_folds(dates, n_folds=C.N_CV_FOLDS, block=12):
    """Date-based expanding-window folds inside the training period (panel-safe: splits by month,
    never by row). Each fold validates on one 12-month block and trains on everything before it."""
    u = np.sort(pd.Series(dates).unique())
    folds = []
    for k in range(n_folds, 0, -1):
        v_start, v_end = len(u) - k * block, len(u) - (k - 1) * block
        if v_start < 24:          # need at least 2 years of training data
            continue
        tr_dates, va_dates = u[:v_start], u[v_start:v_end]
        folds.append((np.isin(dates, tr_dates), np.isin(dates, va_dates)))
    return folds


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def metrics(y, p, mase_scale=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    out = {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MAPE_%": 100 * np.mean(np.abs(e) / np.abs(y)),
        "sMAPE_%": 100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p))),
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
    }
    if mase_scale is not None:
        out["MASE"] = np.mean(np.abs(e) / np.asarray(mase_scale, float))
    return out


def mase_scales(panel, target, train_end):
    """Per-DisCo in-sample MAE of the seasonal-naive (lag-12) forecast over the training period."""
    p = panel[panel.date <= pd.Timestamp(train_end)].sort_values("date")
    return p.groupby("disco")[target].apply(lambda s: np.nanmean(np.abs(s.diff(12)))).to_dict()


# ----------------------------------------------------------------------------------------------
# Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction
# ----------------------------------------------------------------------------------------------
def dm_test(e1, e2, h=1, power=2):
    """H0: equal accuracy. Negative statistic => model 1 more accurate. Returns (stat, p_two_sided)."""
    d = np.abs(np.asarray(e1)) ** power - np.abs(np.asarray(e2)) ** power
    T = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:T - k] - d_bar)) / T for k in range(h)]
    # Bartlett (Newey-West) weights keep the long-run variance positive when h is large relative to T
    var_d = (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / T
    if var_d <= 0:  # last resort: no autocorrelation correction
        var_d = gamma[0] / T
    if var_d <= 0:
        return np.nan, np.nan
    dm = d_bar / np.sqrt(var_d)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=T - 1)
    return stat, p


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
