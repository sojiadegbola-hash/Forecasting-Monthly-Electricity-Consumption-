"""
Step 3 - Tune, train and evaluate XGBoost against baselines with time-ordered validation.

For every horizon h in config.HORIZONS:
  1. Hyper-parameters tuned with Optuna on expanding-window, date-based folds INSIDE the training period.
  2. Each model is fitted on train only -> validation scores (and conformal calibration for XGBoost).
  3. Each model is refitted on train+validation, then scored ONCE on the untouched test period,
     repeated over several random seeds for stochastic models (mean +/- SD reported).
  4. Statistical comparison: Diebold-Mariano (XGBoost vs each model) and Friedman + Nemenyi across DisCos.
  5. Split-conformal 90 % prediction intervals for XGBoost, with empirical coverage.

Baselines: persistence, seasonal naive, SARIMA (per DisCo), Ridge, SVR, Random Forest, LightGBM, CatBoost.
(LSTM/GRU are optional extensions; add them as another entry in MODELS if you need a deep-learning baseline.)

Run:  python 03_train_evaluate.py [--demo] [--quick]
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import scikit_posthocs as sp
from lightgbm import LGBMRegressor
from scipy.stats import friedmanchisquare
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

import config as C
import utils as U

try:                                   # CatBoost is optional: it has no ready-made build for some Python versions
    from catboost import CatBoostRegressor
    HAVE_CATBOOST = True
except ImportError:
    HAVE_CATBOOST = False
    print("NOTE: catboost not installed -> CatBoost baseline skipped. "
          "Install it (Python 3.12 recommended) before the final paper run.")

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------------------------
# Model zoo: search space + constructor.  Imputation/scaling live INSIDE pipelines (fit on train only).
# ----------------------------------------------------------------------------------------------
def _space(name, t):
    if name == "XGBoost":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 8),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 20, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    gamma=t.suggest_float("gamma", 0, 5))
    if name == "LightGBM":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=t.suggest_int("num_leaves", 7, 63),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 50),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True))
    if name == "CatBoost":
        return dict(iterations=t.suggest_int("iterations", 300, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    depth=t.suggest_int("depth", 3, 8),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 10, log=True))
    if name == "RandomForest":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 800, step=100),
                    max_depth=t.suggest_int("max_depth", 3, 20),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
                    max_features=t.suggest_float("max_features", 0.3, 1.0))
    if name == "SVR":
        return dict(C=t.suggest_float("C", 0.1, 1000, log=True),
                    epsilon=t.suggest_float("epsilon", 0.01, 1.0, log=True),
                    gamma=t.suggest_float("gamma", 1e-4, 1.0, log=True))
    if name == "Ridge":
        return dict(alpha=t.suggest_float("alpha", 1e-3, 1e3, log=True))
    raise ValueError(name)


def make_model(name, p, seed=0):
    if name == "XGBoost":
        return XGBRegressor(**p, tree_method="hist", random_state=seed, n_jobs=-1)
    if name == "LightGBM":
        return LGBMRegressor(**p, subsample_freq=1, random_state=seed, n_jobs=-1, verbose=-1)
    if name == "CatBoost":
        return CatBoostRegressor(**p, random_seed=seed, verbose=0, thread_count=-1, allow_writing_files=False)
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(**p, random_state=seed, n_jobs=-1))
    if name == "SVR":
        return TransformedTargetRegressor(
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(**p)),
            transformer=StandardScaler())
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(**p))
    raise ValueError(name)


ML_MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "SVR", "Ridge"]
if not HAVE_CATBOOST:
    ML_MODELS.remove("CatBoost")
STOCHASTIC = {"XGBoost", "LightGBM", "CatBoost", "RandomForest"}


def tune(name, X, y, dates, n_trials, base):
    """y is in GWh; models are fitted on U.to_target(y, base) and scored on RMSE in GWh."""
    folds = U.expanding_folds(dates)
    z = U.to_target(y, base)

    def objective(trial):
        p = _space(name, trial)
        rmses = []
        for tr, va in folds:
            m = make_model(name, p, seed=0).fit(X[tr], z[tr])
            pred = U.from_target(m.predict(X[va]), base[va])
            rmses.append(np.sqrt(np.mean((y[va] - pred) ** 2)))
        return float(np.mean(rmses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


# ----------------------------------------------------------------------------------------------
# SARIMA per DisCo: parameters estimated on train+val, then h-step forecasts from each test origin
# using only data observed up to that origin (no re-estimation, no look-ahead).
# ----------------------------------------------------------------------------------------------
def sarima_forecasts(panel, test_df, h, order=(1, 1, 1), seasonal=(0, 1, 1, 12)):
    preds = pd.Series(index=test_df.index, dtype=float)
    for disco, idx in test_df.groupby("disco").groups.items():
        s = panel.loc[panel.disco == disco].set_index("date")[C.TARGET].asfreq("MS")
        fit = SARIMAX(s[: pd.Timestamp(C.VAL_END)], order=order, seasonal_order=seasonal,
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        for i in idx:
            origin = test_df.at[i, "date"] - pd.DateOffset(months=h)
            res = fit.apply(s[:origin])
            preds[i] = res.forecast(h).iloc[-1]
    return preds.values


# ----------------------------------------------------------------------------------------------
def run_horizon(h):
    out = U.out_dir(h)
    n_xgb, n_other, seeds = U.budget()
    df = pd.read_pickle(U.feat_file(h))
    groups = json.loads(U.feat_file(h).with_suffix(".groups.json").read_text())
    feats = [c for g in groups.values() for c in g]
    panel = pd.read_pickle(U.feat_file(h).parent / "panel.pkl")
    scale = U.mase_scales(panel, C.TARGET, C.TRAIN_END)

    tr, va, te = U.split_masks(df)
    trva = tr | va
    X = df[feats].astype(float).values
    y = df[C.TARGET].values
    base = df[f"y_lag{U.seasonal_lag(h)}"].values      # used only in --growth mode
    z = U.to_target(y, base)
    test = df.loc[te, ["date", "disco", "zone", C.TARGET]].copy()
    val = df.loc[va, ["date", "disco", C.TARGET]].copy()
    print(f"\n=== h={h} ({'growth' if U.GROWTH else 'level'} target): train {tr.sum()}  val {va.sum()}  test {te.sum()} rows ===")

    best_params, val_rows, seed_rows = {}, [], []

    # Naive baselines
    seasonal = 12 * int(np.ceil(h / 12))
    naive = [("Seasonal naive", f"y_lag{seasonal}")]
    if h != seasonal:                       # at h=12 persistence == seasonal naive
        naive.insert(0, ("Persistence", f"y_lag{h}"))
    for name, col in naive:
        test[name] = df.loc[te, col].values
        val[name] = df.loc[va, col].values
        seed_rows.append(dict(model=name, seed=0,
                              **U.metrics(test[C.TARGET], test[name], test.disco.map(scale))))

    # SARIMA
    print("  SARIMA ...")
    test["SARIMA"] = sarima_forecasts(panel, test, h)
    seed_rows.append(dict(model="SARIMA", seed=0,
                          **U.metrics(test[C.TARGET], test["SARIMA"], test.disco.map(scale))))

    # ML models
    for name in ML_MODELS:
        print(f"  {name}: tuning ...", end=" ", flush=True)
        bp, cv = tune(name, X[tr], y[tr], df.loc[tr, "date"].values, n_xgb if name == "XGBoost" else n_other,
                     base[tr])
        best_params[name] = dict(params=bp, cv_rmse=cv)
        m_tr = make_model(name, bp, seed=seeds[0]).fit(X[tr], z[tr])
        val[name] = U.from_target(m_tr.predict(X[va]), base[va])
        if name == "XGBoost":
            m_tr.save_model(out / "xgb_train_only.json")
        preds = []
        for s in (seeds if name in STOCHASTIC else seeds[:1]):
            m = make_model(name, bp, seed=s).fit(X[trva], z[trva])
            p = U.from_target(m.predict(X[te]), base[te])
            preds.append(p)
            seed_rows.append(dict(model=name, seed=s,
                                  **U.metrics(test[C.TARGET], p, test.disco.map(scale))))
            if name == "XGBoost" and s == seeds[0]:
                m.save_model(out / "xgb_final.json")
        test[name] = np.mean(preds, axis=0)
        print(f"CV RMSE={cv:.2f}  test MAE={U.metrics(test[C.TARGET], test[name])['MAE']:.2f}")

    models = [n for n, _ in naive] + ["SARIMA"] + ML_MODELS
    U.save_json(best_params, out / "best_params.json")
    U.save_json(dict(features=feats, groups=groups), out / "features.json")

    # ---------------- Tables ----------------
    sr = pd.DataFrame(seed_rows)
    overall = sr.groupby("model").agg(["mean", "std"]).drop(columns="seed")
    overall.columns = [f"{a}_{b}" for a, b in overall.columns]
    overall = overall.loc[models].round(3)
    overall.to_csv(out / "table_test_metrics_overall.csv")

    val_tab = pd.DataFrame({m: U.metrics(val[C.TARGET], val[m]) for m in models if m != "SARIMA"}).T.round(3)
    val_tab.to_csv(out / "table_validation_metrics.csv")

    by_disco = pd.concat({m: test.groupby("disco").apply(
        lambda g: pd.Series(U.metrics(g[C.TARGET], g[m], scale[g.name])), include_groups=False)
        for m in models}, names=["model"]).round(3)
    by_disco.to_csv(out / "table_test_metrics_by_disco.csv")
    test.to_csv(out / "predictions_test.csv", index=False)

    # ---------------- Diebold-Mariano: XGBoost vs each model ----------------
    # Loss differential averaged across DisCos at each date (handles the panel structure),
    # plus per-DisCo tests summarised as counts.
    dm_rows = []
    e = {m: test[C.TARGET] - test[m] for m in models}
    for m in models:
        if m == "XGBoost":
            continue
        d = pd.DataFrame({"date": test.date, "a": e["XGBoost"] ** 2, "b": e[m] ** 2}).groupby("date").mean()
        stat, p = U.dm_test(np.sqrt(d.a), np.sqrt(d.b), h=h)
        per = [U.dm_test(e["XGBoost"][test.disco == k], e[m][test.disco == k], h=h) for k in test.disco.unique()]
        dm_rows.append(dict(comparison=f"XGBoost vs {m}", DM_stat=stat, p_value=p,
                            discos_xgb_sig_better=sum(1 for s_, p_ in per if p_ < .05 and s_ < 0),
                            discos_xgb_sig_worse=sum(1 for s_, p_ in per if p_ < .05 and s_ > 0)))
    pd.DataFrame(dm_rows).round(4).to_csv(out / "table_diebold_mariano.csv", index=False)

    # ---------------- Friedman + Nemenyi on per-DisCo MAE ----------------
    mae = by_disco["MAE"].unstack("model")[models]
    fstat, fp = friedmanchisquare(*[mae[m] for m in models])
    ranks = mae.rank(axis=1).mean().sort_values()
    nem = sp.posthoc_nemenyi_friedman(mae.values)
    nem.index = nem.columns = models
    nem.round(4).to_csv(out / "table_nemenyi_pvalues.csv")
    pd.DataFrame({"mean_rank": ranks}).assign(friedman_chi2=fstat, friedman_p=fp).round(4) \
        .to_csv(out / "table_friedman_ranks.csv")
    fig, ax = plt.subplots(figsize=(8, 2.6))
    sp.critical_difference_diagram(ranks, nem, ax=ax)
    ax.set_title(f"Critical-difference diagram (MAE ranks across DisCos), h={h}")
    fig.tight_layout(); fig.savefig(out / "fig_critical_difference.png", dpi=300); plt.close(fig)

    # ---------------- Split-conformal intervals for XGBoost ----------------
    resid = np.abs(val[C.TARGET] - val["XGBoost"]).values
    n = len(resid)
    q = np.quantile(resid, min(1.0, np.ceil((n + 1) * (1 - C.CONFORMAL_ALPHA)) / n))
    test["xgb_lo"], test["xgb_hi"] = test["XGBoost"] - q, test["XGBoost"] + q
    cov = np.mean((test[C.TARGET] >= test.xgb_lo) & (test[C.TARGET] <= test.xgb_hi))
    U.save_json(dict(nominal=1 - C.CONFORMAL_ALPHA, empirical_coverage=cov, half_width_gwh=q),
                out / "conformal_xgb.json")
    test.to_csv(out / "predictions_test.csv", index=False)

    # ---------------- Figures ----------------
    fig, ax = plt.subplots(figsize=(5, 5))
    for z, mk in (("North", "o"), ("South", "s")):
        s_ = test[test.zone == z]
        ax.scatter(s_[C.TARGET], s_["XGBoost"], s=14, alpha=.7, marker=mk, label=z)
    lim = [test[[C.TARGET, "XGBoost"]].min().min() * .95, test[[C.TARGET, "XGBoost"]].max().max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    r = overall.loc["XGBoost"]
    ax.set(xlim=lim, ylim=lim, xlabel="Actual (GWh/month)", ylabel="Predicted (GWh/month)",
           title=f"XGBoost, test period, h={h}\nR² = {r.R2_mean:.3f}, MAPE = {r['MAPE_%_mean']:.1f}%")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "fig_actual_vs_predicted.png", dpi=300); plt.close(fig)

    discos = test.disco.unique()
    fig, axes = plt.subplots(len(discos), 1, figsize=(8, 1.9 * len(discos)), sharex=True)
    for ax, k in zip(np.atleast_1d(axes), discos):
        s_ = test[test.disco == k].sort_values("date")
        ax.fill_between(s_.date, s_.xgb_lo, s_.xgb_hi, alpha=.25, label="90% PI")
        ax.plot(s_.date, s_[C.TARGET], "k-o", ms=3, lw=1, label="Actual")
        ax.plot(s_.date, s_["XGBoost"], "-", lw=1.4, label="XGBoost")
        ax.plot(s_.date, s_["Seasonal naive"], ":", lw=1, label="Seasonal naive")
        ax.set_ylabel("GWh"); ax.set_title(k, fontsize=9, loc="left")
    np.atleast_1d(axes)[0].legend(ncol=4, fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig_test_timeseries_by_disco.png", dpi=200); plt.close(fig)

    print(overall[["MAE_mean", "RMSE_mean", "MAPE_%_mean", "MASE_mean", "R2_mean"]].to_string())
    print(f"  Conformal 90% PI coverage: {cov:.3f} (half-width {q:.2f} GWh)")


def main():
    for h in C.HORIZONS:
        run_horizon(h)


if __name__ == "__main__":
    main()
