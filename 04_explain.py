"""
Step 4 - Explain the final XGBoost models (RQ2, RQ3) and run the feature-group ablation (H2).

  * SHAP (TreeExplainer) on the test period: beeswarm, bar, dependence plots
  * SHAP aggregated by FEATURE GROUP (autoregressive / weather / supply / socio / policy / calendar / DisCo)
    overall, per DisCo and North vs South  -> the key evidence for "supply vs weather"
  * Permutation importance on the test period (model-agnostic cross-check)
  * Ablation: XGBoost retrained with different feature-group sets (same tuned hyper-parameters)

Run after step 3:  python 04_explain.py [--demo] [--quick]
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

import config as C
import utils as U

warnings.filterwarnings("ignore")
GROUP_LABEL = {"ar": "Autoregressive (lags)", "calendar": "Calendar", "disco": "DisCo identity",
               "weather": "Weather", "supply": "Supply-side", "socio": "Socio-economic", "policy": "Policy"}


def run_horizon(h):
    out = U.out_dir(h)
    meta = json.loads((out / "features.json").read_text())
    feats, groups = meta["features"], meta["groups"]
    f2g = {f: g for g, fs in groups.items() for f in fs}
    bp = json.loads((out / "best_params.json").read_text())["XGBoost"]["params"]
    _, _, seeds = U.budget()

    df = pd.read_pickle(U.feat_file(h))
    tr, va, te = U.split_masks(df)
    Xte = df.loc[te, feats].astype(float)
    yte = df.loc[te, C.TARGET].values
    base = df[f"y_lag{U.seasonal_lag(h)}"].values
    zte = U.to_target(yte, base[te.values])
    unit = "pct_growth" if U.GROWTH else "gwh"     # SHAP values are in the model's output units
    model = XGBRegressor()
    model.load_model(out / "xgb_final.json")

    # ---------------- SHAP ----------------
    explainer = shap.TreeExplainer(model)
    sv = explainer(Xte)
    plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title(f"SHAP summary, XGBoost, h={h}"); plt.tight_layout()
    plt.savefig(out / "fig_shap_beeswarm.png", dpi=300); plt.close()

    abs_sv = pd.DataFrame(np.abs(sv.values).astype(float), columns=feats, index=Xte.index)
    feat_imp = abs_sv.mean().sort_values(ascending=False)
    feat_imp.rename(f"mean_abs_shap_{unit}").to_csv(out / "table_shap_feature_importance.csv")

    grp = abs_sv.T.groupby(f2g).sum().T          # sum |SHAP| within each group, per observation
    grp.columns = [GROUP_LABEL[c] for c in grp.columns]
    grp_overall = grp.mean().sort_values(ascending=False)
    share = (grp_overall / grp_overall.sum() * 100).round(1)
    pd.DataFrame({f"mean_abs_shap_{unit}": grp_overall.round(4), "share_%": share}) \
        .to_csv(out / "table_shap_by_feature_group.csv")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    share.sort_values().plot.barh(ax=ax, color="#3b6ea5")
    ax.set(xlabel="Share of total mean |SHAP| (%)", title=f"Contribution by feature group, h={h}")
    fig.tight_layout(); fig.savefig(out / "fig_shap_feature_groups.png", dpi=300); plt.close(fig)

    meta_te = df.loc[te, ["disco", "zone"]]
    by_disco = grp.join(meta_te).groupby("disco")[list(grp.columns)].mean()
    by_disco_share = by_disco.div(by_disco.sum(axis=1), axis=0).mul(100).round(1)
    by_disco_share.to_csv(out / "table_shap_group_share_by_disco.csv")
    by_zone = grp.join(meta_te).groupby("zone")[list(grp.columns)].mean()
    by_zone.div(by_zone.sum(axis=1), axis=0).mul(100).round(1).to_csv(out / "table_shap_group_share_by_zone.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(by_disco_share.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(by_disco_share.shape[1]), by_disco_share.columns, rotation=35, ha="right")
    ax.set_yticks(range(by_disco_share.shape[0]), by_disco_share.index)
    for i in range(by_disco_share.shape[0]):
        for j in range(by_disco_share.shape[1]):
            v = by_disco_share.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > by_disco_share.values.max() * .6 else "black")
    fig.colorbar(im, ax=ax, label="% of mean |SHAP|")
    ax.set_title(f"Feature-group contribution by DisCo, h={h}")
    fig.tight_layout(); fig.savefig(out / "fig_shap_groups_by_disco.png", dpi=300); plt.close(fig)

    # Dependence plots for the most important weather and supply features
    for g in ("weather", "supply"):
        cands = [f for f in feat_imp.index if f2g[f] == g]
        for f in cands[:2]:
            plt.figure(); shap.plots.scatter(sv[:, f], color=sv, show=False)
            plt.tight_layout(); plt.savefig(out / f"fig_shap_dependence_{f}.png", dpi=300); plt.close()

    # ---------------- Permutation importance (test period) ----------------
    pi = permutation_importance(model, Xte, zte, scoring="neg_mean_absolute_error",
                                n_repeats=5 if U.QUICK else 30, random_state=0, n_jobs=-1)
    pd.DataFrame({"feature": feats, "group": [f2g[f] for f in feats],
                  "mae_increase_mean": pi.importances_mean, "mae_increase_sd": pi.importances_std}) \
        .sort_values("mae_increase_mean", ascending=False).round(4) \
        .to_csv(out / "table_permutation_importance.csv", index=False)

    # ---------------- Ablation ----------------
    trva = tr | va
    scale = U.mase_scales(pd.read_pickle(U.feat_file(h).parent / "panel.pkl"), C.TARGET, C.TRAIN_END)
    rows = []
    for label, gset in C.ABLATION_SETS.items():
        cols = [f for g in gset for f in groups.get(g, [])]
        for s in seeds:
            m = XGBRegressor(**bp, tree_method="hist", random_state=s, n_jobs=-1)
            m.fit(df.loc[trva, cols].astype(float), U.to_target(df.loc[trva, C.TARGET], base[trva.values]))
            p = U.from_target(m.predict(df.loc[te, cols].astype(float)), base[te.values])
            rows.append(dict(feature_set=label, seed=s,
                             **U.metrics(yte, p, df.loc[te, "disco"].map(scale))))
    ab = pd.DataFrame(rows).drop(columns="seed").groupby("feature_set", sort=False).agg(["mean", "std"]).round(3)
    ab.columns = [f"{a}_{b}" for a, b in ab.columns]
    ab.to_csv(out / "table_ablation.csv")

    print(f"\n=== h={h} ===\nSHAP share by feature group (%):\n{share.to_string()}")
    print("\nAblation (test MAE, MAPE):\n", ab[["MAE_mean", "MAE_std", "MAPE_%_mean"]].to_string())


def main():
    for h in C.HORIZONS:
        run_horizon(h)


if __name__ == "__main__":
    main()
