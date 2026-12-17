"""
Step 2 - Merge energy, weather, supply, socio-economic and policy data into a DisCo x month panel,
then build a leakage-safe feature matrix for each forecast horizon h (direct strategy).

Leakage rules (state these in the Methodology section):
  * target month = t, forecast origin = t - h
  * autoregressive features use only y at t-h or earlier
  * supply and socio-economic variables are lagged by h (unknown at the origin otherwise)
  * calendar and policy dummies are known in advance -> used at t
  * weather at t is used under the ex-post (perfect weather forecast) assumption when
    config.WEATHER_KNOWN_AHEAD is True; set it False for strict ex-ante forecasts

Run:  python 02_build_features.py [--demo]
"""
import numpy as np
import pandas as pd

import config as C
import utils as U


def load_panel():
    src = U.input_dir()
    energy = pd.read_csv(src / "disco_energy.csv")
    cust = pd.read_csv(src / "disco_customers.csv")
    nat = pd.read_csv(src / "national_monthly.csv")
    weather = pd.read_csv(U.weather_file(), parse_dates=["date"])

    for df in (energy, cust, nat):
        df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))

    # Complete DisCo x month grid, so that lags are CALENDAR lags even when months are missing
    grid = pd.MultiIndex.from_product(
        [sorted(C.DISCO_STATES), pd.date_range(f"{C.START_YEAR}-01-01", f"{C.END_YEAR}-12-01", freq="MS")],
        names=["disco", "date"]).to_frame(index=False)
    energy = grid.merge(energy.drop(columns=["year", "month", "source", "table_or_page"], errors="ignore"),
                        on=["disco", "date"], how="left")

    panel = (energy
             .merge(cust.drop(columns=["year", "month", "source"], errors="ignore"), on=["disco", "date"], how="left")
             .merge(nat.drop(columns=["year", "month", "source"], errors="ignore"), on="date", how="left")
             .merge(weather, on=["disco", "date"], how="left")
             .sort_values(["disco", "date"]).reset_index(drop=True))

    num = [c for c in panel.columns if c not in ("disco", "date")]
    panel[num] = panel[num].apply(pd.to_numeric, errors="coerce")

    # Customer counts are published at quarter ends: interpolate linearly between them (per DisCo),
    # and carry the last value forward / first value back by at most 2 months.
    for c in ("registered_customers", "metered_customers"):
        if c in panel:
            panel[c] = panel.groupby("disco")[c].transform(
                lambda s: s.interpolate(limit_area="inside").ffill(limit=2).bfill(limit=2))

    # National supply indicator: total energy delivered to all DisCos in the month (needs all 11 DisCos)
    n_disco = len(C.DISCO_STATES)
    panel["national_offtake_gwh"] = panel.groupby("date")["energy_offtake_gwh"].transform(
        lambda s: s.sum() if s.notna().sum() == n_disco else np.nan) if "energy_offtake_gwh" in panel else np.nan

    if {"metered_customers", "registered_customers"} <= set(panel.columns):
        panel["metering_rate"] = panel.metered_customers / panel.registered_customers

    # Variables listed in config but absent or completely empty are dropped with a note
    for c in C.WEATHER_COLS + C.SUPPLY_COLS + C.SOCIO_COLS + C.POLICY_COLS:
        if c not in panel or panel[c].isna().all():
            print(f"NOTE: '{c}' has no data -> not used")
            panel[c] = np.nan
    panel["zone"] = panel.disco.map(C.DISCO_ZONE)
    m = panel.date.dt.month
    panel["month_sin"] = np.sin(2 * np.pi * m / 12)
    panel["month_cos"] = np.cos(2 * np.pi * m / 12)
    panel["year_idx"] = panel.date.dt.year - C.START_YEAR
    return panel


def build_for_horizon(panel, h):
    y = C.TARGET
    g = panel.groupby("disco", group_keys=False)
    X = panel[["disco", "zone", "date", y]].copy()
    groups = {"ar": [], "calendar": list(C.CALENDAR_COLS), "disco": [], "weather": [],
              "supply": [], "socio": [], "policy": []}

    # Autoregressive features (origin = t-h)
    seasonal = 12 * int(np.ceil(h / 12))
    for k in sorted({h, h + 1, h + 2, seasonal}):
        X[f"y_lag{k}"] = g[y].shift(k)
        groups["ar"].append(f"y_lag{k}")
    for w in (3, 12):
        X[f"y_roll{w}_mean"] = g[y].transform(lambda s: s.shift(h).rolling(w, min_periods=w).mean())
        groups["ar"].append(f"y_roll{w}_mean")
    X[f"y_yoy_growth"] = X[f"y_lag{h}"] / g[y].shift(h + 12) - 1
    groups["ar"].append("y_yoy_growth")

    # Known-ahead features at t
    for c in C.CALENDAR_COLS + C.POLICY_COLS:
        X[c] = panel[c]
    groups["policy"] = list(C.POLICY_COLS)

    # Weather
    for c in C.WEATHER_COLS:
        X[c if C.WEATHER_KNOWN_AHEAD else f"{c}_lag{h}"] = panel[c] if C.WEATHER_KNOWN_AHEAD else g[c].shift(h)
    groups["weather"] = [c if C.WEATHER_KNOWN_AHEAD else f"{c}_lag{h}" for c in C.WEATHER_COLS]

    # Supply and socio-economic: lagged by h
    for grp, cols in (("supply", C.SUPPLY_COLS), ("socio", C.SOCIO_COLS)):
        for c in cols:
            X[f"{c}_lag{h}"] = g[c].shift(h)
            groups[grp].append(f"{c}_lag{h}")

    # DisCo one-hot (same encoding for every model)
    d = pd.get_dummies(panel.disco, prefix="disco", dtype=float)
    X = pd.concat([X, d], axis=1)
    groups["disco"] = list(d.columns)

    X = X[X[y].notna() & X[f"y_lag{seasonal}"].notna()].reset_index(drop=True)
    # Drop features that are empty, or missing for > 50 % of the validation + test period (a variable the
    # model learns in training but never sees afterwards would distort the forecasts)
    later = X.date > pd.Timestamp(C.TRAIN_END)
    feat_cols = [c for g in groups.values() for c in g if c in X]
    empty = [c for c in feat_cols if X[c].isna().all() or (later.any() and X.loc[later, c].isna().mean() > 0.5)]
    for c in empty:
        if not X[c].isna().all():
            print(f"NOTE: h={h}: '{c}' missing for most of 2023+ -> dropped")
    if empty:
        X = X.drop(columns=empty)
        groups = {g: [c for c in cols if c not in empty] for g, cols in groups.items()}
    return X, groups


def main():
    panel = load_panel()
    out = U.feat_file(1).parent
    out.mkdir(parents=True, exist_ok=True)
    panel.to_pickle(out / "panel.pkl")

    # Descriptive statistics table for the paper (Table: descriptive statistics)
    desc_cols = [C.TARGET] + C.WEATHER_COLS + C.SUPPLY_COLS + C.SOCIO_COLS
    desc = panel[desc_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)
    desc.to_csv(U.out_dir() / "table_descriptive_statistics.csv")
    by_disco = panel.groupby("disco")[C.TARGET].describe().round(2)
    by_disco.to_csv(U.out_dir() / "table_target_by_disco.csv")
    print("Missing share per column:\n", panel[desc_cols].isna().mean().round(3).to_string())

    for h in C.HORIZONS:
        X, groups = build_for_horizon(panel, h)
        X.to_pickle(U.feat_file(h))
        U.save_json(groups, U.feat_file(h).with_suffix(".groups.json"))
        print(f"h={h:2d}: {X.shape[0]} rows, {sum(len(v) for v in groups.values())} features "
              f"({X.date.min():%Y-%m} .. {X.date.max():%Y-%m})")


if __name__ == "__main__":
    main()
