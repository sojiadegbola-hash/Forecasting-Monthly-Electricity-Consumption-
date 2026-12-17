"""
Step 1 - Download NASA POWER weather for every state, then aggregate to DisCo level
(population-weighted mean of the states each DisCo serves).

Run on your own computer (needs internet):   python 01_fetch_weather.py
Outputs:
    data/raw/nasa_power/<state>_monthly.json, <state>_daily.json   (cached raw responses)
    data/processed/weather_state_monthly.csv
    data/processed/weather_disco_monthly.csv                       (used by step 2)

Cite in the paper: NASA POWER Project (https://power.larc.nasa.gov), accessed <date>,
community "RE", monthly point API, and give the parameter list from config.NASA_PARAMS.
"""
import json
import time

import numpy as np
import pandas as pd
import requests

import config as C

FILL = -999.0


def _get(url, params, cache_file, retries=5):
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                data = r.json()
                cache_file.write_text(json.dumps(data))
                return data
            print(f"   HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            print(f"   request error: {e}")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {cache_file.name} after {retries} attempts")


def fetch_state(state, lat, lon):
    safe = state.replace(" ", "_")
    common = dict(latitude=lat, longitude=lon, community=C.NASA_COMMUNITY, format="JSON")

    # Monthly means
    m = _get(C.NASA_MONTHLY_URL,
             dict(common, parameters=",".join(C.NASA_PARAMS), start=C.START_YEAR, end=C.END_YEAR),
             C.NASA_CACHE / f"{safe}_monthly.json")
    rows = {}
    for p, series in m["properties"]["parameter"].items():
        for key, val in series.items():
            if key.endswith("13"):          # month "13" = annual value -> drop
                continue
            rows.setdefault(key, {})[C.NASA_PARAMS[p]] = np.nan if val == FILL else val
    monthly = pd.DataFrame.from_dict(rows, orient="index")
    monthly.index = pd.to_datetime(monthly.index, format="%Y%m")

    # Daily mean temperature -> monthly cooling degree days (CDD)
    d = _get(C.NASA_DAILY_URL,
             dict(common, parameters="T2M", start=f"{C.START_YEAR}0101", end=f"{C.END_YEAR}1231"),
             C.NASA_CACHE / f"{safe}_daily.json")
    t = pd.Series(d["properties"]["parameter"]["T2M"], dtype=float).replace(FILL, np.nan)
    t.index = pd.to_datetime(t.index, format="%Y%m%d")
    cdd = (t - C.CDD_BASE_C).clip(lower=0).resample("MS").sum(min_count=20)   # need >=20 valid days
    monthly["cdd"] = cdd.reindex(monthly.index)

    monthly["state"] = state
    return monthly.rename_axis("date").reset_index()


def main():
    frames = []
    for i, (state, (lat, lon)) in enumerate(C.STATE_COORDS.items(), 1):
        print(f"[{i:2d}/{len(C.STATE_COORDS)}] {state} ({lat}, {lon})")
        frames.append(fetch_state(state, lat, lon))
        time.sleep(1)  # be polite to the API
    states = pd.concat(frames, ignore_index=True)
    states.to_csv(C.PROCESSED / "weather_state_monthly.csv", index=False)

    # Population-weighted DisCo aggregation
    wcols = C.WEATHER_COLS
    out = []
    for disco, st_list in C.DISCO_STATES.items():
        sub = states[states.state.isin(st_list)].copy()
        sub["w"] = sub.state.map(C.STATE_POP_M)
        agg = sub.groupby("date").apply(
            lambda g: pd.Series({c: np.average(g[c].dropna(), weights=g.loc[g[c].notna(), "w"])
                                 if g[c].notna().any() else np.nan for c in wcols}),
            include_groups=False)
        agg["disco"] = disco
        out.append(agg.reset_index())
    disco_w = pd.concat(out, ignore_index=True)
    disco_w.to_csv(C.PROCESSED / "weather_disco_monthly.csv", index=False)

    miss = disco_w[wcols].isna().mean().round(3)
    print("\nSaved data/processed/weather_disco_monthly.csv", disco_w.shape)
    print("Share of missing values per variable (recent months may lag NASA's release):\n", miss)


if __name__ == "__main__":
    main()
