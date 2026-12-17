"""
!!!  DEMO DATA FOR SOFTWARE TESTING ONLY  -  NEVER USE IN THE PAPER  !!!

Generates fake but plausibly-shaped inputs so that steps 2-4 can be run end to end before the
real NERC / NASA data are collected (e.g. on a machine without internet).

Run:  python make_demo_data.py      then   python run_all.py --demo
Writes to data/demo/ only; real runs read data/input/ and data/processed/.
"""
import numpy as np
import pandas as pd

import config as C

DEMO = C.DATA / "demo"
DEMO.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

months = pd.date_range(f"{C.START_YEAR}-01-01", f"{C.END_YEAR}-12-01", freq="MS")
n = len(months)
t = np.arange(n)
mon = np.asarray(months.month)

# National supply series (drives all DisCos -> supply-constrained system)
gen = 2900 + 6 * t + 250 * np.sin(2 * np.pi * (mon - 2) / 12) + rng.normal(0, 120, n)
collapses = rng.poisson(0.8, n)
gen -= 90 * collapses
nat = pd.DataFrame({
    "year": months.year, "month": months.month,
    "grid_generation_gwh": gen.round(1),
    "grid_sent_out_gwh": (gen * 0.985).round(1),
    "available_capacity_mw": (gen / 0.73 + rng.normal(0, 80, n)).round(0),
    "grid_collapses": collapses,
    "cpi": (100 * np.exp(0.012 * t)).round(2),
    "exchange_rate_ngn_usd": np.where(months < "2023-06-01", 200 + 2.2 * t, 750 + 9 * (t - 101)).round(1),
    "covid": ((months >= "2020-03-01") & (months <= "2020-12-01")).astype(int),
    "band_a_tariff": (months >= "2024-04-01").astype(int),
    "myto_review": 0,
    "source": "DEMO",
})

share = {"Abuja": .12, "Benin": .09, "Eko": .11, "Ikeja": .13, "Enugu": .08, "Ibadan": .12,
         "Jos": .05, "Kaduna": .07, "Kano": .07, "Port Harcourt": .08, "Yola": .03}
energy, cust, weather = [], [], []
for disco, s in share.items():
    north = C.DISCO_ZONE[disco] == "North"
    base_t = 30 if north else 27
    temp = base_t + (3.5 if north else 1.5) * np.sin(2 * np.pi * (mon - 2) / 12) + rng.normal(0, .5, n)
    rh = (45 if north else 78) - (20 if north else 6) * np.cos(2 * np.pi * (mon - 8) / 12) + rng.normal(0, 3, n)
    cdd = np.clip(temp - C.CDD_BASE_C, 0, None) * 30
    weather.append(pd.DataFrame({
        "date": months, "disco": disco, "temp_mean_c": temp.round(2), "temp_max_c": (temp + 6).round(2),
        "temp_min_c": (temp - 6).round(2), "rel_humidity_pct": rh.round(1),
        "precip_mm_day": np.clip(rh / 12 + rng.normal(0, 1, n), 0, None).round(2),
        "wind_speed_ms": (2.5 + rng.normal(0, .4, n)).round(2),
        "solar_kwh_m2_day": (5.5 - rh / 60 + rng.normal(0, .2, n)).round(2), "cdd": cdd.round(1)}))
    off = s * gen * 0.82 * (1 + 0.004 * (cdd - cdd.mean())) * (1 - 0.08 * nat.covid) + rng.normal(0, 6, n)
    energy.append(pd.DataFrame({"disco": disco, "year": months.year, "month": months.month,
                                "energy_offtake_gwh": off.round(2),
                                "energy_billed_gwh": (off * rng.uniform(.75, .9, n)).round(2),
                                "source": "DEMO", "table_or_page": ""}))
    reg = (s * 9e6 * (1 + 0.005 * t)).astype(int)
    cust.append(pd.DataFrame({"disco": disco, "year": months.year, "month": months.month,
                              "registered_customers": reg,
                              "metered_customers": (reg * np.clip(.3 + .004 * t, 0, .8)).astype(int),
                              "source": "DEMO"}))

pd.concat(energy).to_csv(DEMO / "disco_energy.csv", index=False)
pd.concat(cust).to_csv(DEMO / "disco_customers.csv", index=False)
nat.to_csv(DEMO / "national_monthly.csv", index=False)
pd.concat(weather).to_csv(DEMO / "weather_disco_monthly.csv", index=False)
print("DEMO data written to", DEMO, "- for testing the code only.")
