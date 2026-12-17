"""
Central configuration for the Nigerian DisCo electricity-consumption forecasting study.

Edit THIS file (not the scripts) to change study period, splits, horizons, feature groups, etc.
"""
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
NASA_CACHE = RAW / "nasa_power"
INPUT = DATA / "input"            # <- YOU put the NERC / NBS / CBN CSVs here (see data/templates)
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
for _p in (NASA_CACHE, INPUT, PROCESSED, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------------
# Study period and time-ordered splits  (inclusive month boundaries, "YYYY-MM")
# ----------------------------------------------------------------------------------------------
START_YEAR, END_YEAR = 2018, 2026          # NERC monthly DisCo tables start in January 2018
TRAIN_END = "2023-12"                       # train:      start  .. 2023-12
VAL_END = "2024-12"                         # validation: 2024-01 .. 2024-12  (conformal calibration, model checks)
TEST_END = "2026-06"                        # test:       2025-01 .. 2026-06  (touched ONCE, at the end)

HORIZONS = [1, 3, 12]                       # forecast horizons in months (direct strategy: one model per horizon)
SEEDS = [11, 22, 33, 44, 55]                # repeated runs for stochastic models -> report mean +/- SD
N_OPTUNA_TRIALS = 150                        # XGBoost tuning budget (raise to 150-200 for the final paper run)
N_CV_FOLDS = 4                              # expanding-window folds inside the training period
CONFORMAL_ALPHA = 0.10                      # 90 % prediction intervals
CDD_BASE_C = 24.0                           # cooling-degree-day base temperature (test 22 / 26 as sensitivity)

# Target: choose ONE and keep it for the whole paper
TARGET = "energy_offtake_gwh"               # or "energy_billed_gwh"

# ----------------------------------------------------------------------------------------------
# DisCo franchise areas -> states.  (Aba Power excluded: series too short, grid-integrated 2024.)
# Some DisCos also serve parts of neighbouring states; the main states are used here.
# Verify against the current NERC franchise map and cite it in the paper.
# ----------------------------------------------------------------------------------------------
DISCO_STATES = {
    "Abuja":         ["FCT", "Niger", "Kogi", "Nasarawa"],
    "Benin":         ["Edo", "Delta", "Ondo", "Ekiti"],
    "Eko":           ["Lagos_Eko"],
    "Ikeja":         ["Lagos_Ikeja"],
    "Enugu":         ["Enugu", "Anambra", "Imo", "Abia", "Ebonyi"],
    "Ibadan":        ["Oyo", "Ogun", "Osun", "Kwara"],
    "Jos":           ["Plateau", "Bauchi", "Benue", "Gombe"],
    "Kaduna":        ["Kaduna", "Kebbi", "Sokoto", "Zamfara"],
    "Kano":          ["Kano", "Jigawa", "Katsina"],
    "Port Harcourt": ["Rivers", "Bayelsa", "Cross River", "Akwa Ibom"],
    "Yola":          ["Adamawa", "Borno", "Taraba", "Yobe"],
}

# Geographic zone for the north/south SHAP comparison (RQ3)
DISCO_ZONE = {
    "Abuja": "North", "Jos": "North", "Kaduna": "North", "Kano": "North", "Yola": "North",
    "Benin": "South", "Eko": "South", "Ikeja": "South", "Enugu": "South", "Ibadan": "South",
    "Port Harcourt": "South",
}

# State capital coordinates (lat, lon) used as the weather sampling point for each state.
# NASA POWER meteorology is on a ~0.5 x 0.625 degree grid, so Eko and Ikeja share almost the same cell.
STATE_COORDS = {
    "FCT": (9.0765, 7.3986), "Niger": (9.6139, 6.5569), "Kogi": (7.8023, 6.7333), "Nasarawa": (8.4939, 8.5153),
    "Edo": (6.3350, 5.6037), "Delta": (6.1980, 6.7319), "Ondo": (7.2571, 5.2058), "Ekiti": (7.6211, 5.2215),
    "Lagos_Eko": (6.4550, 3.3941), "Lagos_Ikeja": (6.6018, 3.3515),
    "Enugu": (6.4584, 7.5464), "Anambra": (6.2104, 7.0741), "Imo": (5.4836, 7.0333), "Abia": (5.5250, 7.4944),
    "Ebonyi": (6.3249, 8.1137),
    "Oyo": (7.3775, 3.9470), "Ogun": (7.1475, 3.3619), "Osun": (7.7827, 4.5418), "Kwara": (8.4966, 4.5421),
    "Plateau": (9.8965, 8.8583), "Bauchi": (10.3158, 9.8442), "Benue": (7.7322, 8.5391), "Gombe": (10.2897, 11.1673),
    "Kaduna": (10.5105, 7.4165), "Kebbi": (12.4539, 4.1975), "Sokoto": (13.0059, 5.2476), "Zamfara": (12.1628, 6.6614),
    "Kano": (12.0022, 8.5920), "Jigawa": (11.7562, 9.3388), "Katsina": (12.9908, 7.6018),
    "Rivers": (4.8156, 7.0498), "Bayelsa": (4.9267, 6.2676), "Cross River": (4.9757, 8.3417),
    "Akwa Ibom": (5.0377, 7.9128),
    "Adamawa": (9.2035, 12.4954), "Borno": (11.8311, 13.1510), "Taraba": (8.8937, 11.3596), "Yobe": (11.7470, 11.9608),
}

# Population weights (millions): projected mid-2022 state populations (midpoint of the 2018-2026 study period)
# Source: NBS / National Population Commission state population projections based on the 2006 census,
#         P(t) = P(2006) * exp(r * (t - 2006)) with the official state growth rates r (reproduces NBS figures exactly).
# Only relative sizes within a DisCo matter. Lagos is split equally between Eko and Ikeja (each is a
# single-state DisCo, so its weight has no effect). Note: FCT's official growth rate is 9.3 %/yr.
STATE_POP_M = {
    "FCT": 6.23, "Niger": 6.81, "Kogi": 5.36, "Nasarawa": 3.02, "Edo": 4.98,
    "Delta": 6.86, "Ondo": 5.59, "Ekiti": 3.94, "Lagos_Eko": 7.61, "Lagos_Ikeja": 7.61,
    "Enugu": 5.28, "Anambra": 6.54, "Imo": 6.55, "Abia": 4.38, "Ebonyi": 3.41,
    "Oyo": 9.62, "Ogun": 6.36, "Osun": 5.70, "Kwara": 3.82, "Plateau": 4.94,
    "Bauchi": 8.02, "Benue": 6.87, "Gombe": 3.95, "Kaduna": 9.88, "Kebbi": 5.35,
    "Sokoto": 5.98, "Zamfara": 5.47, "Kano": 15.94, "Jigawa": 6.94, "Katsina": 9.38,
    "Rivers": 8.96, "Bayelsa": 2.71, "Cross River": 4.60, "Akwa Ibom": 6.72, "Adamawa": 5.06,
    "Borno": 7.19, "Taraba": 3.65, "Yobe": 4.06,
}

# ----------------------------------------------------------------------------------------------
# NASA POWER
# ----------------------------------------------------------------------------------------------
NASA_MONTHLY_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
NASA_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_COMMUNITY = "RE"   # renewable-energy community; units: deg C, %, mm/day, m/s, kWh/m2/day
NASA_PARAMS = {
    "T2M": "temp_mean_c",
    "T2M_MAX": "temp_max_c",
    "T2M_MIN": "temp_min_c",
    "RH2M": "rel_humidity_pct",
    "PRECTOTCORR": "precip_mm_day",
    "WS10M": "wind_speed_ms",
    "ALLSKY_SFC_SW_DWN": "solar_kwh_m2_day",
}

# ----------------------------------------------------------------------------------------------
# Feature groups (used for leakage control and the ablation study)
#   - "known_ahead": allowed at the TARGET month (calendar, policy dummies, and weather under the
#     ex-post / perfect-weather-forecast assumption -- state this clearly in the paper).
#   - everything else is lagged by the forecast horizon h so only information available at the
#     forecast origin is used.
# ----------------------------------------------------------------------------------------------
WEATHER_COLS = list(NASA_PARAMS.values()) + ["cdd"]
# Supply-side variables.
#  - national_offtake_gwh: total energy delivered to all 11 DisCos each month (computed in step 2 from
#    disco_energy.csv). Published monthly by NERC for the whole period -> the default supply indicator.
#  - grid_generation_gwh / grid_sent_out_gwh / available_capacity_mw: monthly in NERC annual reports for
#    2016-2022 only (2023+ appears only as charts). Add them here once you have filled 2023-2025 by hand.
#  - grid_collapses: NERC publishes yearly counts only; add a monthly series from TCN/NISO if you can.
# Variables missing for most of the validation/test period are dropped automatically (see step 2).
SUPPLY_COLS = ["national_offtake_gwh", "grid_generation_gwh", "grid_sent_out_gwh", "available_capacity_mw",
               "grid_collapses"]
SOCIO_COLS = ["registered_customers", "metered_customers", "metering_rate", "cpi", "exchange_rate_ngn_usd"]
POLICY_COLS = ["covid", "band_a_tariff", "myto_review"]
CALENDAR_COLS = ["month_sin", "month_cos", "year_idx"]

WEATHER_KNOWN_AHEAD = True   # False -> weather is also lagged by h (strict ex-ante forecasting)

ABLATION_SETS = {
    "AR + calendar (base)": ["ar", "calendar", "disco"],
    "base + weather": ["ar", "calendar", "disco", "weather"],
    "base + supply": ["ar", "calendar", "disco", "supply"],
    "base + socio/policy": ["ar", "calendar", "disco", "socio", "policy"],
    "weather only (+DisCo, calendar)": ["calendar", "disco", "weather"],
    "supply only (+DisCo, calendar)": ["calendar", "disco", "supply"],
    "all features": ["ar", "calendar", "disco", "weather", "supply", "socio", "policy"],
}
