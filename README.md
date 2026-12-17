# Forecasting Monthly Electricity Consumption across Nigerian DisCos with XGBoost

Starter pipeline for the study *"Forecasting Monthly Electricity Consumption across Nigerian Distribution
Zones Using XGBoost: A Comparative and Explainable Machine-Learning Approach."*

## What it does

| Step | Script | Output |
|---|---|---|
| 0 | `00_make_templates.py` | Empty CSV templates for the NERC / NBS / CBN data you collect |
| 1 | `01_fetch_weather.py` | NASA POWER weather for 38 state points, population-weighted to 11 DisCos, incl. cooling degree days |
| 2 | `02_build_features.py` | DisCo × month panel, leakage-safe features per horizon (1, 3, 12 months), descriptive-statistics tables |
| 3 | `03_train_evaluate.py` | Optuna tuning on date-based expanding folds; XGBoost vs persistence, seasonal naive, SARIMA, Ridge, SVR, Random Forest, LightGBM, CatBoost; 5 seeds; MAE/RMSE/MAPE/sMAPE/MASE/R² overall and per DisCo; Diebold–Mariano; Friedman + Nemenyi with critical-difference diagram; split-conformal 90 % intervals |
| 4 | `04_explain.py` | SHAP (beeswarm, dependence, feature-group shares overall / per DisCo / North vs South), permutation importance, feature-group ablation |

All settings (study period, splits, horizons, seeds, tuning budget, CDD base, target, feature groups) are in **`config.py`**.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order

```bash
python 00_make_templates.py          # 1. creates data/templates/*.csv
#  -> fill the three templates from NERC quarterly reports, NBS, CBN; save them in data/input/
python 01_fetch_weather.py           # 2. needs internet; ~76 API calls, cached in data/raw/nasa_power/
python run_all.py --quick            # 3. fast check that everything runs on your data
python run_all.py                    # 4. full run for the paper (raise N_OPTUNA_TRIALS in config.py first)
```

Results go to `outputs/results/h1`, `h3`, `h12`: `table_*.csv` for the paper's tables, `fig_*.png` (300 dpi) for its figures.

### Testing without real data

```bash
python make_demo_data.py && python run_all.py --demo --quick
```

Demo data is synthetic and written to `data/demo/`; results go to `outputs/DEMO_NOT_FOR_PUBLICATION/`.
**Never report demo numbers.**

## Filling the input files (`data/input/`)

| File | Key columns | Source |
|---|---|---|
| `disco_energy.csv` | `disco, year, month, energy_offtake_gwh, energy_billed_gwh, source, table_or_page` | NERC quarterly reports (DisCo energy offtake / energy accounting tables); NBS electricity reports to cross-check |
| `disco_customers.csv` | `disco, year, month, registered_customers, metered_customers, source` | NERC / NBS (quarterly: repeat the value for the 3 months) |
| `national_monthly.csv` | `year, month, grid_generation_gwh, avg_available_capacity_mw, grid_collapses, cpi, exchange_rate_ngn_usd, covid, band_a_tariff, myto_review, source` | NERC, TCN/NISO, CBN, NBS. Policy dummies are pre-filled — **check the dates** |

Leave a cell empty if a value is genuinely missing; do not invent it. Tree models handle missing values natively,
and the other models impute inside their pipelines using training data only.

## Methodological choices to report in the paper

- **Target** is set in `config.TARGET` (energy offtake *or* energy billed); it is supply-constrained, so call it
  "recorded consumption", not "demand", and discuss suppressed demand.
- **Splits:** train 2016–2022, validation 2023, test 2024–2025. No shuffling. The test set is used once.
- **Direct multi-horizon strategy:** one model per horizon *h*; autoregressive, supply and socio-economic features
  are lagged by *h*; calendar and policy dummies are known in advance.
- **Weather** at the target month assumes a perfect weather forecast (ex-post), the usual practice in monthly
  load studies. Set `WEATHER_KNOWN_AHEAD = False` for a strict ex-ante robustness check and report both.
- **Weather aggregation:** state-capital grid points, population-weighted per DisCo. The `STATE_POP_M` figures are
  placeholders (≈2006 census): replace them with NPC/NBS projections and cite them.
- **SARIMA** is (1,1,1)(0,1,1)₁₂ per DisCo, estimated on train+validation; forecasts from each test origin use only
  data up to that origin. You may justify orders with AIC on the training data.
- **Conformal intervals** are calibrated on validation residuals of a model trained on the training set only, then
  applied around the train+validation model's test forecasts (approximate split-conformal; state it).
- **Ablation** reuses the all-feature XGBoost hyper-parameters for every feature set; mention this, or re-tune per set.
- **Deep-learning baseline:** LSTM/GRU is not included, to keep dependencies light. Add it as another model if your
  target journal expects one.

## Citations for the software

Chen & Guestrin (2016) XGBoost; Lundberg & Lee (2017) SHAP; Akiba et al. (2019) Optuna; Pedregosa et al. (2011)
scikit-learn; Seabold & Perktold (2010) statsmodels; Diebold & Mariano (1995); Harvey, Leybourne & Newbold (1997);
Demšar (2006) for Friedman/Nemenyi; NASA POWER Project (data, with access date).


## Licences and credits
• Data: CC BY 4.0.
• Code: MIT.
• In the README, credit NERC, NBS, CBN and NASA POWER as the original sources; NASA POWER asks to be acknowledged.