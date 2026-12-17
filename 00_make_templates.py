"""
Step 0 - Create empty input templates in data/templates/.  Fill them from the primary sources,
then save the filled copies (same file names) in data/input/.

    disco_energy.csv     <- NERC quarterly reports (monthly DisCo energy offtake / billed tables)
    disco_customers.csv  <- NERC / NBS (registered and metered customers; quarterly -> repeat per month)
    national_monthly.csv <- NERC (grid generation, available capacity), TCN/NISO (grid collapses),
                            CBN / NBS (CPI, exchange rate), policy dummies

Keep the 'source' column filled for every row: you will need it for the data-availability
statement, and reviewers may ask.

Run:  python 00_make_templates.py
"""
import pandas as pd

import config as C

TEMPL = C.DATA / "templates"
TEMPL.mkdir(parents=True, exist_ok=True)

months = pd.date_range(f"{C.START_YEAR}-01-01", f"{C.END_YEAR}-12-01", freq="MS")
ym = pd.DataFrame({"year": months.year, "month": months.month})

rows = [dict(disco=d, year=y, month=m) for d in C.DISCO_STATES for y, m in zip(ym.year, ym.month)]
energy = pd.DataFrame(rows).assign(energy_offtake_gwh="", energy_billed_gwh="", source="", table_or_page="")
energy.to_csv(TEMPL / "disco_energy.csv", index=False)

cust = pd.DataFrame(rows).assign(registered_customers="", metered_customers="", source="")
cust.to_csv(TEMPL / "disco_customers.csv", index=False)

nat = ym.copy()
d = pd.to_datetime(dict(year=nat.year, month=nat.month, day=1))
nat["grid_generation_gwh"] = ""
nat["grid_sent_out_gwh"] = ""
nat["available_capacity_mw"] = ""
nat["grid_collapses"] = ""
nat["cpi"] = ""
nat["exchange_rate_ngn_usd"] = ""
# Pre-filled policy dummies -- CHECK and adjust dates against official sources before use
nat["covid"] = ((d >= "2020-03-01") & (d <= "2020-12-01")).astype(int)         # lockdown/restrictions period
nat["band_a_tariff"] = (d >= "2024-04-01").astype(int)                          # Band A tariff regime
nat["myto_review"] = 0                                                          # set 1 in months a MYTO order took effect
nat["source"] = ""
nat.to_csv(TEMPL / "national_monthly.csv", index=False)

print("Templates written to", TEMPL)
for f in sorted(TEMPL.glob("*.csv")):
    print("  ", f.name, pd.read_csv(f).shape)
