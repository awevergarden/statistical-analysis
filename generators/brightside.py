"""Brightside Coffee Co. -- companion datasets (synthetic, seeded).

Brightside is a fictional chain of 24 coffee shops in six US states.
Running this script always produces identical files in ../data/.

Files
  brightside_stores.csv         one row per store
  brightside_monthly_sales.csv  chain revenue by month, Jan 2022 - Dec 2025
  brightside_daily_austin.csv   one store (BSC-TX01, Austin) by day in 2025
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261018)

# ---------------------------------------------------------------- stores
cities = {
    "TX": ["Austin", "Dallas", "Houston", "San Antonio"],
    "CO": ["Denver", "Boulder", "Colorado Springs", "Fort Collins"],
    "WA": ["Seattle", "Spokane", "Tacoma", "Bellevue"],
    "IL": ["Chicago", "Evanston", "Naperville", "Oak Park"],
    "GA": ["Atlanta", "Savannah", "Athens", "Decatur"],
    "NC": ["Charlotte", "Raleigh", "Durham", "Chapel Hill"],
}
region = {"TX": "South", "GA": "South", "NC": "South",
          "CO": "West", "WA": "West", "IL": "Midwest"}
formats = ["Downtown", "Suburban", "Campus", "Drive-thru"]
rows = []
for st, cs in cities.items():
    for i, c in enumerate(cs, start=1):
        fmt = formats[(i - 1) % 4]
        seats = {"Downtown": 48, "Suburban": 40, "Campus": 56, "Drive-thru": 18}[fmt]
        rows.append(dict(
            store_id=f"BSC-{st}{i:02d}", city=c, state=st, region=region[st],
            format=fmt, opened_year=int(rng.integers(2014, 2023)),
            seats=int(seats + rng.integers(-6, 7)),
            sq_ft=int(round(rng.normal(1650 if fmt != "Drive-thru" else 950, 180), -1)),
        ))
stores = pd.DataFrame(rows)
stores.loc[stores.store_id == "BSC-TX01", "opened_year"] = 2014
stores.to_csv(OUT / "brightside_stores.csv", index=False)

# --------------------------------------------------------- monthly sales
months = pd.date_range("2022-01-01", "2025-12-01", freq="MS")
t = np.arange(1, len(months) + 1)
season = {1: -0.085, 2: -0.065, 3: -0.010, 4: 0.000, 5: 0.020, 6: 0.035,
          7: 0.040, 8: 0.025, 9: 0.030, 10: 0.015, 11: 0.020, 12: 0.115}
base = 1_480_000 * (1 + 0.0072) ** t
rev = base * (1 + np.array([season[m.month] for m in months])) \
      * (1 + rng.normal(0, 0.018, len(t)))
monthly = pd.DataFrame({
    "month": months.strftime("%Y-%m"),
    "year": months.year,
    "month_num": months.month,
    "t": t,
    "revenue_usd": np.round(rev, -2).astype(int),
    "transactions": np.round(rev / rng.normal(8.45, 0.08, len(t))).astype(int),
})
monthly.to_csv(OUT / "brightside_monthly_sales.csv", index=False)

# ------------------------------------------------- daily data, Austin store
days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
doy = days.dayofyear.values
high_f = 79.5 - 17.5 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 4.5, len(days))
weekend = (days.dayofweek >= 5).astype(int)
dow_effect = np.array([0.93, 0.96, 0.98, 1.00, 1.06, 1.14, 1.08])[days.dayofweek]
revenue = 2050 * dow_effect * (1 + 0.0009 * (doy - 180) / 10) * (1 + rng.normal(0, 0.07, len(days)))
iced = 38 + 4.1 * (high_f - 50) + 22 * weekend + rng.normal(0, 18, len(days))
daily = pd.DataFrame({
    "date": days.strftime("%Y-%m-%d"),
    "weekday": days.day_name(),
    "high_temp_f": np.round(high_f).astype(int),
    "revenue_usd": np.round(revenue, 2),
    "iced_drinks": np.clip(np.round(iced), 0, None).astype(int),
})
daily.to_csv(OUT / "brightside_daily_austin.csv", index=False)

# ------------------------------------------- store revenue by year (panel)
rng2 = np.random.default_rng(777)
fmt_w = {"Downtown": 1.15, "Suburban": 1.0, "Campus": 0.95, "Drive-thru": 0.80}
w = stores.format.map(fmt_w).values * rng2.lognormal(0, 0.12, len(stores))
annual = monthly.groupby("year").revenue_usd.sum()
rows = []
for yr, tot in annual.items():
    ww = w * (1 + rng2.normal(0, 0.03, len(stores)))
    ww = np.where(stores.opened_year.values > yr, 0, ww)
    vals = np.round(tot * ww / ww.sum(), -2)
    for sid, v in zip(stores.store_id, vals):
        if v > 0:
            rows.append(dict(store_id=sid, year=int(yr), revenue_usd=int(v)))
store_rev = pd.DataFrame(rows)
store_rev.to_csv(OUT / "brightside_store_revenue.csv", index=False)

# ------------------------------- customer survey (raw, deliberately messy)
rng3 = np.random.default_rng(31415)
n = 480
sid = rng3.choice(stores.store_id, n)
st_of = dict(zip(stores.store_id, stores.state))
state_names = {"TX": "Texas", "CO": "Colorado", "WA": "Washington",
               "IL": "Illinois", "GA": "Georgia", "NC": "North Carolina"}
age = np.clip(np.round(rng3.normal(34, 11, n)), 18, 79).astype(int)
visits = np.clip(rng3.poisson(5, n), 0, 30)
loyal = rng3.random(n) < 0.46
sat = np.clip(np.round(3.6 + 0.35 * loyal + 0.04 * visits + rng3.normal(0, 0.85, n)), 1, 5).astype(int)
nps = np.clip(np.round(2 * sat - 1.2 + rng3.normal(0, 1.4, n)), 0, 10).astype(int)
spend = np.round(rng3.lognormal(2.05, 0.42, n) * (1 + 0.15 * loyal), 2)
dates = pd.to_datetime("2025-10-01") + pd.to_timedelta(rng3.integers(0, 31, n), unit="D")
raw = pd.DataFrame({
    "response_id": [f"R{1001 + i}" for i in range(n)],
    "date": dates.strftime("%Y-%m-%d"),
    "store_id": sid,
    "state": [st_of[s] for s in sid],
    "age": age.astype(object),
    "visits_per_month": visits,
    "loyalty_member": np.where(loyal, "Yes", "No").astype(object),
    "satisfaction": sat.astype(object),
    "nps": nps,
    "last_spend": [f"{v:.2f}" for v in spend],
})
# plant problems -------------------------------------------------------
i = rng3.choice(n, 70, replace=False)
raw.loc[i[:40], "state"] = [state_names[s] if k % 2 else s.lower() for k, s in enumerate(raw.loc[i[:40], "state"])]
raw.loc[i[40:52], "state"] = [" " + s + " " for s in raw.loc[i[40:52], "state"]]
j = rng3.choice(n, 55, replace=False)
raw.loc[j[:25], "loyalty_member"] = rng3.choice(["yes", "Y", "no", "N", "YES"], 25)
raw.loc[j[25:34], "age"] = 999
raw.loc[j[34:44], "age"] = ""
raw.loc[j[44:55], "satisfaction"] = ""
k = rng3.choice(n, 30, replace=False)
raw.loc[k[:18], "last_spend"] = ["$" + v for v in raw.loc[k[:18], "last_spend"]]
raw.loc[k[18:20], "age"] = [7, 204]
dups = raw.sample(12, random_state=3)
raw = pd.concat([raw, dups]).sort_values("response_id", kind="stable").reset_index(drop=True)
raw.to_csv(OUT / "brightside_survey_raw.csv", index=False)

# ------------------------------------------- one week of orders (all stores)
rng4 = np.random.default_rng(2026)
n_ord = 1200
values = np.round(rng4.lognormal(mean=2.05, sigma=0.42, size=n_ord), 2)
# two daily peaks: morning rush (~8:15) and afternoon (~15:00)
peak = rng4.random(n_ord) < 0.62
minutes = np.where(peak, rng4.normal(8.25 * 60, 55, n_ord), rng4.normal(15 * 60, 75, n_ord))
minutes = np.clip(minutes, 6 * 60, 20 * 60 - 1)
day = rng4.integers(0, 7, n_ord)
ts = (pd.Timestamp("2025-10-13") + pd.to_timedelta(day, unit="D")
      + pd.to_timedelta(np.round(minutes), unit="m"))
channel = rng4.choice(["In store", "Mobile app", "Drive-thru"], n_ord, p=[0.55, 0.30, 0.15])
values = np.round(values * np.where(channel == "Mobile app", 1.08, np.where(channel == "Drive-thru", 0.93, 1.0)), 2)
items = np.clip(np.round(values / 4.1 + rng4.normal(0, 0.5, n_ord)), 1, None).astype(int)
orders = pd.DataFrame({
    "order_id": [f"O{50001 + i}" for i in range(n_ord)],
    "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
    "store_id": rng4.choice(stores.store_id, n_ord),
    "channel": channel, "items": items, "order_value": values,
}).sort_values("timestamp").reset_index(drop=True)
orders["order_id"] = [f"O{50001 + i}" for i in range(n_ord)]
orders.to_csv(OUT / "brightside_orders.csv", index=False)

# ------------------------------------------- Austin app orders, 7-8 a.m., weekdays 2025
rng5 = np.random.default_rng(909)
wd = pd.bdate_range("2025-01-01", "2025-12-31")
pickup = pd.DataFrame({"date": wd.strftime("%Y-%m-%d"), "weekday": wd.day_name(),
                       "app_orders_7to8": rng5.poisson(11.4, len(wd))})
pickup.to_csv(OUT / "brightside_austin_app_orders.csv", index=False)

# ------------------------------------------- App A/B test, Nov 3-16, 2025 (sessions reaching the menu)
rng6 = np.random.default_rng(1414)
n_sess = 4800
variant = rng6.choice(["A", "B"], n_sess)
p_order = np.where(variant == "A", 0.180, 0.205)
days = pd.date_range("2025-11-03", "2025-11-16")
ab = pd.DataFrame({"session_id": [f"S{100001 + i}" for i in range(n_sess)],
                   "date": rng6.choice(days.strftime("%Y-%m-%d"), n_sess),
                   "variant": variant,
                   "ordered": (rng6.random(n_sess) < p_order).astype(int)})
ab = ab.sort_values(["date", "session_id"]).reset_index(drop=True)
ab.to_csv(OUT / "brightside_ab_test.csv", index=False)

# ------------------------------------------- Rewards program review (Chapter 22): CRM extract, raw and messy
# Customers active in both 2023 and 2025; Brightside Rewards launched in 2024.
rng7 = np.random.default_rng(2207)
N = 1560
z = rng7.normal(0, 1, N)                                    # unobserved engagement
age = np.clip(np.round(rng7.gamma(6, 4.0, N) + 14), 18, 79).astype(int)
app = rng7.random(N) < 1 / (1 + np.exp(-(0.9 - 0.035 * (age - 35) + 0.4 * z)))
store = rng7.choice(stores.store_id, N)
ls23 = 5.55 + 0.55 * z + 0.08 * app - 0.002 * (age - 40) + rng7.normal(0, 0.32, N)
p_mem = 1 / (1 + np.exp(-(-0.55 + 1.0 * z + 0.7 * app - 0.012 * (age - 40))))
member = rng7.random(N) < p_mem
effect = np.where(app, 0.13, 0.04) * member
ls25 = ls23 + 0.055 + effect + rng7.normal(0, 0.30, N)
s23, s25 = np.exp(ls23), np.exp(ls25)
v23 = np.maximum(1, rng7.poisson(s23 / 6.4)); v25 = np.maximum(1, rng7.poisson(s25 / 6.7))
raw = pd.DataFrame({"customer_id": [f"C{20001 + i}" for i in range(N)], "home_store": store, "age": age.astype(object),
                    "app_user": np.where(app, "Yes", "No"), "rewards_member": np.where(member, "Yes", "No"),
                    "visits_2023": v23, "spend_2023": s23.round(2), "visits_2025": v25, "spend_2025": s25.round(2)})
# plant problems
ix = rng7.choice(N, 40, replace=False)
raw.loc[ix[:24], "age"] = np.nan
raw.loc[ix[24:28], "age"] = 999
mem_alt = {"Yes": ["yes", "Y"], "No": ["no", "N"]}
ix2 = rng7.choice(N, 90, replace=False)
raw.loc[ix2, "rewards_member"] = [rng7.choice(mem_alt[v]) for v in raw.loc[ix2, "rewards_member"]]
for c in ["spend_2023", "spend_2025"]:
    raw[c] = raw[c].map(lambda v: f"${v:,.2f}")
test = pd.DataFrame({"customer_id": [f"TEST{i:02d}" for i in range(1, 7)], "home_store": "BSC-TX01", "age": 30,
                     "app_user": "Yes", "rewards_member": "Yes", "visits_2023": [0, 1, 500, 0, 2, 999],
                     "visits_2025": [0, 3, 650, 1, 0, 999],
                     "spend_2023": ["$0.00", "$4.50", "$9,999.00", "$0.00", "$12.00", "$99,999.00"],
                     "spend_2025": ["$0.00", "$13.50", "$9,999.00", "$5.00", "$0.00", "$99,999.00"]})
dups = raw.iloc[rng7.choice(N, 14, replace=False)]
rewards = pd.concat([raw, test, dups]).sample(frac=1, random_state=7).reset_index(drop=True)
rewards.to_csv(OUT / "brightside_rewards_raw.csv", index=False)

if __name__ == "__main__":
    print(stores.head(), "\n", monthly.tail(3), "\n", daily.head(3))
    print("corr temp-iced:", daily.high_temp_f.corr(daily.iced_drinks).round(3))
    print("annual revenue:", monthly.groupby(monthly.month.str[:4]).revenue_usd.sum())
