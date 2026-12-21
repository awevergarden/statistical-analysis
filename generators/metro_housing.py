"""Metro Housing: synthetic single-family home sales in a mid-sized US metro area, 2025.

Used in Chapters 15-18 (regression). Seeded and fully reproducible.

Built-in structure (so later chapters have something real to find):
  * price rises with square footage, more steeply in Lakeshore (interaction)
  * holding size fixed, extra bedrooms add little or slightly reduce price
  * age has a U-shaped effect (older historic homes regain value)
  * multiplicative error, so the spread of price grows with price (log fixes it)
  * sqft, bedrooms, and bathrooms are strongly correlated (multicollinearity)
  * two unusual sales: a Lakeshore estate and a large fixer-upper (influence)
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
rng = np.random.default_rng(2025_15)
N = 638

hoods = np.array(["Downtown", "Northside", "Riverside", "Westfield", "Lakeshore"])
hood = rng.choice(hoods, N, p=[0.15, 0.25, 0.20, 0.25, 0.15])

size_shift = {"Downtown": -0.15, "Northside": 0.0, "Riverside": 0.0, "Westfield": 0.12, "Lakeshore": 0.10}
sqft = np.exp(np.log(1850) + np.array([size_shift[h] for h in hood]) + rng.normal(0, 0.28, N))
sqft = np.clip(np.round(sqft / 10) * 10, 760, 5200).astype(int)

bedrooms = np.clip(np.round(0.9 + sqft / 720 + rng.normal(0, 0.55, N)), 1, 6).astype(int)
bathrooms = np.clip(np.round((0.9 + sqft / 1150 + rng.normal(0, 0.35, N)) * 2) / 2, 1, 4.5)

age_mean = {"Downtown": 72, "Northside": 38, "Riverside": 45, "Westfield": 18, "Lakeshore": 14}
age = np.clip(np.round(np.array([age_mean[h] for h in hood]) + rng.normal(0, 16, N)), 0, 115).astype(int)

lot_base = {"Downtown": 0.11, "Northside": 0.19, "Riverside": 0.22, "Westfield": 0.31, "Lakeshore": 0.27}
lot = np.round(np.exp(np.log([lot_base[h] for h in hood]) + rng.normal(0, 0.3, N)), 2)

dist_rng = {"Downtown": (0.4, 2.0), "Northside": (3, 7), "Riverside": (2, 5), "Westfield": (6, 12),
            "Lakeshore": (4, 9)}
dist = np.round([rng.uniform(*dist_rng[h]) for h in hood], 1)

school_base = {"Downtown": 5.5, "Northside": 6.0, "Riverside": 6.5, "Westfield": 7.5, "Lakeshore": 8.0}
school = np.clip(np.round(np.array([school_base[h] for h in hood]) + rng.normal(0, 1.1, N)), 2, 10).astype(int)

garage = (rng.random(N) < np.where(hood == "Downtown", 0.45, 0.85)).astype(int)
pool = (rng.random(N) < np.where(hood == "Lakeshore", 0.32, 0.12)).astype(int)
condition = rng.choice(["Fair", "Good", "Excellent"], N, p=[0.2, 0.55, 0.25])

hood_eff = {"Downtown": 0.10, "Northside": 0.0, "Riverside": 0.05, "Westfield": 0.02, "Lakeshore": 0.22}
cond_eff = {"Fair": -0.10, "Good": 0.0, "Excellent": 0.08}
k = sqft / 1000
lp = (11.74 + 0.42 * k + 0.08 * k * (hood == "Lakeshore")
      - 0.025 * bedrooms + 0.045 * bathrooms + 0.10 * lot
      - 0.0095 * age + 0.000085 * age ** 2
      + np.array([hood_eff[h] for h in hood]) + 0.035 * school
      + 0.06 * garage + 0.07 * pool + np.array([cond_eff[c] for c in condition])
      - 0.012 * dist + rng.normal(0, 0.12, N))
price = np.round(np.exp(lp) / 500) * 500

days = pd.to_datetime("2025-01-02") + pd.to_timedelta(rng.integers(0, 362, N), unit="D")
resid = lp - lp.mean()
dom = np.round(rng.gamma(2.2, 14, N) * np.exp(0.6 * rng.normal(0, 0.3, N))).astype(int) + 3

df = pd.DataFrame({
    "sale_date": days.strftime("%Y-%m-%d"), "neighborhood": hood, "price_usd": price.astype(int),
    "sqft": sqft, "bedrooms": bedrooms, "bathrooms": bathrooms, "lot_acres": lot, "age_years": age,
    "garage": garage, "pool": pool, "condition": condition, "school_rating": school,
    "dist_downtown_mi": dist, "days_on_market": dom})

# Two unusual but genuine sales
extra = pd.DataFrame([
    {"sale_date": "2025-06-14", "neighborhood": "Lakeshore", "price_usd": 2_650_000, "sqft": 6800, "bedrooms": 6,
     "bathrooms": 6.0, "lot_acres": 1.45, "age_years": 4, "garage": 1, "pool": 1, "condition": "Excellent",
     "school_rating": 9, "dist_downtown_mi": 6.2, "days_on_market": 71},
    {"sale_date": "2025-09-03", "neighborhood": "Northside", "price_usd": 312_000, "sqft": 5600, "bedrooms": 6,
     "bathrooms": 3.0, "lot_acres": 0.62, "age_years": 96, "garage": 0, "pool": 0, "condition": "Fair",
     "school_rating": 5, "dist_downtown_mi": 4.8, "days_on_market": 164},
])
df = pd.concat([df, extra], ignore_index=True).sort_values("sale_date").reset_index(drop=True)
df.insert(0, "sale_id", [f"MH{10001 + i}" for i in range(len(df))])
df.to_csv(OUT / "metro_housing.csv", index=False)

if __name__ == "__main__":
    print(df.describe().T.round(2))
    print(df.neighborhood.value_counts())
