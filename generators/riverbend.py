"""Riverbend State University -- student wellbeing study (synthetic, seeded).

Riverbend State is a fictional public university with 18,400 undergraduates.
  riverbend_population.csv  all 18,400 undergraduates (used only for
                            sampling demonstrations; a real analyst never
                            has this file)
  riverbend_survey.csv      the 1,200 students in the wellbeing study,
                            a simple random sample of the population
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(1855)
N = 18_400

class_year = rng.choice(["First-year", "Sophomore", "Junior", "Senior"], N,
                        p=[0.29, 0.26, 0.23, 0.22])
yr_num = pd.Series(class_year).map({"First-year": 1, "Sophomore": 2, "Junior": 3, "Senior": 4}).values
college = rng.choice(["Arts & Humanities", "Business", "Engineering",
                      "Health Sciences", "Natural Sciences", "Social Sciences"], N,
                     p=[0.13, 0.21, 0.16, 0.17, 0.15, 0.18])
age = np.clip(17 + yr_num + rng.poisson(0.6, N) + (rng.random(N) < 0.06) * rng.integers(3, 15, N), 17, 45)
residence = np.where(rng.random(N) < np.where(yr_num <= 2, 0.72, 0.28), "On campus", "Off campus")
works = rng.random(N) < (0.30 + 0.09 * yr_num)
work_hours = np.where(works, np.clip(np.round(rng.normal(16, 6, N)), 4, 40), 0).astype(int)
library = rng.choice(["Never", "Rarely", "Monthly", "Weekly", "Daily"], N,
                     p=[0.12, 0.23, 0.22, 0.30, 0.13])
lib_num = pd.Series(library).map({"Never": 0, "Rarely": 1, "Monthly": 2, "Weekly": 3, "Daily": 4}).values
study = np.clip(rng.normal(9 + 2.6 * lib_num + 0.9 * (college == "Engineering") * 3
                           - 0.12 * work_hours, 4.2, N), 0, 50).round(1)
screen = np.clip(rng.normal(5.2 - 0.25 * lib_num, 1.7, N), 0.3, 14).round(1)
sleep = np.clip(rng.normal(7.3 - 0.18 * (screen - 5) - 0.025 * work_hours, 0.9, N), 3.5, 10.5).round(1)
gpa_raw = 2.58 + 0.045 * study - 0.05 * screen + 0.11 * (sleep - 7) \
          - 0.008 * work_hours + 0.05 * yr_num + rng.normal(0, 0.38, N)
gpa = np.clip(gpa_raw, 0.6, 4.0).round(2)
wellbeing = np.clip(np.round(47 + 2.4 * (sleep - 7) - 0.9 * (screen - 5)
                             - 0.08 * work_hours + rng.normal(0, 7.5, N)), 14, 70).astype(int)
stress = np.clip(np.round(3.1 - 0.05 * (wellbeing - 47) + rng.normal(0, 0.8, N)), 1, 5).astype(int)
stress_lbl = pd.Series(stress).map({1: "Very low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very high"}).values

pop = pd.DataFrame({
    "student_id": [f"RSU{100000 + i}" for i in rng.permutation(N)],
    "class_year": class_year, "college": college, "age": age,
    "residence": residence, "works_part_time": np.where(works, "Yes", "No"),
    "work_hours_wk": work_hours, "library_use": library,
    "study_hours_wk": study, "sleep_hours": sleep, "screen_hours_day": screen,
    "gpa": gpa, "wellbeing_score": wellbeing, "stress_level": stress_lbl,
})
pop.to_csv(OUT / "riverbend_population.csv", index=False)
survey = pop.sample(n=1200, random_state=42).sort_values("student_id").reset_index(drop=True)
survey.to_csv(OUT / "riverbend_survey.csv", index=False)

if __name__ == "__main__":
    print(survey.head().T)
    print(survey.describe().round(2).T)
    print("pop mean study", pop.study_hours_wk.mean().round(2), "gpa", pop.gpa.mean().round(3))
