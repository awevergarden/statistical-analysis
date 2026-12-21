# Statistical Analysis — companion files

Companion files for *Statistical Analysis: Choose It, Run It, Read It, Report It* by A. W. Evergarden.

## What's here

- `data/` — the 12 datasets used in the book, as CSV files. Open them directly in Excel or load them in Python with `pandas.read_csv`.
- `generators/` — the Python programs that created the datasets. All data are synthetic and seeded, so the programs reproduce every file exactly.

## Reproducing the data

With Python 3 and the `numpy` and `pandas` packages installed, run from this folder:

```
python generators/brightside.py
python generators/riverbend.py
python generators/metro_housing.py
```

Each program writes its files into a `data/` folder next to `generators/`.

## Software used in the book

Python 3.13 with pandas 3.0, NumPy 2.5, SciPy 1.18, statsmodels 0.15 and Matplotlib 3.11. Excel examples use the built-in functions and the Analysis ToolPak (Chapter 3).

All companies, people and datasets are fictional or synthetic. Any resemblance to real organizations or persons is coincidental.
