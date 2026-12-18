"""Synthetic sales dataset (240 rows). Same generator as DataBuddy v1."""
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["Cairo", "Alexandria", "Delta", "Upper Egypt"]
CATEGORIES = {
    "Electronics": ["Laptop", "Phone", "Headphones"],
    "Furniture": ["Desk", "Chair", "Shelf"],
    "Office": ["Notebook", "Printer", "Pens"],
}
PRICES = {"Laptop": 18000, "Phone": 12000, "Headphones": 1500, "Desk": 4500, "Chair": 2500,
          "Shelf": 1800, "Notebook": 60, "Printer": 5000, "Pens": 30}
COLUMNS = ["date", "region", "category", "product", "units", "unit_price", "revenue"]


def generate_sales_csv(path, seed: int = 42, n_rows: int = 240, overwrite: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        return path
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2025-12-31")
    rows = []
    for _ in range(n_rows):
        category = str(rng.choice(list(CATEGORIES)))
        product = str(rng.choice(CATEGORIES[category]))
        units = int(rng.integers(1, 15))
        unit_price = PRICES[product]
        rows.append((dates[int(rng.integers(len(dates)))].strftime("%Y-%m-%d"),
                     str(rng.choice(REGIONS)), category, product, units, unit_price,
                     units * unit_price))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).sort_values("date").to_csv(path, index=False)
    return path
