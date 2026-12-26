"""Generate fictional monthly observations from a fixed seed, without reading files."""
from calendar import month_name
from pathlib import Path
import numpy as np
import pandas as pd


def generate(n=240, seed=71):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        age = int(rng.integers(19, 75))
        income = float(rng.uniform(20000, 120000))
        risk = rng.normal()
        for month in range(1, 9):
            usage = float(np.clip(50 + 18 * risk + rng.normal(0, 10) + month, 1, 99))
            days = int(max(0, 12 + 8 * risk + rng.normal(0, 6)))
            score = (usage - 52) / 24 + (days - 12) / 14 + rng.normal(0, 0.85)
            rows.append(dict(Customer_ID=f"demo-{i:04}", Month=month_name[month], Age=age,
                             Annual_Income=income, Monthly_Inhand_Salary=income / 12,
                             Monthly_Balance=rng.uniform(50, 2500), Changed_Credit_Limit=rng.normal(6, 4),
                             Outstanding_Debt=rng.uniform(500, 18000), Total_EMI_per_month=income / 70,
                             Credit_Utilization_Ratio=usage, Num_of_Delayed_Payment=days // 3,
                             Delay_from_due_date=days, Credit_History_Age=f"{age - 18} Years and {month} Months",
                             Credit_Score="Poor" if score > 0.85 else "Good" if score < -0.85 else "Standard"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    target = Path("demo.csv")
    if target.exists():
        raise SystemExit("demo.csv already exists. Move it first to regenerate.")
    generate().to_csv(target, index=False)
