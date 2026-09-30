"""Генерация данных A/B-теста нового чекаута.

Данные синтетические, но параметры (конверсия, средний чек, доля мобильного
трафика, возвраты) подобраны близко к типичным значениям e-commerce.
Запуск: python src/generate_data.py  -> data/ab_checkout.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_USERS = 44_000
START = pd.Timestamp("2026-03-02")
DAYS = 14

BASE_CR = {"mobile": 0.026, "desktop": 0.042}     # конверсия в группе A
LIFT = {"mobile": 0.20, "desktop": 0.02}          # относительный эффект в группе B
AVG_CHECK = 3_200                                  # средний чек, ₽
REFUND_RATE = 0.04


def main(out=Path(__file__).resolve().parents[1] / "data" / "ab_checkout.csv"):
    rng = np.random.default_rng(SEED)
    n = N_USERS
    df = pd.DataFrame({
        "user_id": rng.choice(np.arange(100_000, 999_999), size=n, replace=False),
        "group": rng.choice(["A", "B"], size=n),
        "first_visit": START + pd.to_timedelta(rng.integers(0, DAYS, n), unit="D"),
        "device": rng.choice(["mobile", "desktop"], size=n, p=[0.64, 0.36]),
        "source": rng.choice(["organic", "ads", "email", "direct"], size=n,
                             p=[0.38, 0.32, 0.12, 0.18]),
    })
    base = df["device"].map(BASE_CR)
    lift = np.where(df["group"] == "B", df["device"].map(LIFT), 0.0)
    src_k = df["source"].map({"organic": 1.0, "ads": 0.85, "email": 1.35, "direct": 1.1})
    p = base * (1 + lift) * src_k
    df["converted"] = (rng.random(n) < p).astype(int)

    # число заказов и выручка у купивших
    n_orders = np.where(df["converted"] == 1, 1 + rng.poisson(0.15, n), 0)
    sigma = 0.55
    mu = np.log(AVG_CHECK) - sigma ** 2 / 2
    rev = np.array([rng.lognormal(mu, sigma, k).sum() if k else 0.0 for k in n_orders])
    df["orders"] = n_orders
    df["revenue"] = rev.round(0)
    df["refund"] = ((df["converted"] == 1) & (rng.random(n) < REFUND_RATE)).astype(int)

    # «грязь», как в реальных логах: пользователи, попавшие в обе группы, и дубли строк
    both = df.sample(120, random_state=SEED).copy()
    both["group"] = np.where(both["group"] == "A", "B", "A")
    dups = df.sample(60, random_state=SEED + 1)
    df = pd.concat([df, both, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
