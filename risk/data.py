"""Synthetic, chronological transaction snapshots with a hidden evaluation label."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"train": 6000, "calibration": 2000, "test": 2500}
SEED = 2907


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    n = sum(SIZES.values())
    # Customer history is part of each independent snapshot, already known before scoring.
    median = np.clip(rng.lognormal(4.1, 0.8, n), 4, 1600)
    ratio = rng.lognormal(0, 0.68, n)
    count = rng.poisson(1.45, n)
    failures = rng.binomial(5, 0.045, n)
    new = rng.random(n) < 0.075
    cross = rng.random(n) < 0.12
    hour = np.where(rng.random(n) < 0.12, rng.integers(0, 24, n), rng.integers(6, 23, n))
    # Some ordinary shoppers travel, make large purchases or buy many things at once.
    large = rng.random(n) < 0.012
    ratio[large] *= rng.uniform(4, 12, large.sum())
    busy = rng.random(n) < 0.012
    count[busy] += rng.integers(5, 13, busy.sum())
    # Rare scenarios overlap the ordinary distribution. Labels never enter the scorer.
    scenario = rng.choice(
        ["routine", "spike", "burst", "takeover", "subtle"],
        n,
        p=[0.966, 0.012, 0.010, 0.009, 0.003],
    )
    for kind in ("spike", "burst", "takeover", "subtle"):
        mask = scenario == kind
        k = mask.sum()
        if kind == "spike":
            ratio[mask] *= rng.uniform(7, 26, k)
            cross[mask] = rng.random(k) < 0.60
            new[mask] = rng.random(k) < 0.65
        elif kind == "burst":
            count[mask] += rng.integers(6, 19, k)
            failures[mask] += rng.integers(0, 5, k)
            ratio[mask] *= rng.uniform(0.1, 1, k)
        elif kind == "takeover":
            failures[mask] += rng.integers(2, 6, k)
            new[mask] = True
            cross[mask] = rng.random(k) < 0.72
            hour[mask] = rng.integers(0, 6, k)
        else:
            ratio[mask] *= 1.8
            cross[mask] = True
    # Stable chronological sort, then partition into strictly disjoint calendar windows.
    day = np.arange(n) // 50
    times = (
        pd.Timestamp("2025-01-01", tz="UTC")
        + pd.to_timedelta(day, unit="D")
        + pd.to_timedelta(hour, unit="h")
        + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    )
    df = (
        pd.DataFrame(
            {
                "timestamp": times,
                "amount": np.maximum(0.01, ratio * median).round(2),
                "median_30d": median.round(2),
                "prior_hour": count,
                "failed_logins": failures,
                "new_device": new,
                "cross_border": cross,
                "is_anomaly": (scenario != "routine").astype(int),
                "scenario": scenario,
            }
        )
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )
    df.insert(0, "id", [f"sim-{i:05}" for i in range(n)])
    df["split"] = np.repeat(list(SIZES), list(SIZES.values()))
    df["timestamp"] = df.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df


if __name__ == "__main__":
    generate().to_csv(ROOT / "data" / "transactions.csv", index=False)
