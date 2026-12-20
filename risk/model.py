"""Train once per process. Scoring is independent of the test labels."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .data import ROOT, SEED

THRESHOLD = 75
FOREST_CUTOFF = 97.5


def features(df):
    hour = pd.to_datetime(df.timestamp, utc=True, format="mixed").dt.hour
    return pd.DataFrame(
        {
            "log_amount": np.log1p(df.amount),
            "log_relative_size": np.log1p(df.amount / df.median_30d),
            "velocity": np.log1p(df.prior_hour),
            "failures": df.failed_logins,
            "new_device": df.new_device.astype(int),
            "cross_border": df.cross_border.astype(int),
            "overnight": (hour < 6).astype(int),
        },
        index=df.index,
    )


def rules(row):
    flags = {}
    if row.amount >= 8 * row.median_30d and row.amount >= 200:
        flags["amount_spike"] = 18
    if row.prior_hour >= 8:
        flags["high_velocity"] = 18
    if row.failed_logins >= 3:
        flags["login_failures"] = 20
    if row.new_device and row.cross_border:
        flags["new_device_abroad"] = 12
    return flags


@dataclass
class Detector:
    forest: IsolationForest
    calibration: np.ndarray

    @classmethod
    def fit(cls, frame):
        train = frame.loc[frame.split == "train"]
        calibration = frame.loc[frame.split == "calibration"]
        forest = IsolationForest(
            n_estimators=160,
            max_samples=256,
            contamination="auto",
            random_state=SEED,
            n_jobs=1,
        )
        forest.fit(features(train))
        scores = np.sort(-forest.score_samples(features(calibration)))
        return cls(forest, scores)

    def score(self, frame):
        raw = -self.forest.score_samples(features(frame))
        ranks = (
            100 * np.searchsorted(self.calibration, raw, side="right") / len(self.calibration)
        )
        results = []
        for row, rank in zip(frame.itertuples(index=False), ranks, strict=True):
            flags = rules(row)
            # Map the upper decile to 0..100 points. A rank of 97.5 yields 75.
            base = round(max(0.0, (float(rank) - 90) * 10), 2)
            score = min(100.0, base + sum(flags.values()))
            results.append(
                {
                    "percentile": round(float(rank), 4),
                    "forest_points": base,
                    "rules": flags,
                    "risk_score": score,
                    "suspicious": score >= THRESHOLD,
                }
            )
        return results


@lru_cache(maxsize=1)
def detector():
    return Detector.fit(pd.read_csv(ROOT / "data" / "transactions.csv"))
