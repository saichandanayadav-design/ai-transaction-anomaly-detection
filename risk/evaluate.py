import json

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .data import ROOT, SEED
from .model import FOREST_CUTOFF, THRESHOLD, Detector


def summarize(y, pred):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "alerts": tp + fp,
    }


def evaluate(frame):
    model = Detector.fit(frame)
    test = frame[frame.split == "test"].reset_index(drop=True)
    predictions = pd.DataFrame(model.score(test))
    y = test.is_anomaly
    predictions["forest_only"] = predictions.percentile >= FOREST_CUTOFF
    results = {
        "seed": SEED,
        "sizes": frame.split.value_counts().to_dict(),
        "positive_cases": int(y.sum()),
        "forest_cutoff": FOREST_CUTOFF,
        "risk_threshold": THRESHOLD,
        "forest": summarize(y, predictions.forest_only),
        "hybrid": summarize(y, predictions.suspicious),
    }
    out = pd.concat([test[["id", "timestamp", "scenario", "is_anomaly"]], predictions], axis=1)
    results["by_scenario"] = {
        k: {"cases": len(g), "flagged": int(g.suspicious.sum())}
        for k, g in out.groupby("scenario")
    }
    out["rules"] = out.rules.map(lambda obj: "|".join(obj))
    return results, out


if __name__ == "__main__":
    results, out = evaluate(pd.read_csv(ROOT / "data" / "transactions.csv"))
    report = ROOT / "reports"
    report.mkdir(exist_ok=True)
    out.to_csv(report / "predictions.csv", index=False)
    content = json.dumps(results, indent=2)
    (report / "metrics.json").write_text(content + "\n")
    print(content)
