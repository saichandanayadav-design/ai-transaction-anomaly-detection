import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest

from risk.data import ROOT, generate
from risk.evaluate import evaluate
from risk.explain import explain
from risk.llm import GenerationError
from risk.model import detector, features, rules

ALERT = {
    "id": "evt-1",
    "timestamp": "2025-07-04T02:15:00Z",
    "amount": 1800.0,
    "median_30d": 80.0,
    "prior_hour": 9,
    "failed_logins": 3,
    "new_device": True,
    "cross_border": True,
}
NORMAL = {
    "id": "evt-2",
    "timestamp": "2025-07-04T12:00:00Z",
    "amount": 75.0,
    "median_30d": 80.0,
    "prior_hour": 1,
    "failed_logins": 0,
    "new_device": False,
    "cross_border": False,
}


def test_generation_and_splits():
    df = generate()
    pd.testing.assert_frame_equal(df, pd.read_csv(ROOT / "data" / "transactions.csv"))
    assert df.id.is_unique
    windows = [df[df.split == s].timestamp for s in ("train", "calibration", "test")]
    assert all(a.max() < b.min() for a, b in zip(windows, windows[1:]))
    assert not {"id", "scenario", "split", "is_anomaly"}.intersection(features(df))
    altered = df.assign(is_anomaly=1 - df.is_anomaly, scenario="changed")
    pd.testing.assert_frame_equal(features(df), features(altered))


def test_evaluation_is_reproducible():
    results, out = evaluate(generate())
    assert results == json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert out.risk_score.between(0, 100).all()
    assert (out.risk_score >= out.forest_points).all()
    assert (out.suspicious | ~out.forest_only).all()
    assert len(out) == results["sizes"]["test"]
    for key in ("hybrid", "forest"):
        m = results[key]
        assert m["tp"] + m["fn"] == results["positive_cases"]
        assert m["tp"] + m["fp"] == m["alerts"]


def test_utc_and_median():
    equiv = {**ALERT, "timestamp": "2025-07-04T07:45:00+05:30"}
    df = features(pd.DataFrame([ALERT, equiv]))
    assert df.iloc[0].equals(df.iloc[1])
    assert df.overnight.tolist() == [1, 1]
    assert rules(SimpleNamespace(**NORMAL)) == {}
    assert rules(SimpleNamespace(**{**NORMAL, "amount": 640})) == {"amount_spike": 18}
    assert rules(SimpleNamespace(**{**NORMAL, "amount": 639.99})) == {}
    assert set(rules(SimpleNamespace(**ALERT))) == {
        "amount_spike",
        "high_velocity",
        "login_failures",
        "new_device_abroad",
    }


def test_score_is_batch_invariant():
    both = detector().score(pd.DataFrame([ALERT, NORMAL]))
    assert both == [detector().score(pd.DataFrame([t]))[0] for t in (ALERT, NORMAL)]
    assert both[0]["suspicious"] and not both[1]["suspicious"]


def test_llm_explanation_is_evidence_complete():
    decision = detector().score(pd.DataFrame([ALERT]))[0]

    def compose(instruction, ctx):
        assert "id" not in ctx and "amount" not in ctx
        return " ".join([ctx["introductions"][1], *reversed(ctx["evidence"])])

    out = explain(decision, compose)
    assert out["source"] == "llm" and "failed logins" in out["explanation"]
    assert "percentile" in out["explanation"]


@pytest.mark.parametrize(
    "case",
    ["timeout", "hallucination", "missing_evidence", "provider", "duplicate", "empty"],
)
def test_failure_uses_template(case):
    decision = detector().score(pd.DataFrame([ALERT]))[0]
    before = decision.copy()

    def draft(instruction, ctx):
        if case == "timeout":
            raise TimeoutError()
        if case == "provider":
            raise GenerationError()
        if case == "missing_evidence":
            return ctx["introductions"][0]
        if case == "duplicate":
            return " ".join([ctx["introductions"][0], *ctx["evidence"], ctx["evidence"][0]])
        return "" if case == "empty" else "This person definitely committed fraud."

    res = explain(decision, draft)
    assert (
        res["source"] == "fallback" and res["explanation"] == explain(decision)["explanation"]
    )
    assert decision == before


def test_lifecycle(client):
    assert client.get("/analytics").json()["total"] == 0
    flag = client.post("/transactions", json=ALERT)
    assert flag.status_code == 201 and flag.json()["suspicious"]
    routine = client.post("/transactions", json=NORMAL)
    assert routine.status_code == 201 and routine.json()["status"] == "clear"
    assert client.post("/transactions", json=ALERT).status_code == 409
    assert client.get("/transactions?status=pending").json() == [flag.json()]
    assert client.get("/transactions?limit=1&offset=1").json() == [flag.json()]
    assert client.get("/transactions/unknown").status_code == 404
    assert client.get("/transactions/evt-1").json() == flag.json()
    payload = {"decision": "dismissed"}
    review = client.post("/transactions/evt-1/review", json=payload)
    assert review.status_code == 200
    assert (
        review.json()["risk_score"] == flag.json()["risk_score"] and review.json()["suspicious"]
    )
    assert client.post("/transactions/evt-1/review", json=payload).status_code == 409
    assert client.post("/transactions/evt-2/review", json=payload).status_code == 409
    assert client.post("/transactions/unknown/review", json=payload).status_code == 404
    assert client.get("/analytics").json() == {
        "total": 2,
        "clear": 1,
        "alerts": 1,
        "pending": 0,
        "dismissed": 1,
        "confirmed": 0,
        "alert_rate": 0.5,
    }


def test_duplicate_concurrent_post(client):
    def insert(i):
        return client.post("/transactions", json=ALERT).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(insert, [1, 2])) == [201, 409]
    assert client.get("/analytics").json()["total"] == 1


def test_reject_bad_snapshots(client):
    for delta in [
        {"amount": 0},
        {"amount": -50},
        {"median_30d": 0},
        {"prior_hour": -1},
        {"failed_logins": True},
        {"amount": "NaN"},
        {"new_device": "false"},
        {"timestamp": "2025-05-01T14:00:00"},
        {"timestamp": "2200-04-01T00:00:00Z"},
        {"id": "bad/path"},
        {"is_anomaly": 1},
        {"risk_score": 100},
    ]:
        assert client.post("/transactions", json={**ALERT, **delta}).status_code == 422
    assert client.get("/analytics").json()["total"] == 0


def test_dashboard(panel):
    panel.run()
    assert not panel.exception and not panel.error
    panel.sidebar.button[-1].click().run()
    assert not panel.exception and not panel.error
    assert panel.metric[2].value == "1"
    panel.main.button[0].click().run()
    assert not panel.exception and not panel.error
    assert panel.metric[2].value == "0"
    assert panel.metric[1].value == "1"
