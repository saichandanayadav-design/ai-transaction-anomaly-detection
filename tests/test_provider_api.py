import json

import httpx
import pytest
from fastapi.testclient import TestClient

from risk.api import create_app
from risk.llm import Chat


@pytest.mark.parametrize("mode", ["approved", "unverified", "timeout"])
def test_provider_integration(tmp_path, mode):
    def respond(req):
        ctx = json.loads(json.loads(req.content)["messages"][1]["content"])
        assert set(ctx) == {"evidence", "introductions", "points"}
        if mode == "timeout":
            raise httpx.ConnectTimeout("provider unavailable")
        text = (
            " ".join([ctx["introductions"][1], *ctx["evidence"]])
            if mode == "approved"
            else "The customer committed fraud."
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"text": text})}}]}
        )

    chat = Chat("https://provider.invalid/chat", "", "example", httpx.MockTransport(respond))
    event = {
        "id": "sample",
        "timestamp": "2025-07-04T02:15:00Z",
        "amount": 1800.0,
        "median_30d": 80.0,
        "prior_hour": 9,
        "failed_logins": 3,
        "new_device": True,
        "cross_border": True,
    }
    with TestClient(create_app("sqlite:///" + str(tmp_path / "db"), chat)) as api:
        item = api.post("/transactions", json=event).json()
        assert item["source"] == ("llm" if mode == "approved" else "fallback")
        assert item["status"] == "pending" and item["risk_score"] == 100
        assert "committed fraud" not in api.get("/transactions").text
