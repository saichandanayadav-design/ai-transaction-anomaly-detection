import json

import httpx
import pytest

from risk.llm import Chat, GenerationError


def test_transport():
    def reply(req):
        assert req.url.host == "provider.invalid"
        assert json.loads(req.content)["messages"][-1]["role"] == "user"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"text": "A valid reply"})}}]},
        )

    chat = Chat("https://provider.invalid/chat", "", "example", httpx.MockTransport(reply))
    assert chat("write", {"topic": "test"}) == "A valid reply"


@pytest.mark.parametrize("case", ["timeout", "status", "broken", "schema", "missing", "extra"])
def test_bad_responses(case):
    def reply(req):
        if case == "timeout":
            raise httpx.ReadTimeout("timeout")
        if case == "status":
            return httpx.Response(429)
        if case == "broken":
            return httpx.Response(200, content=b"not JSON")
        if case == "missing":
            return httpx.Response(200, json={"choices": []})
        data = {"text": 5} if case == "schema" else {"text": "a", "extra": "untrusted"}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(data)}}]}
        )

    chat = Chat("https://provider.invalid/chat", "", "example", httpx.MockTransport(reply))
    with pytest.raises(GenerationError):
        chat("write", {})


def test_disabled_and_misconfigured(monkeypatch):
    for key in ("LLM_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert Chat.from_env() is None
    monkeypatch.setenv("LLM_URL", "http://provider.invalid")
    monkeypatch.setenv("LLM_MODEL", "example")
    with pytest.raises(ValueError):
        Chat.from_env()
