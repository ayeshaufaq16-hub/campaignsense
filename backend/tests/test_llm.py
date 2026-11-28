import httpx
import pytest

from campaignsense import llm


def _patch_client(monkeypatch, responses):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses.pop(0)

    real_client = httpx.Client
    monkeypatch.setattr(llm.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(llm, "RETRY_WAITS_S", [0.0, 0.0])
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return calls


def _text(t):
    return httpx.Response(200, json={"candidates": [{"content": {"role": "model",
                                                                  "parts": [{"text": t}]}}]})


def test_gemini_retries_on_503_then_runs_tool_loop(monkeypatch):
    tool_call = httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
        {"functionCall": {"name": "summarize_period", "args": {"days": 7}}}]}}]})
    calls = _patch_client(monkeypatch, [httpx.Response(503, text="busy"), tool_call, _text("done")])
    seen = []
    out = llm.GeminiProvider().run("sys", "user", lambda n, a: (seen.append((n, a)) or ("E1", {})))
    assert out == "done"
    assert seen == [("summarize_period", {"days": 7})]
    assert len(calls) == 3
    assert calls[0].headers["x-goog-api-key"] == "test-key"
    import json

    body = json.loads(calls[0].content)
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


def test_gemini_gives_up_after_retries(monkeypatch):
    _patch_client(monkeypatch, [httpx.Response(503, text="busy")] * 3)
    with pytest.raises(llm.LLMError, match="503"):
        llm.GeminiProvider().run("sys", "user", lambda n, a: ("E1", {}))


def test_gemini_blocked_answer_is_an_llm_error(monkeypatch):
    _patch_client(monkeypatch, [httpx.Response(200, json={"promptFeedback": {}})])
    with pytest.raises(llm.LLMError, match="no usable answer"):
        llm.GeminiProvider().run("sys", "user", lambda n, a: ("E1", {}))


def test_missing_key_and_daily_cap(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="not set"):
        llm.GeminiProvider()
    budget = llm.CallBudget(cap=1)
    budget.take()
    with pytest.raises(llm.LLMError, match="cap"):
        budget.take()
    assert llm.get_provider("offline") is None


def test_gemini_timeout_becomes_llm_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    real_client = httpx.Client
    monkeypatch.setattr(llm.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(llm.LLMError, match="ReadTimeout"):
        llm.GeminiProvider().run("sys", "user", lambda n, a: ("E1", {}))
