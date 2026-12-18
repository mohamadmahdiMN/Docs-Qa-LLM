"""Tests for src/answer.py (no real network calls)."""
import json
import logging

import pytest
import requests

from src import answer as ans


class FakeResponse:
    def __init__(self, status_code, data=None, text=""):
        self.status_code = status_code
        self._data = data
        self.text = text or (json.dumps(data) if data is not None else "")
        self.headers = {}

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


def groq_ok(text="ok"):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}]})


def clean_env(monkeypatch):
    for name in (
        "LLM_PROVIDER", "LLM_MODEL", "JUDGE_MODEL", "LLM_FALLBACK_MODEL", "GROQ_API_KEY",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_groq_with_answer_and_judge_models(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    provider, model, api_key = ans.get_settings()
    assert provider == "groq"
    assert model == "openai/gpt-oss-120b"
    assert api_key == "test-key"
    assert ans.get_judge_model(provider) == "openai/gpt-oss-20b"


def test_settings_are_swappable_to_gemini(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("JUDGE_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    provider, model, api_key = ans.get_settings()
    assert (provider, model, api_key) == ("gemini", "gemini-3.5-flash-lite", "gem-key")
    assert ans.get_judge_model(provider) == "gemini-3.5-flash-lite"


def test_missing_groq_key_stops_with_clear_message(monkeypatch):
    clean_env(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        ans.get_settings()
    assert "GROQ_API_KEY" in str(excinfo.value)


def test_cache_key_includes_provider_model_and_normalized_question():
    k1 = ans.cache_key("groq", "model-a", "How do I enable CORS?")
    assert k1 == ans.cache_key("groq", "model-a", "  how do i   enable cors? ")
    assert k1 != ans.cache_key("gemini", "model-a", "How do I enable CORS?")
    assert k1 != ans.cache_key("groq", "model-b", "How do I enable CORS?")
    assert k1 != "how do i enable cors?"  # legacy question-only key never matches
    # A different prompt (new instructions or new passages) must not reuse the old answer.
    p1 = ans.cache_key("groq", "model-a", "How do I enable CORS?", "prompt one")
    p2 = ans.cache_key("groq", "model-a", "How do I enable CORS?", "prompt two")
    assert p1 != p2
    assert p1 != k1


def test_ask_llm_groq_uses_official_endpoint_and_parses_reply(monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        return groq_ok("hello")

    monkeypatch.setattr(ans.requests, "post", fake_post)
    assert ans.ask_llm("hi", "openai/gpt-oss-120b", "test-key", provider="groq") == "hello"
    url, payload, headers = calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["messages"] == [{"role": "user", "content": "hi"}]


def test_ask_llm_gemini_uses_gemini_endpoint_when_selected(monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, headers, json))
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "hi there"}]}}]})

    monkeypatch.setattr(ans.requests, "post", fake_post)
    reply = ans.ask_llm("hello", "gemini-3.5-flash-lite", "gem-key", provider="gemini")
    assert reply == "hi there"
    url, headers, payload = calls[0]
    assert url.endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert headers["x-goog-api-key"] == "gem-key"
    assert payload["contents"][0]["parts"][0]["text"] == "hello"


@pytest.mark.parametrize("status", [400, 401, 403])
def test_ask_llm_4xx_region_or_auth_stops_immediately_without_retry(monkeypatch, status):
    calls, sleeps = [], []
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: calls.append(1) or FakeResponse(status, {"error": {"message": "blocked"}}),
    )
    monkeypatch.setattr(ans.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(ans.FatalLLMError) as excinfo:
        ans.ask_llm("hi", "openai/gpt-oss-120b", "test-key", provider="groq")
    assert len(calls) == 1
    assert sleeps == []
    assert f"HTTP {status}" in str(excinfo.value)


def test_403_message_explains_region_or_permission_and_uses_clear_detail(monkeypatch):
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: FakeResponse(403, {"error": {"message": "Access denied. Please check your network settings."}}),
    )
    with pytest.raises(ans.FatalLLMError) as excinfo:
        ans.ask_llm("hi", "openai/gpt-oss-120b", "test-key", provider="groq")
    message = str(excinfo.value)
    assert "network/region" in message
    assert "Access denied" in message


def test_ask_llm_retries_only_429_and_5xx_with_backoff_then_succeeds(monkeypatch):
    responses = [
        FakeResponse(429, {"error": {"message": "rate limited"}}),
        FakeResponse(503, {"error": {"message": "overloaded"}}),
        groq_ok("recovered"),
    ]
    calls, sleeps = [], []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(ans.requests, "post", fake_post)
    monkeypatch.setattr(ans.time, "sleep", lambda s: sleeps.append(s))
    assert ans.ask_llm("hi", "m", "k", provider="groq") == "recovered"
    assert len(calls) == 3
    assert sleeps == [ans.BACKOFF_SECONDS, ans.BACKOFF_SECONDS * 2]


def test_ask_llm_gives_up_after_max_attempts(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: calls.append(1) or FakeResponse(429, {"error": {"message": "limit"}}),
    )
    monkeypatch.setattr(ans.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "k", provider="groq")
    assert not isinstance(excinfo.value, ans.FatalLLMError)
    assert len(calls) == ans.MAX_ATTEMPTS
    assert len(sleeps) == ans.MAX_ATTEMPTS - 1


def test_preflight_wraps_failure_in_clear_message(monkeypatch):
    monkeypatch.setattr(ans, "ask_llm", lambda *a, **k: (_ for _ in ()).throw(ans.FatalLLMError("HTTP 403 blocked")))
    with pytest.raises(ans.PreflightError) as excinfo:
        ans.preflight("groq", "openai/gpt-oss-120b", "key")
    message = str(excinfo.value)
    assert "Preflight failed" in message
    assert "openai/gpt-oss-120b" in message
    assert "HTTP 403 blocked" in message


def test_health_check_success_reports_provider_without_key(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")
    monkeypatch.setattr(
        ans.requests,
        "post",
        lambda *a, **k: FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
    )
    ok, message = ans.health_check()
    assert ok is True
    assert "gemini" in message
    assert "gemini-3.5-flash-lite" in message
    assert "never-show-this-key" not in message


def test_health_check_failure_is_friendly_and_hides_key(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")

    def fail(*args, **kwargs):
        raise requests.ConnectionError("network down")

    monkeypatch.setattr(ans.requests, "post", fail)
    ok, message = ans.health_check()
    assert ok is False
    assert "unreachable" in message
    assert "never-show-this-key" not in message


def test_health_check_reports_missing_key_without_crashing(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    ok, message = ans.health_check()
    assert ok is False
    assert "GEMINI_API_KEY" in message


def test_answer_saves_success_keyed_by_provider_model_question_and_ignores_legacy_cache(monkeypatch, tmp_path):
    cache_file = tmp_path / "answer_cache.json"
    monkeypatch.setattr(ans, "CACHE_FILE", cache_file)
    legacy = {"how do i enable cors?": {"provider": "gemini", "model": "old", "answer": "OLD", "sources": []}}
    cache_file.write_text(json.dumps(legacy), encoding="utf-8")

    clean_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(ans, "retrieve", lambda q, k=5: [{"source": "data/raw/x.md", "heading": "h", "text": "t"}])
    monkeypatch.setattr(ans, "ask_llm", lambda *a, **k: "Use CORSMiddleware [1].")

    text, sources = ans.answer("How do I enable CORS?")
    assert text == "Use CORSMiddleware [1]."
    assert sources == [{"source": "data/raw/x.md", "heading": "h"}]

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    passages = [{"source": "data/raw/x.md", "heading": "h", "text": "t"}]
    prompt = ans.build_prompt("How do I enable CORS?", passages)
    key = ans.cache_key("groq", "openai/gpt-oss-120b", "How do I enable CORS?", prompt)
    assert key in saved
    assert saved[key]["provider"] == "groq"
    assert saved[key]["model"] == "openai/gpt-oss-120b"
    assert saved[key]["answer"] == "Use CORSMiddleware [1]."


def test_answer_does_not_cache_errors(monkeypatch, tmp_path):
    cache_file = tmp_path / "answer_cache.json"
    monkeypatch.setattr(ans, "CACHE_FILE", cache_file)
    clean_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(ans, "retrieve", lambda q, k=5: [{"source": "data/raw/x.md", "heading": "h", "text": "t"}])

    def boom(*args, **kwargs):
        raise ans.FatalLLMError("HTTP 403: region blocked")

    monkeypatch.setattr(ans, "ask_llm", boom)
    with pytest.raises(ans.LLMError):
        ans.answer("How do I enable CORS?")
    assert not cache_file.exists()  # no error text was saved


def test_network_exception_is_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(requests.ConnectionError("down")),
    )
    with pytest.raises(ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "k", provider="groq")
    assert excinfo.value.category == "other"
    assert excinfo.value.status is None
    assert len(calls) == 1


# ---- Failure classification, logging, fallback model, and time budget ----

@pytest.mark.parametrize(
    "status,detail,category,fatal",
    [
        (429, "Resource has been exhausted. Quota exceeded.", "quota_or_rate_limit", False),
        (503, "The service is unavailable. Try again later.", "overloaded", False),
        (504, "Gateway timeout. Deadline exceeded.", "timeout", False),
        (403, "Access denied. Your region is not supported.", "region_blocked", True),
        (401, "Invalid API key provided.", "auth_or_key", True),
        (404, "The model gemini-nope does not exist.", "model_not_found", True),
        (400, "Invalid parameter: temperature out of range.", "other", True),
    ],
)
def test_ask_llm_classifies_http_failures(monkeypatch, caplog, status, detail, category, fatal):
    calls, sleeps = [], []
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: calls.append(1) or FakeResponse(status, {"error": {"message": detail}}),
    )
    monkeypatch.setattr(ans.time, "sleep", lambda s: sleeps.append(s))
    caplog.set_level(logging.WARNING, logger="src.answer")

    with pytest.raises(ans.FatalLLMError if fatal else ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "never-log-this-key", provider="groq")

    error = excinfo.value
    assert error.category == category
    assert error.status == status
    assert error.provider_message == detail
    assert error.elapsed_seconds is not None
    assert "never-log-this-key" not in str(error)
    assert "never-log-this-key" not in caplog.text
    assert f"category={category}" in caplog.text
    assert f"status={status}" in caplog.text
    assert "elapsed=" in caplog.text
    assert detail[:30] in caplog.text
    if fatal:
        assert not isinstance(error, ans.LLMError) or isinstance(error, ans.FatalLLMError)
        assert len(calls) == 1
    else:
        assert not isinstance(error, ans.FatalLLMError)
        assert len(calls) == ans.MAX_ATTEMPTS


def test_ask_llm_timeout_exception_is_timeout_category(monkeypatch, caplog):
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("timed out after 30s")),
    )
    caplog.set_level(logging.WARNING, logger="src.answer")
    with pytest.raises(ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "never-log-this-key", provider="groq")
    error = excinfo.value
    assert error.category == "timeout"
    assert error.status is None
    assert "category=timeout" in caplog.text
    assert "never-log-this-key" not in caplog.text
    assert "never-log-this-key" not in str(error)


def test_get_fallback_model_defaults_and_overrides(monkeypatch):
    clean_env(monkeypatch)
    assert ans.get_fallback_model("gemini", "gemini-3.5-flash-lite") == "gemini-3.1-flash-lite"
    assert ans.get_fallback_model("gemini", "gemini-3.1-flash-lite") is None
    assert ans.get_fallback_model("groq", "openai/gpt-oss-120b") == "openai/gpt-oss-20b"
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "custom-model")
    assert ans.get_fallback_model("gemini", "gemini-3.5-flash-lite") == "custom-model"
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    assert ans.get_fallback_model("gemini", "gemini-3.5-flash-lite") is None
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    assert ans.get_fallback_model("gemini", "gemini-3.5-flash-lite") is None


def gemini_ok(text="fallback answer"):
    return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def test_ask_llm_uses_fallback_once_after_quota(monkeypatch):
    calls, sleeps = [], []
    responses = [
        FakeResponse(429, {"error": {"message": "Resource exhausted. Quota exceeded.", "status": "RESOURCE_EXHAUSTED"}}),
        gemini_ok(),
    ]

    def fake_post(url, **kwargs):
        calls.append(url)
        return responses.pop(0)

    monkeypatch.setattr(ans.requests, "post", fake_post)
    monkeypatch.setattr(ans.time, "sleep", lambda s: sleeps.append(s))
    reply = ans.ask_llm(
        "hi", "gemini-3.5-flash-lite", "k", provider="gemini",
        fallback_model="gemini-3.1-flash-lite",
    )
    assert reply == "fallback answer"
    assert len(calls) == 2
    assert calls[1].endswith("/models/gemini-3.1-flash-lite:generateContent")
    assert sleeps == []  # quota goes straight to the fallback, no wasted retries
    assert ans.get_llm_status()["status"] == "reachable"
    assert ans.get_llm_status()["model"] == "gemini-3.1-flash-lite"


def test_ask_llm_uses_fallback_once_after_overloaded(monkeypatch):
    models_seen = []
    responses = [
        FakeResponse(503, {"error": {"message": "service overloaded"}}),
        groq_ok("fallback reply"),
    ]

    def fake_post(url, json=None, headers=None, timeout=None):
        models_seen.append(json["model"])
        return responses.pop(0)

    monkeypatch.setattr(ans.requests, "post", fake_post)
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    reply = ans.ask_llm(
        "hi", "openai/gpt-oss-120b", "k", provider="groq",
        fallback_model="openai/gpt-oss-20b",
    )
    assert reply == "fallback reply"
    assert models_seen == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_ask_llm_does_not_use_fallback_for_auth_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: calls.append(1) or FakeResponse(401, {"error": {"message": "Invalid API key"}}),
    )
    with pytest.raises(ans.FatalLLMError) as excinfo:
        ans.ask_llm("hi", "m", "k", provider="groq", fallback_model="openai/gpt-oss-20b")
    assert excinfo.value.category == "auth_or_key"
    assert len(calls) == 1


def test_ask_llm_fallback_failure_surfaces_last_category(monkeypatch):
    responses = [
        FakeResponse(503, {"error": {"message": "overloaded"}}),
        FakeResponse(429, {"error": {"message": "Resource exhausted. Quota exceeded."}}),
    ]

    def fake_post(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(ans.requests, "post", fake_post)
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    with pytest.raises(ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "k", provider="groq", fallback_model="openai/gpt-oss-20b")
    assert excinfo.value.category == "quota_or_rate_limit"
    assert excinfo.value.status == 429
    status = ans.get_llm_status()
    assert status["status"] == "limit reached"
    assert status["model"] == "openai/gpt-oss-20b"


def test_ask_llm_respects_time_budget(monkeypatch):
    monkeypatch.setattr(ans, "LLM_TIME_BUDGET_SECONDS", 3.0)
    clock = [1000.0]
    timeouts, calls = [], []

    def fake_post(*args, **kwargs):
        calls.append(1)
        timeouts.append(kwargs.get("timeout"))
        return FakeResponse(503, {"error": {"message": "overloaded"}})

    monkeypatch.setattr(ans.requests, "post", fake_post)
    monkeypatch.setattr(ans.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ans.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    with pytest.raises(ans.LLMError) as excinfo:
        ans.ask_llm("hi", "m", "k", provider="groq")

    assert excinfo.value.category == "overloaded"
    assert len(calls) == 2  # t=0 fail, sleep 1s, t=1 fail, sleep 2s -> budget spent, no third try
    assert clock[0] - 1000.0 <= 3.0
    assert timeouts and max(timeouts) <= 3.0


def test_get_llm_status_reflects_last_call(monkeypatch):
    monkeypatch.setattr(ans.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: FakeResponse(429, {"error": {"message": "Quota exceeded."}}),
    )
    with pytest.raises(ans.LLMError):
        ans.ask_llm("hi", "m", "k", provider="groq")
    status = ans.get_llm_status()
    assert status["status"] == "limit reached"
    assert status["category"] == "quota_or_rate_limit"
    assert status["http_status"] == 429

    monkeypatch.setattr(ans.requests, "post", lambda *a, **k: groq_ok("fine"))
    assert ans.ask_llm("hi", "m", "k", provider="groq") == "fine"
    status = ans.get_llm_status()
    assert status["status"] == "reachable"
    assert status["category"] is None


def test_health_check_tries_fallback_on_quota(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")
    responses = [
        FakeResponse(429, {"error": {"message": "Resource exhausted. Quota exceeded."}}),
        gemini_ok("ok"),
    ]
    monkeypatch.setattr(ans.requests, "post", lambda *a, **k: responses.pop(0))
    ok, message = ans.health_check()
    assert ok is True
    assert "gemini-3.1-flash-lite" in message
    assert "never-show-this-key" not in message
    assert ans.get_llm_status()["status"] == "reachable"


def test_health_check_quota_records_limit_reached(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    monkeypatch.setattr(
        ans.requests, "post",
        lambda *a, **k: FakeResponse(429, {"error": {"message": "Resource exhausted. Quota exceeded."}}),
    )
    ok, message = ans.health_check()
    assert ok is False
    assert "429" in message
    assert "never-show-this-key" not in message
    status = ans.get_llm_status()
    assert status["status"] == "limit reached"
    assert status["category"] == "quota_or_rate_limit"
