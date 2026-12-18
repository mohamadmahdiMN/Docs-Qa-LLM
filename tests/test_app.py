"""Tests for app.py using Streamlit's headless AppTest (no network calls)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import answer as ans
from src import limits

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def fast_startup(monkeypatch, tmp_path):
    """Skip heavy model/index loading and network checks; isolate the daily counter."""
    st.cache_resource.clear()
    monkeypatch.setattr("src.retrieve.warm_up", lambda: None)
    monkeypatch.setattr(
        "src.answer.health_check",
        lambda timeout=15: (True, "test provider reachable"),
    )
    monkeypatch.setattr(limits, "USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.setattr(limits, "_memory", {"date": None, "count": 0})
    monkeypatch.delenv("DAILY_QUESTION_LIMIT", raising=False)

PASSAGES = [
    {
        "source": "data/raw/tutorial/cors.md",
        "heading": "CORS",
        "text": "Use CORSMiddleware to enable CORS. Full passage one.",
        "score": 0.03,
    },
    {
        "source": "data/raw/tutorial/first-steps.md",
        "heading": "Run it",
        "text": "Run the server with fastapi dev. Full passage two.",
        "score": 0.02,
    },
]


def mock_pipeline(monkeypatch, passages=PASSAGES, answer_text="Use CORSMiddleware [1]."):
    calls = []

    def fake_answer(question):
        calls.append(question)
        return answer_text, [{"source": passages[0]["source"], "heading": passages[0]["heading"]}]

    monkeypatch.setattr("src.retrieve.retrieve", lambda question, k=5: passages)
    monkeypatch.setattr("src.answer.answer", fake_answer)
    return calls


def test_initial_page_has_layout_and_evaluation_table(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "never-show-this-key")
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "FastAPI Documentation Q&A"
    assert len(at.button) == 4  # Ask + 3 example buttons
    assert at.button[0].label == "Ask"
    assert len(at.button[1:]) == 3

    sidebar_markdown = "\n".join(m.value for m in at.sidebar.markdown)
    assert "How it works" in [h.value for h in at.sidebar.header]
    assert "Evaluation results" in [h.value for h in at.sidebar.header]
    assert "1. **Find passages.**" in sidebar_markdown
    assert "4. **Show sources.**" in sidebar_markdown
    assert "| Metric | Baseline | Final |" in sidebar_markdown
    assert "37/40 (92.5%)" in sidebar_markdown

    everything = "\n".join(
        [m.value for m in at.markdown]
        + [c.value for c in at.caption]
        + [b.label for b in at.button]
    )
    assert "never-show-this-key" not in everything


def test_normal_answer_shows_citations_and_full_source_text(monkeypatch):
    mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.text_input[0].input("How do I add CORS middleware?").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Use CORSMiddleware [1]." in m.value for m in at.markdown)
    expander = at.expander[0]
    assert expander.label == "Sources (1)"
    source_text = "\n".join(m.value for m in expander.markdown)
    assert "[1] cors.md — CORS" in source_text
    assert "Full passage one." in source_text


def test_example_button_asks_the_example_question(monkeypatch):
    calls = mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.button[1].click().run()
    assert not at.exception
    assert calls == ["How do I add CORS middleware to a FastAPI app?"]
    assert at.text_input[0].value == "How do I add CORS middleware to a FastAPI app?"
    assert any("Use CORSMiddleware [1]." in m.value for m in at.markdown)


def test_dont_know_uses_friendly_distinct_message(monkeypatch):
    monkeypatch.setattr("src.retrieve.retrieve", lambda question, k=5: PASSAGES)
    monkeypatch.setattr(
        "src.answer.answer",
        lambda question: (ans.DONT_KNOW, []),
    )
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.text_input[0].input("How do I bake a cake?").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.info) == 1
    assert "I don't know based on the documentation." in at.info[0].value
    assert "Try rephrasing" in at.info[0].value
    assert not at.expander


def test_llm_failure_shows_friendly_message_and_retrieved_passages(monkeypatch):
    def fail(question):
        raise ans.FatalLLMError("raw provider detail that must stay hidden")

    monkeypatch.setattr("src.retrieve.retrieve", lambda question, k=5: PASSAGES)
    monkeypatch.setattr("src.answer.answer", fail)

    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.text_input[0].input("How do I add CORS middleware?").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.warning) == 1
    assert "temporarily unavailable" in at.warning[0].value
    assert "raw provider detail" not in at.warning[0].value
    assert "raw provider detail" not in "\n".join(m.value for m in at.markdown)
    expander = at.expander[0]
    assert expander.label == "Retrieved passages (2)"
    source_text = "\n".join(m.value for m in expander.markdown)
    assert "cors.md — CORS" in source_text
    assert "Full passage one." in source_text
    assert "first-steps.md — Run it" in source_text
    assert "Full passage two." in source_text


def test_session_is_limited_to_ten_questions(monkeypatch):
    calls = mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.text_input[0].input("How do I add CORS middleware?").run()
    for _ in range(10):
        at.button[0].click().run()
        assert not at.exception
    assert len(calls) == 10
    assert "Questions asked this session: 10/10" in [c.value for c in at.caption]
    assert any("limit of 10 questions" in w.value for w in at.warning)

    # On the next rerun the input and buttons are disabled and no new call happens.
    at.run()
    assert len(calls) == 10
    assert at.button[0].disabled is True
    assert at.text_input[0].disabled is True
    assert any("limit of 10 questions" in w.value for w in at.warning)


def test_daily_cap_shows_passages_without_calling_llm(monkeypatch):
    monkeypatch.setenv("DAILY_QUESTION_LIMIT", "1")
    calls = mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()

    at.text_input[0].input("How do I add CORS middleware?").run()
    at.button[0].click().run()
    assert len(calls) == 1
    assert "Questions today (shared): 1/1" in [c.value for c in at.caption]

    at.text_input[0].input("How do I run the dev server?").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(calls) == 1  # the daily cap stopped the second LLM call
    assert any("shared daily limit of 1" in w.value for w in at.warning)
    expander = at.expander[0]
    assert expander.label == "Retrieved passages (2)"
    source_text = "\n".join(m.value for m in expander.markdown)
    assert "Full passage one." in source_text
    assert "Full passage two." in source_text


@pytest.mark.parametrize(
    "category,expected,status_label",
    [
        (
            "quota_or_rate_limit",
            "The free daily limit for AI answers has been reached. It resets daily. "
            "The matching passages are below.",
            "limit reached",
        ),
        (
            "overloaded",
            "The AI service is busy right now. Try again in a minute. "
            "The matching passages are below.",
            "unavailable",
        ),
        (
            "timeout",
            "The AI service is busy right now. Try again in a minute. "
            "The matching passages are below.",
            "unavailable",
        ),
        ("auth_or_key", "The AI answer service isn't responding.", "unavailable"),
        ("region_blocked", "The AI answer service isn't responding.", "unavailable"),
        ("model_not_found", "The AI answer service isn't responding.", "unavailable"),
        ("other", "The AI answer service isn't responding.", "unavailable"),
    ],
)
def test_llm_failure_message_matches_category(monkeypatch, category, expected, status_label):
    def fail(question):
        raise ans.LLMError(
            "raw provider detail that must stay hidden",
            category=category,
            status=429,
            provider_message="raw provider detail",
            elapsed_seconds=1.2,
        )

    monkeypatch.setattr("src.retrieve.retrieve", lambda question, k=5: PASSAGES)
    monkeypatch.setattr("src.answer.answer", fail)

    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.text_input[0].input("How do I add CORS middleware?").run()
    at.button[0].click().run()
    assert not at.exception
    warning_text = "\n".join(w.value for w in at.warning)
    assert expected in warning_text
    assert "raw provider detail" not in warning_text
    assert "raw provider detail" not in "\n".join(m.value for m in at.markdown)
    assert f"AI answer service: {status_label}" in [c.value for c in at.caption]
    assert at.expander[0].label == "Retrieved passages (2)"


def test_successful_answer_shows_reachable_status(monkeypatch):
    mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert "AI answer service: reachable" in [c.value for c in at.caption]
    at.text_input[0].input("How do I add CORS middleware?").run()
    at.button[0].click().run()
    assert not at.exception
    assert "AI answer service: reachable" in [c.value for c in at.caption]


def test_health_check_quota_shows_limit_message_and_status(monkeypatch):
    monkeypatch.setattr(
        "src.answer.health_check",
        lambda timeout=15: (False, "HTTP 429: quota exceeded"),
    )
    monkeypatch.setattr(
        ans,
        "get_llm_status",
        lambda: {
            "status": "limit reached",
            "category": "quota_or_rate_limit",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "http_status": 429,
            "elapsed_seconds": 1.0,
        },
    )
    calls = mock_pipeline(monkeypatch)

    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not at.exception
    warning_text = "\n".join(w.value for w in at.warning)
    assert (
        "The free daily limit for AI answers has been reached. It resets daily. "
        "The matching passages are below." in warning_text
    )
    assert "AI answer service: limit reached" in [c.value for c in at.caption]

    at.text_input[0].input("How do I add CORS middleware?").run()
    ask_button = next(button for button in at.button if button.label == "Ask")
    ask_button.click().run()
    assert not at.exception
    assert calls == []  # passages-only mode: no LLM call
    warning_text = "\n".join(w.value for w in at.warning)
    assert "free daily limit for AI answers" in warning_text
    assert "passages-only mode" in warning_text


def test_health_check_failure_switches_to_passages_only_mode(monkeypatch):
    monkeypatch.setattr(
        "src.answer.health_check",
        lambda timeout=15: (False, "raw provider detail that must stay hidden"),
    )
    calls = mock_pipeline(monkeypatch)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not at.exception
    assert any("passages-only mode" in w.value for w in at.warning)
    assert "raw provider detail" not in "\n".join(w.value for w in at.warning)

    at.text_input[0].input("How do I add CORS middleware?").run()
    ask_button = next(button for button in at.button if button.label == "Ask")
    ask_button.click().run()
    assert not at.exception
    assert calls == []  # no LLM call in passages-only mode
    assert any("passages-only mode" in w.value for w in at.warning)
    expander = at.expander[0]
    assert expander.label == "Retrieved passages (2)"
    source_text = "\n".join(m.value for m in expander.markdown)
    assert "Full passage one." in source_text
    assert "Full passage two." in source_text
