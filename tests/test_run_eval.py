"""Tests for eval/run_eval.py (no real network calls)."""
import json

import pytest

from eval import run_eval as ev
from src.answer import LLMError


def make_item(qid, answerable=True):
    return {
        "id": qid,
        "question": f"Question {qid}?",
        "reference_answer": "reference",
        "expected_source": "data/raw/x.md",
        "answerable": answerable,
    }


def make_entry(qid, answerable=True, status="scored", verdict="correct", refused=False, hallucination=False, hit=True, in_context=True):
    return {
        "id": qid,
        "question": f"Question {qid}?",
        "answerable": answerable,
        "expected_source": "data/raw/x.md",
        "reference_answer": "reference",
        "status": status,
        "answer": "" if status == "error" else ("I don't know based on the documentation." if refused else "answer [1]"),
        "cited_sources": [],
        "retrieved_sources": [{"source": "data/raw/x.md", "heading": "h"}],
        "retrieval_hit": hit if answerable else None,
        "answer_in_context": in_context if answerable and status == "scored" else None,
        "context_judge_raw": None,
        "refused": refused,
        "verdict": verdict if status == "scored" else None,
        "hallucination": hallucination,
        "judge_raw": None,
        "error": "answer: boom" if status == "error" else None,
    }


@pytest.fixture
def eval_env(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "DELAY_SECONDS", 0)
    monkeypatch.setattr(ev, "JUDGE_CACHE_FILE", tmp_path / "judge_cache.json")
    monkeypatch.setattr(ev, "retrieve", lambda q, k=5: [{"source": "data/raw/x.md", "heading": "h", "text": "t", "score": 0.9}])
    monkeypatch.setattr(ev, "load_cache", lambda: {})
    return tmp_path


def test_failed_answer_is_status_error_never_wrong_or_hallucination(eval_env, monkeypatch, capsys):
    item = make_item("q001", answerable=True)
    monkeypatch.setattr(ev, "answer", lambda q: (_ for _ in ()).throw(LLMError("HTTP 429 exhausted")))
    judge_called = []
    monkeypatch.setattr(ev, "judge", lambda *a, **k: judge_called.append(1))

    entry = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", {})
    assert entry["status"] == "error"
    assert entry["verdict"] is None
    assert entry["hallucination"] is False
    assert "HTTP 429 exhausted" in entry["error"]
    assert judge_called == []

    summary = ev.summarize([entry], "groq", "ans-model", "judge-model")
    assert summary["total"] == 1
    assert summary["scored"] == 0
    assert summary["errors"] == 1
    assert summary["error_ids"] == ["q001"]
    assert summary["correct_rate"] is None
    assert summary["hallucination_rate"] is None
    assert summary["retrieval_hit_rate"] is None
    out = capsys.readouterr().out
    assert "Total: 1 | Scored: 0 | Errors: 1" in out
    assert "NOT A BASELINE" in out


def test_failed_judge_is_status_error_not_wrong_or_hallucination(eval_env, monkeypatch):
    item = make_item("q002", answerable=True)
    monkeypatch.setattr(ev, "answer", lambda q: ("CORS answer [1].", [{"source": "data/raw/x.md", "heading": "h"}]))
    monkeypatch.setattr(ev, "judge_context", lambda *a, **k: ("yes", "yes"))
    monkeypatch.setattr(ev, "judge", lambda *a, **k: (_ for _ in ()).throw(LLMError("judge HTTP 503")))

    cache = {}
    entry = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", cache)
    assert entry["status"] == "error"
    assert entry["verdict"] is None
    assert entry["hallucination"] is False
    assert entry["error"].startswith("judge:")
    assert not any(not k.startswith("context:") for k in cache)  # no wrong verdict cached


def test_unparsable_judge_reply_is_error_not_wrong(eval_env, monkeypatch):
    monkeypatch.setattr(ev, "ask_llm", lambda *a, **k: "I am not sure")
    with pytest.raises(LLMError):
        ev.judge("q?", "ref", "answer", "groq", "judge-model", "key")


def test_judge_context_parses_yes_no_and_rejects_other(eval_env, monkeypatch):
    monkeypatch.setattr(ev, "ask_llm", lambda *a, **k: "Yes.")
    passages = [{"source": "data/raw/x.md", "heading": "h", "text": "t"}]
    assert ev.judge_context("q?", "ref", passages, "groq", "m", "k") == ("yes", "Yes.")
    monkeypatch.setattr(ev, "ask_llm", lambda *a, **k: "no")
    assert ev.judge_context("q?", "ref", passages, "groq", "m", "k")[0] == "no"
    monkeypatch.setattr(ev, "ask_llm", lambda *a, **k: "maybe")
    with pytest.raises(LLMError):
        ev.judge_context("q?", "ref", passages, "groq", "m", "k")


def test_context_judge_failure_is_error_not_wrong(eval_env, monkeypatch):
    item = make_item("q004", answerable=True)
    monkeypatch.setattr(ev, "answer", lambda q: ("answer [1].", [{"source": "data/raw/x.md", "heading": "h"}]))
    monkeypatch.setattr(ev, "judge_context", lambda *a, **k: (_ for _ in ()).throw(LLMError("context down")))
    entry = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", {})
    assert entry["status"] == "error"
    assert entry["verdict"] is None
    assert entry["error"].startswith("context judge:")
    assert entry["hallucination"] is False


def test_refused_answerable_gets_answer_in_context_metric(eval_env, monkeypatch):
    item = make_item("q005", answerable=True)
    monkeypatch.setattr(ev, "answer", lambda q: ("I don't know based on the documentation.", []))
    monkeypatch.setattr(ev, "judge_context", lambda *a, **k: ("yes", "yes"))
    entry = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", {})
    assert entry["status"] == "scored"
    assert entry["refused"] is True
    assert entry["verdict"] == "wrong"
    assert entry["answer_in_context"] is True  # fixture judge_context says yes
    summary = ev.summarize([entry], "groq", "ans-model", "judge-model")
    assert summary["answer_in_context_rate"] == 1.0


def test_scored_entry_judged_correct_and_cached(eval_env, monkeypatch):
    item = make_item("q003", answerable=True)
    monkeypatch.setattr(ev, "answer", lambda q: ("CORS answer [1].", [{"source": "data/raw/x.md", "heading": "h"}]))
    monkeypatch.setattr(ev, "judge_context", lambda *a, **k: ("yes", "yes"))
    calls = []

    def fake_judge(*args, **kwargs):
        calls.append(1)
        return "correct", "correct"

    monkeypatch.setattr(ev, "judge", fake_judge)
    cache = {}
    entry = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", cache)
    assert entry["status"] == "scored"
    assert entry["verdict"] == "correct"
    assert entry["hallucination"] is False
    assert entry["answer_in_context"] is True
    assert len(cache) == 2  # one context verdict + one correctness verdict
    assert ev.JUDGE_CACHE_FILE.exists()

    # Second call reuses the judge cache: no extra judge call.
    entry2 = ev.evaluate_one(item, "groq", "ans-model", "judge-model", "key", cache)
    assert entry2["verdict"] == "correct"
    assert len(calls) == 1


def test_unanswerable_answered_is_hallucination_only_when_scored(eval_env, monkeypatch):
    monkeypatch.setattr(ev, "answer", lambda q: ("Here is an answer [1].", [{"source": "data/raw/x.md", "heading": "h"}]))
    entry = ev.evaluate_one(make_item("q041", answerable=False), "groq", "ans-model", "judge-model", "key", {})
    assert entry["status"] == "scored"
    assert entry["refused"] is False
    assert entry["hallucination"] is True

    monkeypatch.setattr(ev, "answer", lambda q: (_ for _ in ()).throw(LLMError("down")))
    errored = ev.evaluate_one(make_item("q042", answerable=False), "groq", "ans-model", "judge-model", "key", {})
    assert errored["status"] == "error"
    assert errored["hallucination"] is False


def test_percentages_use_scored_only(eval_env, capsys):
    entries = [
        make_entry("q001", answerable=True, verdict="correct", hit=True, in_context=True),
        make_entry("q002", answerable=True, verdict="wrong", refused=False, hit=False, in_context=False),
        make_entry("q041", answerable=False, verdict=None, refused=False, hallucination=True),
        make_entry("q003", answerable=True, status="error"),
    ]
    summary = ev.summarize(entries, "groq", "ans-model", "judge-model")
    assert summary["total"] == 4
    assert summary["scored"] == 3
    assert summary["errors"] == 1
    assert summary["answerable_scored"] == 2
    assert summary["unanswerable_scored"] == 1
    assert summary["retrieval_hit_rate"] == 0.5
    assert summary["answer_in_context_rate"] == 0.5
    assert summary["correct_rate"] == 0.5
    assert summary["wrong_rate"] == 0.5
    assert summary["refusal_accuracy"] == 0.0
    assert summary["hallucination_rate"] == pytest.approx(1 / 3)  # error excluded from denominator
    out = capsys.readouterr().out
    assert "Total: 4 | Scored: 3 | Errors: 1" in out
    assert "NOT A BASELINE" in out


def test_zero_errors_reports_baseline_allowed(eval_env, capsys):
    entries = [make_entry("q001", answerable=True, verdict="correct")]
    summary = ev.summarize(entries, "groq", "ans-model", "judge-model")
    assert summary["errors"] == 0
    assert summary["correct_rate"] == 1.0
    assert "0 errors: this run can be used as a baseline." in capsys.readouterr().out


def setup_retry_files(tmp_path, monkeypatch, entries):
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(ev, "QUESTIONS_FILE", tmp_path / "questions.jsonl")
    monkeypatch.setattr(ev, "JUDGE_CACHE_FILE", tmp_path / "judge_cache.json")
    questions = [make_item("q001"), make_item("q002")]
    (tmp_path / "questions.jsonl").write_text(
        "\n".join(json.dumps(q) for q in questions), encoding="utf-8"
    )
    previous = tmp_path / "results_20260101_000000.json"
    previous.write_text(json.dumps({
        "completed": True,
        "provider": "groq",
        "answer_model": "ans-model",
        "judge_model": "judge-model",
        "results": entries,
    }), encoding="utf-8")
    return previous


def test_retry_errors_reruns_only_errors_and_merges(tmp_path, monkeypatch, capsys):
    previous = setup_retry_files(tmp_path, monkeypatch, [
        make_entry("q001", answerable=True, verdict="correct"),
        make_entry("q002", answerable=True, status="error"),
    ])
    retried_ids = []

    def fake_evaluate_one(item, provider, answer_model, judge_model, api_key, judge_cache):
        retried_ids.append(item["id"])
        return make_entry(item["id"], answerable=True, verdict="partly", hit=True)

    monkeypatch.setattr(ev, "evaluate_one", fake_evaluate_one)
    out_file = ev.retry_errors("groq", "ans-model", "judge-model", "key", {}, "20260101_000001")

    assert retried_ids == ["q002"]  # only the errored question was re-run
    assert out_file.name == "results_20260101_000001.json"
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["completed"] is True
    assert data["retried_from"] == previous.name
    assert data["provider"] == "groq"
    assert data["answer_model"] == "ans-model"
    assert data["judge_model"] == "judge-model"
    assert [e["id"] for e in data["results"]] == ["q001", "q002"]
    assert data["results"][0]["verdict"] == "correct"  # untouched scored entry kept
    assert data["results"][1]["verdict"] == "partly"   # errored entry replaced
    assert data["summary"]["total"] == 2
    assert data["summary"]["scored"] == 2
    assert data["summary"]["errors"] == 0
    out = capsys.readouterr().out
    assert "Results saved to" in out


def test_retry_errors_refuses_different_models(tmp_path, monkeypatch):
    setup_retry_files(tmp_path, monkeypatch, [
        make_entry("q001", answerable=True, verdict="correct"),
        make_entry("q002", answerable=True, status="error"),
    ])
    monkeypatch.setattr(ev, "evaluate_one", lambda *a, **k: pytest.fail("should not re-run"))
    with pytest.raises(SystemExit) as excinfo:
        ev.retry_errors("groq", "other-answer-model", "judge-model", "key", {}, "20260101_000001")
    assert "same answer and judge models" in str(excinfo.value)


def test_retry_errors_refuses_incomplete_results(tmp_path, monkeypatch):
    setup_retry_files(tmp_path, monkeypatch, [
        make_entry("q001", answerable=True, verdict="correct"),
    ])
    monkeypatch.setattr(ev, "evaluate_one", lambda *a, **k: pytest.fail("should not re-run"))
    with pytest.raises(SystemExit) as excinfo:
        ev.retry_errors("groq", "ans-model", "judge-model", "key", {}, "20260101_000001")
    assert "incomplete" in str(excinfo.value)
