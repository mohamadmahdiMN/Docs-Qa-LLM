"""Tests for the shared daily question counter (no network calls)."""
import json

from src import limits


def setup_limit(monkeypatch, tmp_path, value=None):
    monkeypatch.setattr(limits, "USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.setattr(limits, "_memory", {"date": None, "count": 0})
    if value is None:
        monkeypatch.delenv("DAILY_QUESTION_LIMIT", raising=False)
    else:
        monkeypatch.setenv("DAILY_QUESTION_LIMIT", str(value))


def test_default_limit_is_two_hundred(monkeypatch, tmp_path):
    setup_limit(monkeypatch, tmp_path)
    assert limits.daily_limit() == 200
    assert limits.usage_summary() == (0, 200)


def test_counter_increments_and_stops_at_limit(monkeypatch, tmp_path):
    setup_limit(monkeypatch, tmp_path, value=2)
    assert limits.try_consume() == (True, 1, 2)
    assert limits.try_consume() == (True, 2, 2)
    assert limits.try_consume() == (False, 2, 2)
    assert limits.usage_summary() == (2, 2)
    saved = json.loads(limits.USAGE_FILE.read_text(encoding="utf-8"))
    assert saved["count"] == 2


def test_zero_means_unlimited(monkeypatch, tmp_path):
    setup_limit(monkeypatch, tmp_path, value=0)
    for _ in range(3):
        allowed, _used, limit = limits.try_consume()
        assert allowed is True
        assert limit == 0


def test_counter_resets_on_a_new_day(monkeypatch, tmp_path):
    setup_limit(monkeypatch, tmp_path, value=2)
    limits.USAGE_FILE.write_text(json.dumps({"date": "2000-01-01", "count": 99}), encoding="utf-8")
    assert limits.usage_summary() == (0, 2)
    assert limits.try_consume() == (True, 1, 2)


def test_broken_file_is_ignored(monkeypatch, tmp_path):
    setup_limit(monkeypatch, tmp_path, value=5)
    limits.USAGE_FILE.write_text("{not valid json", encoding="utf-8")
    assert limits.try_consume() == (True, 1, 5)
