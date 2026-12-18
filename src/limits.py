"""Shared daily question counter for the web app.

The limit is read from the DAILY_QUESTION_LIMIT environment variable
(default: 200). Set it to 0 for no daily limit.

The counter is stored in data/usage.json and keyed by the UTC date, so all
sessions on one running app share the same daily cap. On free hosting the
disk is temporary, so the count starts again if the app restarts.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USAGE_FILE = ROOT / "data" / "usage.json"

DEFAULT_DAILY_LIMIT = 200

_lock = threading.Lock()
_memory = {"date": None, "count": 0}


def daily_limit():
    """Return the configured daily cap. 0 means unlimited."""
    raw = (os.getenv("DAILY_QUESTION_LIMIT") or "").strip()
    if not raw:
        return DEFAULT_DAILY_LIMIT
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_DAILY_LIMIT


def _today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _read_file():
    """Read the saved counter, returning a fresh counter if the file is missing or old."""
    today = _today()
    if not USAGE_FILE.exists():
        return {"date": today, "count": 0}
    try:
        data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        count = int(data.get("count", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return {"date": today, "count": 0}
    if data.get("date") != today:
        return {"date": today, "count": 0}
    return {"date": today, "count": max(0, count)}


def _save_file(data):
    """Write the counter safely; fall back to memory if the disk is read-only."""
    global _memory
    _memory = data
    try:
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp_file = USAGE_FILE.with_suffix(".tmp")
        temp_file.write_text(json.dumps(data), encoding="utf-8")
        temp_file.replace(USAGE_FILE)
    except OSError:
        pass  # the in-memory counter still works for this process


def _current():
    """Return today's counter, loading it from disk once per UTC day."""
    global _memory
    today = _today()
    if _memory.get("date") != today:
        _memory = _read_file()
    return _memory


def usage_summary():
    """Return (used_today, limit) without changing the counter."""
    with _lock:
        data = _current()
    return data["count"], daily_limit()


def try_consume():
    """Reserve one question. Return (allowed, used_today, limit)."""
    limit = daily_limit()
    with _lock:
        data = _current()
        if limit and data["count"] >= limit:
            return False, data["count"], limit
        data["count"] += 1
        _save_file(data)
        return True, data["count"], limit
