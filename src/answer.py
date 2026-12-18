"""Answer a question using only the FastAPI docs passages found by retrieve().

Use it from the project root:
    python -m src.answer "How do I enable CORS?"

Or from Python:
    from src.answer import answer, preflight
    preflight()  # one tiny startup call; stops early on bad key/region/model
    text, sources = answer("How do I enable CORS?")
    # text    -> the answer string (with citations like [1])
    # sources -> [{"source": "data/raw/...md", "heading": "..."}, ...] for the cited passages

Setup: copy .env.example to .env and set LLM_PROVIDER=groq, LLM_MODEL=openai/gpt-oss-120b,
JUDGE_MODEL=openai/gpt-oss-20b and GROQ_API_KEY. Get a free Groq key at
https://console.groq.com/keys . Run  python src/index.py  first, so the index exists.
"""
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.retrieve import retrieve

# ---- Settings you can tune ----
TOP_K = 5                    # how many passages to send to the LLM
MAX_ATTEMPTS = 5             # 1 try + 4 retries, only for 429 (rate limit) and 5xx (server) errors
BACKOFF_SECONDS = 1.0        # first wait (1s, 2s, 4s, 8s), doubling after each failed try
REQUEST_TIMEOUT = 60         # per-call HTTP cap; also bounded by the time budget below
HEALTH_TIMEOUT = 15          # shorter timeout for the startup health check
LLM_TIME_BUDGET_SECONDS = 30.0   # hard wall-clock budget for one answer call, retries and fallback included
FALLBACK_RESERVE_SECONDS = 10.0  # time held back for the single fallback-model try (capped at 35% of the budget)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = ROOT / "data" / "answer_cache.json"

DONT_KNOW = "I don't know based on the documentation."

# Model names and limits checked in the official Groq docs on 2026-12-17:
# https://console.groq.com/docs/models and https://console.groq.com/docs/rate-limits
# Free-plan chat models (per model): openai/gpt-oss-120b, openai/gpt-oss-20b,
# openai/gpt-oss-safeguard-20b, qwen/qwen3.8-27b.
# Default pair: 120B for answers, smaller 20B for judging (each has its own free daily quota).
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3.5-flash-lite",
}
DEFAULT_JUDGE_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite",
}
# One fallback try when the main model is quota-limited or overloaded.
# Gemini names checked in the official docs on 2026-12-18:
# https://ai.google.dev/gemini-api/docs/pricing (Standard Free Tier: "Free of charge"
# for gemini-3.5-flash-lite, gemini-3.1-flash-lite and gemini-3.6-flash) and
# https://ai.google.dev/gemini-api/docs/models (endpoint gemini-3.1-flash-lite).
# Limits are per model (https://ai.google.dev/gemini-api/docs/rate-limits), so a
# different free model can still answer when the main model's quota is exhausted.
DEFAULT_FALLBACK_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.1-flash-lite",
}

# Official API endpoints (Groq API Reference and Gemini REST docs, checked 2026-12-17)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

load_dotenv(ROOT / ".env")  # reads .env if it exists; never overrides real environment variables

# Failure categories. These strings are logged and shown in tests; never put raw
# provider errors, prompts, or API keys in them.
CATEGORY_QUOTA_OR_RATE_LIMIT = "quota_or_rate_limit"
CATEGORY_OVERLOADED = "overloaded"
CATEGORY_REGION_BLOCKED = "region_blocked"
CATEGORY_AUTH_OR_KEY = "auth_or_key"
CATEGORY_MODEL_NOT_FOUND = "model_not_found"
CATEGORY_TIMEOUT = "timeout"
CATEGORY_OTHER = "other"


class LLMError(RuntimeError):
    """The LLM provider could not give us an answer.

    Carries safe classification details for logging and for the web UI:
    category, HTTP status, a short provider message, and elapsed seconds.
    It never carries the API key or the full request/prompt.
    """

    def __init__(
        self,
        message,
        *,
        category=CATEGORY_OTHER,
        status=None,
        provider_message=None,
        elapsed_seconds=None,
        provider=None,
        model=None,
    ):
        super().__init__(message)
        self.category = category or CATEGORY_OTHER
        self.status = status
        self.provider_message = provider_message
        self.elapsed_seconds = elapsed_seconds
        self.provider = provider
        self.model = model


class FatalLLMError(LLMError):
    """A non-retryable error: bad request, bad key, or blocked region (HTTP 400/401/403)."""


class PreflightError(LLMError):
    """The startup check failed, so we stop before doing any real work."""


# Last completed LLM call outcome, process-wide. The web app shows this as
# "AI answer service: reachable / limit reached / unavailable".
_last_call_status = {
    "status": "unknown",
    "category": None,
    "provider": None,
    "model": None,
    "http_status": None,
    "elapsed_seconds": None,
}


def get_llm_status():
    """Return a copy of the last LLM call status (never contains secrets)."""
    return dict(_last_call_status)


def _record_call_success(provider, model, elapsed_seconds):
    _last_call_status.update(
        status="reachable",
        category=None,
        provider=provider,
        model=model,
        http_status=200,
        elapsed_seconds=elapsed_seconds,
    )


def _record_call_failure(category, provider, model, status, elapsed_seconds):
    _last_call_status.update(
        status="limit reached" if category == CATEGORY_QUOTA_OR_RATE_LIMIT else "unavailable",
        category=category or CATEGORY_OTHER,
        provider=provider,
        model=model,
        http_status=status,
        elapsed_seconds=elapsed_seconds,
    )


# ---- Settings from environment variables (so the provider can be swapped) ----
def get_settings():
    """Return (provider, answer_model, api_key) from .env / environment variables."""
    provider = (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise SystemExit(
            f"LLM_PROVIDER={provider!r} is not supported. Use 'groq' (default) or 'gemini' in .env."
        )
    model = (os.getenv("LLM_MODEL") or "").strip() or DEFAULT_MODELS[provider]

    if provider == "groq":
        api_key = (os.getenv("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise SystemExit(
                "No Groq API key found. Set GROQ_API_KEY in .env. "
                "Get a free key at https://console.groq.com/keys"
            )
    else:
        api_key = (
            os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        if not api_key:
            raise SystemExit(
                "No Gemini API key found. Set GEMINI_API_KEY in .env. "
                "Get a free key at https://aistudio.google.com/apikey"
            )
    return provider, model, api_key


def get_judge_model(provider=None):
    """Return JUDGE_MODEL from .env, else LLM_MODEL, else the provider's default judge."""
    provider = provider or (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    return (
        (os.getenv("JUDGE_MODEL") or "").strip()
        or (os.getenv("LLM_MODEL") or "").strip()
        or DEFAULT_JUDGE_MODELS.get(provider, DEFAULT_MODELS[provider])
    )


def get_fallback_model(provider=None, model=None):
    """Return the optional fallback model, or None when fallback is off.

    LLM_FALLBACK_MODEL unset -> the provider default (a different free model).
    LLM_FALLBACK_MODEL="" -> disabled. Same name as the main model -> disabled.
    """
    provider = provider or (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    model = model or (os.getenv("LLM_MODEL") or "").strip() or DEFAULT_MODELS.get(provider, "")
    raw = os.getenv("LLM_FALLBACK_MODEL")
    if raw is not None:
        chosen = raw.strip()
        return chosen if chosen and chosen != model else None
    default = DEFAULT_FALLBACK_MODELS.get(provider, "")
    return default if default and default != model else None


# ---- Local cache: one JSON file, keyed by provider + model + question + prompt ----
def cache_key(provider, model, question, prompt=None):
    """Provider, model, question and the exact prompt must all match to reuse an answer."""
    normalized = " ".join(question.split()).lower()
    key = f"{provider} | {model} | {normalized}"
    if prompt is not None:
        # Any prompt or retrieval change makes a new prompt, so old answers are not reused.
        key += " | " + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return key


def load_cache():
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}  # a broken cache file is not fatal; it gets overwritten below


def save_cache(cache):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


# ---- Prompt ----
def build_prompt(question, passages):
    numbered = "\n\n".join(
        f"[{i}] (source: {p['source']}; heading: {p['heading']})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    return f"""Answer the question using ONLY the passages below.

Rules:
- Answer only using facts from the passages. Do not use any other knowledge.
- Cite the passages you used like this: [1], [2].
- If the passages do not contain the answer, reply with exactly this sentence and nothing else:
{DONT_KNOW}

Passages:
{numbered}

Question: {question}
"""


# ---- One HTTP call to the chosen provider (REST, using the requests library) ----
def call_provider(prompt, model, api_key, provider, timeout=REQUEST_TIMEOUT):
    """Send one chat request and return the raw requests.Response."""
    if provider == "groq":
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
        return requests.post(GROQ_URL, json=payload, headers=headers, timeout=timeout)

    if provider == "gemini":
        url = GEMINI_URL.format(model=model)
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        return requests.post(url, json=payload, headers=headers, timeout=timeout)

    raise SystemExit(f"LLM_PROVIDER={provider!r} is not supported. Use 'groq' or 'gemini'.")


def extract_text(provider, data):
    """Pull the answer text out of a Groq or Gemini JSON response."""
    if provider == "groq":
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        return (message.get("content") or "").strip()

    candidates = data.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    return "".join(part.get("text", "") for part in parts).strip()


def error_detail(response):
    """Get the provider's error message as a short readable string."""
    try:
        data = response.json()
        error = data.get("error", data)
        if isinstance(error, dict):
            return str(error.get("message") or error)[:300]
        return str(error)[:300]
    except ValueError:
        return response.text[:300]


_AUTH_HINTS = (
    "api key",
    "apikey",
    "unauthorized",
    "permission",
    "leaked",
    "invalid key",
    "expired key",
)
_REGION_HINTS = (
    "region",
    "country",
    "network",
    "location",
    "geograph",
    "not available in your",
    "unsupported country",
)


def classify_error(status, detail):
    """Classify one provider failure into a category string (see CATEGORY_* constants).

    Uses the HTTP status first, then short provider-message hints. The detail
    text is only inspected here; callers log a shortened, key-redacted copy.
    """
    text = (detail or "").lower()

    if status == 429 or "resource_exhausted" in text or "quota_exceeded" in text:
        return CATEGORY_QUOTA_OR_RATE_LIMIT
    if status == 402:  # payment required / depleted balance: a limit, not a bad request
        return CATEGORY_QUOTA_OR_RATE_LIMIT
    if status in (408, 504) or "deadline_exceeded" in text or "timed out" in text:
        return CATEGORY_TIMEOUT
    if "model_not_found" in text or (
        status in (400, 404)
        and "model" in text
        and any(hint in text for hint in ("not found", "does not exist", "no such model", "unknown model"))
    ):
        return CATEGORY_MODEL_NOT_FOUND
    if status == 404:
        return CATEGORY_MODEL_NOT_FOUND
    if status == 401:
        return CATEGORY_AUTH_OR_KEY
    if status == 403:
        if any(hint in text for hint in _AUTH_HINTS):
            return CATEGORY_AUTH_OR_KEY
        # In this app a bare 403 (for example "Access denied... network settings")
        # has historically meant a blocked region/network; key/permission
        # messages are caught by the hints above.
        return CATEGORY_REGION_BLOCKED
    if status == 400:
        if any(hint in text for hint in _REGION_HINTS):
            return CATEGORY_REGION_BLOCKED
        if any(hint in text for hint in _AUTH_HINTS):
            return CATEGORY_AUTH_OR_KEY
        return CATEGORY_OTHER
    if status is not None and 500 <= status < 600:
        return CATEGORY_OVERLOADED
    if "timeout" in text:
        return CATEGORY_TIMEOUT
    return CATEGORY_OTHER


def _redact(text, api_key=None):
    """Remove the API key if a provider message ever echoes it."""
    cleaned = str(text or "")
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[redacted]")
    return cleaned


def _short_provider_message(text, api_key=None, limit=200):
    """One-line, length-capped provider message that is safe to log."""
    cleaned = " ".join(_redact(text, api_key).split())[:limit].strip()
    return cleaned or "no provider message"


def _log_llm_failure(provider, model, category, status, provider_message, elapsed_seconds, api_key=None):
    """Log one failed HTTP try: category, status, short message, duration.

    Never logs the API key (redacted if echoed) and never logs the prompt
    or the full request.
    """
    elapsed = elapsed_seconds if elapsed_seconds is not None else 0.0
    line = (
        f"LLM call failed provider={provider} model={model} category={category} "
        f"status={status if status is not None else 'none'} elapsed={elapsed:.1f}s "
        f"provider_message={_short_provider_message(provider_message, api_key)!r}"
    )
    logger.warning(line)
    print(line, file=sys.stderr, flush=True)


def _is_retryable_status(status):
    return status == 429 or status == 408 or (status is not None and 500 <= status < 600)


def fatal_error_message(provider, model, status, detail):
    """Explain a non-retryable HTTP error in plain words."""
    name = provider.title()
    key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
    if status == 401:
        return (
            f"{name} API rejected the API key (HTTP 401): {detail} "
            f"Check {key_name} in .env."
        )
    if status == 403:
        return (
            f"{name} API denied access (HTTP 403): {detail} "
            "Likely cause: this network/region is blocked by the provider, or the API key lacks permission. "
            "Try another network and check your key in .env."
        )
    if status == 400:
        return (
            f"{name} API rejected the request (HTTP 400): {detail} "
            f"Likely cause: model '{model}' is wrong or not available to this account, "
            "or this region is not supported."
        )
    return f"{name} API error (HTTP {status}) for model '{model}': {detail}"


# ---- LLM call with retry, exponential backoff, and a hard time budget ----
# Retry ONLY rate limits (429), request timeouts (408), and temporary server
# errors (5xx). 400/401/403/404 (bad request, auth, blocked region, bad model)
# fail immediately with no retry. Every failed try is logged with its category,
# HTTP status, a short provider message, and how long that try took.
def _call_once(prompt, model, api_key, provider, timeout=REQUEST_TIMEOUT):
    """Send one HTTP request. Return the answer text or raise a categorized error."""
    started = time.monotonic()
    try:
        response = call_provider(prompt, model, api_key, provider, timeout=timeout)
    except requests.Timeout as error:
        elapsed = time.monotonic() - started
        detail = _redact(str(error), api_key)
        _log_llm_failure(provider, model, CATEGORY_TIMEOUT, None, detail, elapsed, api_key)
        raise LLMError(
            f"Could not reach the {provider} API: {detail}",
            category=CATEGORY_TIMEOUT,
            status=None,
            provider_message=detail,
            elapsed_seconds=elapsed,
            provider=provider,
            model=model,
        ) from error
    except requests.RequestException as error:
        elapsed = time.monotonic() - started
        detail = _redact(str(error), api_key)
        _log_llm_failure(provider, model, CATEGORY_OTHER, None, detail, elapsed, api_key)
        raise LLMError(
            f"Could not reach the {provider} API: {detail}",
            category=CATEGORY_OTHER,
            status=None,
            provider_message=detail,
            elapsed_seconds=elapsed,
            provider=provider,
            model=model,
        ) from error

    elapsed = time.monotonic() - started
    status = response.status_code
    if status == 200:
        try:
            data = response.json()
        except ValueError as error:
            detail = "response was not valid JSON"
            _log_llm_failure(provider, model, CATEGORY_OTHER, status, detail, elapsed, api_key)
            raise LLMError(
                f"{provider} API returned HTTP 200 but not valid JSON.",
                category=CATEGORY_OTHER,
                status=status,
                provider_message=detail,
                elapsed_seconds=elapsed,
                provider=provider,
                model=model,
            ) from error
        text = extract_text(provider, data)
        if not text:
            detail = "empty answer"
            _log_llm_failure(provider, model, CATEGORY_OTHER, status, detail, elapsed, api_key)
            raise LLMError(
                "The LLM returned an empty answer.",
                category=CATEGORY_OTHER,
                status=status,
                provider_message=detail,
                elapsed_seconds=elapsed,
                provider=provider,
                model=model,
            )
        return text

    detail = error_detail(response)
    category = classify_error(status, detail)
    _log_llm_failure(provider, model, category, status, detail, elapsed, api_key)
    if _is_retryable_status(status):
        raise LLMError(
            f"{provider} API returned HTTP {status}: {detail}",
            category=category,
            status=status,
            provider_message=detail,
            elapsed_seconds=elapsed,
            provider=provider,
            model=model,
        )
    # Any other status (400/401/402/403/404/422...) is not retryable.
    raise FatalLLMError(
        fatal_error_message(provider, model, status, detail),
        category=category,
        status=status,
        provider_message=detail,
        elapsed_seconds=elapsed,
        provider=provider,
        model=model,
    )


def _final_error(provider, message, cause, elapsed_seconds):
    """Build the final LLMError for a retry chain, keeping the last category/status."""
    return LLMError(
        message,
        category=cause.category,
        status=cause.status,
        provider_message=cause.provider_message,
        elapsed_seconds=elapsed_seconds,
        provider=provider,
        model=cause.model,
    )


def _ask_model_with_retries(prompt, model, api_key, provider, deadline, fallback_model=None):
    """Try one model with retries until the deadline (minus any fallback reserve)."""
    has_fallback = bool(fallback_model) and fallback_model != model
    reserve = min(FALLBACK_RESERVE_SECONDS, LLM_TIME_BUDGET_SECONDS * 0.35) if has_fallback else 0.0
    main_limit = deadline - reserve
    wait = BACKOFF_SECONDS
    attempt = 0
    last_error = None

    while attempt < MAX_ATTEMPTS:
        remaining = main_limit - time.monotonic()
        if remaining <= 0:
            if last_error is not None:
                raise last_error
            raise LLMError(
                f"{provider} API timed out within the {LLM_TIME_BUDGET_SECONDS:.0f}s time budget.",
                category=CATEGORY_TIMEOUT,
                status=None,
                provider_message="time budget exhausted before the first try",
                elapsed_seconds=time.monotonic() - (deadline - LLM_TIME_BUDGET_SECONDS),
                provider=provider,
                model=model,
            )
        attempt += 1
        try:
            return _call_once(
                prompt, model, api_key, provider,
                timeout=min(REQUEST_TIMEOUT, remaining),
            )
        except FatalLLMError:
            raise
        except LLMError as error:
            last_error = error
            if error.status is None:
                raise  # network exception: do not retry (same policy as before)
            if has_fallback and error.category in (CATEGORY_QUOTA_OR_RATE_LIMIT, CATEGORY_OVERLOADED):
                raise  # go straight to the fallback model; same-model retries waste the budget
            if attempt >= MAX_ATTEMPTS:
                raise _final_error(
                    provider,
                    f"{provider} API still unavailable after {MAX_ATTEMPTS} attempts "
                    f"(HTTP {error.status}): {error.provider_message}",
                    error,
                    time.monotonic() - (deadline - LLM_TIME_BUDGET_SECONDS),
                )
            if time.monotonic() + wait > main_limit:
                raise _final_error(
                    provider,
                    f"{provider} API still unavailable within the {LLM_TIME_BUDGET_SECONDS:.0f}s "
                    f"time budget (HTTP {error.status}): {error.provider_message}",
                    error,
                    time.monotonic() - (deadline - LLM_TIME_BUDGET_SECONDS),
                )
            print(
                f"{provider} API temporarily unavailable (HTTP {error.status}, "
                f"category={error.category}); retrying in {wait:.0f} seconds "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})...",
                file=sys.stderr,
            )
            time.sleep(wait)
            wait *= 2

    raise _final_error(
        provider,
        f"{provider} API still unavailable after {MAX_ATTEMPTS} attempts.",
        last_error,
        time.monotonic() - (deadline - LLM_TIME_BUDGET_SECONDS),
    )


def ask_llm(prompt, model, api_key, provider="groq", fallback_model=None):
    """Ask one model, retrying transient failures within a hard time budget.

    If fallback_model is set and the main model fails with a quota or
    overloaded error, the fallback model gets exactly one try with whatever
    time is left in the same budget. Records the last-call status either way.
    """
    started = time.monotonic()
    deadline = started + LLM_TIME_BUDGET_SECONDS
    try:
        text = _ask_model_with_retries(prompt, model, api_key, provider, deadline, fallback_model)
    except LLMError as error:
        can_fallback = (
            fallback_model
            and fallback_model != model
            and not isinstance(error, FatalLLMError)
            and error.category in (CATEGORY_QUOTA_OR_RATE_LIMIT, CATEGORY_OVERLOADED)
        )
        remaining = deadline - time.monotonic()
        if can_fallback and remaining > 0:
            try:
                text = _call_once(
                    prompt, fallback_model, api_key, provider,
                    timeout=min(REQUEST_TIMEOUT, remaining),
                )
            except LLMError as fallback_error:
                _record_call_failure(
                    fallback_error.category, provider, fallback_model,
                    fallback_error.status, fallback_error.elapsed_seconds,
                )
                raise fallback_error
            _record_call_success(provider, fallback_model, time.monotonic() - started)
            return text
        _record_call_failure(error.category, provider, model, error.status, error.elapsed_seconds)
        raise
    _record_call_success(provider, model, time.monotonic() - started)
    return text


# ---- Health check for hosting platforms (one tiny call, no retries) ----
def _health_failure_message(provider, model, error):
    if error.status is None:
        return f"{provider} model '{model}' is unreachable: {error.provider_message or error}"
    return f"{provider} model '{model}' returned HTTP {error.status}: {error.provider_message or ''}"


def health_check(timeout=HEALTH_TIMEOUT):
    """Return (ok, message) after one tiny LLM call. The message never contains the key.

    On a quota/overloaded failure the fallback model gets one tiny try too.
    """
    try:
        provider, model, api_key = get_settings()
    except SystemExit as error:
        _record_call_failure(CATEGORY_AUTH_OR_KEY, None, None, None, None)
        return False, f"LLM settings problem: {error}"

    fallback_model = get_fallback_model(provider, model)
    started = time.monotonic()
    try:
        _call_once("Reply with the single word: ok", model, api_key, provider, timeout=timeout)
    except LLMError as error:
        _record_call_failure(error.category, provider, model, error.status, error.elapsed_seconds)
        can_fallback = (
            fallback_model
            and fallback_model != model
            and not isinstance(error, FatalLLMError)
            and error.category in (CATEGORY_QUOTA_OR_RATE_LIMIT, CATEGORY_OVERLOADED)
        )
        if can_fallback:
            try:
                _call_once(
                    "Reply with the single word: ok", fallback_model, api_key, provider,
                    timeout=timeout,
                )
            except LLMError as fallback_error:
                _record_call_failure(
                    fallback_error.category, provider, fallback_model,
                    fallback_error.status, fallback_error.elapsed_seconds,
                )
                return False, _health_failure_message(provider, model, error)
            _record_call_success(provider, fallback_model, time.monotonic() - started)
            return True, f"{provider} model '{fallback_model}' is reachable."
        return False, _health_failure_message(provider, model, error)
    except Exception as error:  # unexpected local error; still never show the key
        _record_call_failure(CATEGORY_OTHER, provider, model, None, time.monotonic() - started)
        return False, f"{provider} model '{model}' is unreachable: {_redact(str(error), api_key)}"

    _record_call_success(provider, model, time.monotonic() - started)
    return True, f"{provider} model '{model}' is reachable."


# ---- Preflight: one tiny test call before any real work ----
def preflight(provider=None, model=None, api_key=None):
    """Make one tiny call. On failure, stop before answering/evaluating anything."""
    if provider is None or model is None or api_key is None:
        provider, model, api_key = get_settings()
    try:
        return ask_llm("Reply with the single word: ok", model, api_key, provider=provider)
    except LLMError as error:
        wrapped = PreflightError(f"Preflight failed for {provider} model '{model}': {error}")
        wrapped.category = error.category
        wrapped.status = error.status
        wrapped.provider_message = error.provider_message
        wrapped.elapsed_seconds = error.elapsed_seconds
        wrapped.provider = provider
        wrapped.model = model
        raise wrapped from error


# ---- Citations ----
def cited_sources(answer_text, passages):
    """Turn citations like [2] in the answer into source file + heading, in order of first mention."""
    if answer_text == DONT_KNOW:
        return []
    seen = []
    for match in re.finditer(r"\[(\d+)\]", answer_text):
        number = int(match.group(1))
        if 1 <= number <= len(passages):
            source = {"source": passages[number - 1]["source"], "heading": passages[number - 1]["heading"]}
            if source not in seen:
                seen.append(source)
    return seen


# ---- Main function ----
def answer(question):
    """Return (answer_text, cited_sources). Repeated questions are served from the local cache."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    provider, model, api_key = get_settings()
    passages = retrieve(question, k=TOP_K)
    prompt = build_prompt(question, passages)
    cache = load_cache()
    key = cache_key(provider, model, question, prompt)
    cached = cache.get(key)
    if cached and cached.get("provider") == provider and cached.get("model") == model:
        return cached["answer"], cached["sources"]

    text = ask_llm(
        prompt, model, api_key, provider=provider,
        fallback_model=get_fallback_model(provider, model),
    ).strip()
    if text.startswith(DONT_KNOW):  # enforce the exact wording, even if the model added more
        text = DONT_KNOW
    sources = cited_sources(text, passages)

    # Only successful answers reach this line, so error text is never cached.
    cache[key] = {"question": question, "provider": provider, "model": model, "answer": text, "sources": sources}
    save_cache(cache)
    return text, sources


def main():
    # Windows consoles can choke on emoji and non-English letters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Answer a question from the FastAPI docs (with citations).")
    parser.add_argument("question", help="your question, in quotes")
    args = parser.parse_args()

    try:
        preflight()  # startup check: stop early on a bad key, blocked region, or bad model
        text, sources = answer(args.question)
    except LLMError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    print(text)
    if sources:
        print("\nSources:")
        for source in sources:
            print(f"- {source['source']} — {source['heading']}")
    elif text != DONT_KNOW:
        print("\n(no citations found in the answer)", file=sys.stderr)


if __name__ == "__main__":
    main()
