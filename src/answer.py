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
BACKOFF_SECONDS = 5.0        # first wait (5s, 10s, 20s, 40s), doubling after each failed try
REQUEST_TIMEOUT = 60         # seconds to wait for one HTTP response
HEALTH_TIMEOUT = 15          # shorter timeout for the startup health check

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

# Official API endpoints (Groq API Reference and Gemini REST docs, checked 2026-12-17)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

load_dotenv(ROOT / ".env")  # reads .env if it exists; never overrides real environment variables


class LLMError(RuntimeError):
    """The LLM provider could not give us an answer."""


class FatalLLMError(LLMError):
    """A non-retryable error: bad request, bad key, or blocked region (HTTP 400/401/403)."""


class PreflightError(LLMError):
    """The startup check failed, so we stop before doing any real work."""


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


# ---- LLM call with retry and exponential backoff ----
# Retry ONLY rate limits (429) and temporary server errors (5xx).
# 400/401/403 (bad request, auth, blocked region) fail immediately with no retry.
def ask_llm(prompt, model, api_key, provider="groq"):
    wait = BACKOFF_SECONDS

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = call_provider(prompt, model, api_key, provider)
        except requests.RequestException as error:
            raise LLMError(f"Could not reach the {provider} API: {error}") from error

        status = response.status_code
        if status == 200:
            try:
                data = response.json()
            except ValueError as error:
                raise LLMError(f"{provider} API returned HTTP 200 but not valid JSON.") from error
            text = extract_text(provider, data)
            if not text:
                raise LLMError("The LLM returned an empty answer.")
            return text

        detail = error_detail(response)

        # Stop immediately on region/auth/request errors: retrying will not help.
        if status in (400, 401, 403):
            raise FatalLLMError(fatal_error_message(provider, model, status, detail))

        # Retry only rate limits and temporary server errors.
        if status == 429 or 500 <= status < 600:
            if attempt == MAX_ATTEMPTS:
                raise LLMError(
                    f"{provider} API still unavailable after {MAX_ATTEMPTS} attempts "
                    f"(HTTP {status}): {detail}"
                )
            print(
                f"{provider} API temporarily unavailable (HTTP {status}); "
                f"retrying in {wait:.0f} seconds (attempt {attempt + 1}/{MAX_ATTEMPTS})...",
                file=sys.stderr,
            )
            time.sleep(wait)
            wait *= 2
            continue

        # Any other 4xx (e.g. 404 wrong model name, 422) is not retryable either.
        raise FatalLLMError(fatal_error_message(provider, model, status, detail))

    raise LLMError(f"{provider} API failed without a response.")  # unreachable, keeps linters happy


# ---- Health check for hosting platforms (one tiny call, no retries) ----
def health_check(timeout=HEALTH_TIMEOUT):
    """Return (ok, message) after one tiny LLM call. The message never contains the key."""
    try:
        provider, model, api_key = get_settings()
    except SystemExit as error:
        return False, f"LLM settings problem: {error}"

    try:
        response = call_provider(
            "Reply with the single word: ok",
            model,
            api_key,
            provider,
            timeout=timeout,
        )
    except Exception as error:
        return False, f"{provider} model '{model}' is unreachable: {error}"

    if response.status_code != 200:
        detail = error_detail(response)
        return False, f"{provider} model '{model}' returned HTTP {response.status_code}: {detail}"

    try:
        text = extract_text(provider, response.json())
    except ValueError:
        return False, f"{provider} model '{model}' returned HTTP 200 but not valid JSON."
    if not text:
        return False, f"{provider} model '{model}' returned an empty reply."

    return True, f"{provider} model '{model}' is reachable."


# ---- Preflight: one tiny test call before any real work ----
def preflight(provider=None, model=None, api_key=None):
    """Make one tiny call. On failure, stop before answering/evaluating anything."""
    if provider is None or model is None or api_key is None:
        provider, model, api_key = get_settings()
    try:
        return ask_llm("Reply with the single word: ok", model, api_key, provider=provider)
    except LLMError as error:
        raise PreflightError(
            f"Preflight failed for {provider} model '{model}': {error}"
        ) from error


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

    text = ask_llm(prompt, model, api_key, provider=provider).strip()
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
