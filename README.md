# docs-qa

FastAPI Documentation Q&A: a Streamlit web app that answers questions about
FastAPI using only the bundled FastAPI documentation. It searches the docs with
hybrid vector + BM25 retrieval (V2), asks a free LLM provider for an answer that
cites passages like `[1]`, `[2]`, and shows the full cited passages.

## Features

- **Hybrid retrieval (V2):** local embeddings in Chroma plus BM25 keyword search,
  merged with Reciprocal Rank Fusion (RRF), top 5 passages.
- **Grounded answers:** the baseline prompt tells the model to use only the
  retrieved passages or reply `I don't know based on the documentation.`
- **Limits:** 10 questions per browser session plus a shared daily cap
  (`DAILY_QUESTION_LIMIT`, default 200, `0` = unlimited).
- **Health check:** on startup the app makes one tiny LLM call and logs whether
  the provider is reachable (never logs the key). If unreachable, it switches to
  a clear passages-only mode.
- **Classified AI failures:** every failed LLM try is logged with a category
  (`quota_or_rate_limit`, `overloaded`, `region_blocked`, `auth_or_key`,
  `model_not_found`, `timeout`, `other`), the HTTP status, a short provider
  message, and the elapsed seconds — never the API key or the prompt. Visitors
  see a cause-specific message for quota and busy/timeout failures, and the
  footer shows `AI answer service: reachable / limit reached / unavailable`
  from the last call. One answer call has a 30-second time budget (retries and
  fallback included); on quota/overloaded failures the optional fallback model
  (`LLM_FALLBACK_MODEL`) gets one try. Gemini's default fallback is
  `gemini-3.1-flash-lite`, taken from the official pricing docs (Standard Free
  Tier, checked 2026-12-18).
- **Clean startup:** the search index is rebuilt automatically on first start
  from `data/chunks.jsonl`; the embedding model is downloaded and cached
  automatically, with a loading message in the app.

## Project layout

- `src/` application code (answer pipeline, retrieval, index, daily limit)
- `data/` source chunks (`data/chunks.jsonl` is enough at runtime)
- `eval/` evaluation questions, results and scripts
- `tests/` automated tests
- `scripts/prepare_deploy.py` builds a clean deployment bundle in `build/streamlit-cloud/`

## Run locally

You need Python 3.11 or newer (deployment uses Python 3.12).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env`, set `LLM_PROVIDER`, `LLM_MODEL` and the matching free API key
(`GROQ_API_KEY`, or `GEMINI_API_KEY` when `LLM_PROVIDER=gemini`), then run:

```powershell
streamlit run app.py
```

The first start builds the local Chroma index from `data/chunks.jsonl` and
downloads the embedding model (`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`).
The app shows a loading message; this takes about 1-2 minutes on a fresh machine
(more if the model download is slow). Later starts reuse `data/chroma/`.

Regenerate the index manually if needed:

```powershell
python src/index.py
```

### Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `LLM_PROVIDER` | `groq` or `gemini` | `groq` |
| `LLM_MODEL` | Chat model name | provider default |
| `JUDGE_MODEL` | Model used by evaluation scripts | `LLM_MODEL` |
| `LLM_FALLBACK_MODEL` | One fallback try on quota/overloaded failures; empty disables it | provider default (`openai/gpt-oss-20b` / `gemini-3.1-flash-lite`) |
| `GROQ_API_KEY` | Free Groq API key (when provider is `groq`) | - |
| `GEMINI_API_KEY` | Free Gemini API key (when provider is `gemini`) | - |
| `DAILY_QUESTION_LIMIT` | Shared daily question cap; `0` means unlimited | `200` |

Never commit `.env` or `.streamlit/secrets.toml`. Only `.env.example` and
`.streamlit/secrets.toml.example` are committed.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
pytest
```

## Deploy for free on Streamlit Community Cloud

Streamlit Community Cloud is free and runs the existing Streamlit app unchanged.
It deploys from a **public GitHub repository** and runs on Debian Linux (Python
3.12 is the default). No paid plan is needed.

Official docs used:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management

### 1. Build the clean deployment bundle

```powershell
python scripts/prepare_deploy.py
```

This copies only runtime files into `build/streamlit-cloud/`:
`app.py`, `src/answer.py`, `src/index.py`, `src/limits.py`, `src/retrieve.py`,
`data/chunks.jsonl`, `eval/experiments.md`, `requirements.txt`, `README.md`,
`.env.example`, `.streamlit/secrets.toml.example` and `.gitignore`.
Tests, `data/raw/`, old evaluation results, caches and `data/chroma/` are excluded.
The bundle has `app.py` at its root, which is the entrypoint Community Cloud needs.

### 2. Push the bundle to a public GitHub repository

Create an empty public repository on GitHub first (for example `docs-qa`), then:

```powershell
cd build\streamlit-cloud
git init
git add .
git commit -m "Deploy docs-qa app"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/docs-qa.git
git push -u origin main
```

Check that the repository contains `app.py`, `requirements.txt` and
`data/chunks.jsonl`, and does **not** contain `.env`, `secrets.toml` or caches.

### 3. Create the Streamlit Community Cloud app

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**.
3. When asked "Do you already have an app?", click **Yup, I have an app**.
4. Fill in **Repository** (`YOUR_GITHUB_USERNAME/docs-qa`), **Branch** (`main`),
   and **Main file path** (`app.py`).
5. Optional: choose a custom app URL (subdomain on `streamlit.app`).
6. Open **Advanced settings**:
   - **Python version:** choose **3.12** (matches the CPU PyTorch wheel pin in
     `requirements.txt`).
   - **Secrets:** paste the TOML below, replacing the key with your real free
     Groq key (or the Gemini equivalent from `.streamlit/secrets.toml.example`):

```toml
LLM_PROVIDER = "groq"
LLM_MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-20b"
GROQ_API_KEY = "your-free-groq-key"
DAILY_QUESTION_LIMIT = 200
# LLM_FALLBACK_MODEL = "gemini-3.1-flash-lite"  # optional; provider default used when unset
```

   Keep the keys at the top level (not inside a `[section]`) so Streamlit exposes
   them to the app as environment variables.
7. Click **Save**, then **Deploy**.

### 4. Check the logs

The first deploy installs packages (a few minutes). Then watch the app logs:

- `Loading embedding model: sentence-transformers/multi-qa-MiniLM-L6-cos-v1`
- `Search index missing or out of date; building it now...`
- `Done: 919 chunks stored in data/chroma/`
- `LLM health check: OK - groq model 'openai/gpt-oss-120b' is reachable.`

The footer status line should show `Questions today (shared): 0/200` and
`AI answer service: reachable`. If the health check fails, logs show
`LLM health check: FAILED - ...` plus one `LLM call failed ... category=...`
line per failed try (without the key), and the app shows a cause-specific
passages-only notice with a **Try again** button.

Expected startup time: about 1-2 minutes for the index build plus model
download on a fresh machine, after the Python dependencies install. Later
restarts reuse the cached model but rebuild the index because free hosting
disk is ephemeral.

### 5. Live checks

Ask these three questions in order and verify:

1. **"How do I add CORS middleware to a FastAPI app?"**
   - A concise answer containing `CORSMiddleware` and code with
     `app.add_middleware(CORSMiddleware, ...)`, plus citations like `[1]`.
   - A closed **Sources** expander under the answer containing
     `cors.md — CORS` and the full passage text; opening it shows the
     documentation excerpt.
2. **"How do I return a custom HTTP status code?"**
   - An answer explaining that you can set `status_code` on the path operation
     decorator (for example `status_code=status.HTTP_201_CREATED`) or return a
     `Response`/`JSONResponse` with `status_code` set, with citations like `[1]`.
   - A **Sources** expander listing the cited passage(s), such as
     `response-status-code.md — Response Status Code` or
     `response-change-status-code.md — Use case`, plus their full text.
3. **"How do I bake a chocolate cake?"**
   - A blue info box: **"I don't know based on the documentation."** with the
     suggestion to rephrase or ask another FastAPI topic.
   - No sources expander, and the session counter increases by 1.

After each question the caption updates immediately:
`Questions asked this session: N/10` and the sidebar
`Questions today (shared): N/200`. Ask 10 questions in one browser session to
see the session limit disable the input and Ask button; set
`DAILY_QUESTION_LIMIT` low in Secrets to test the shared cap (it shows
retrieved passages instead of calling the AI).

### Updating secrets or code

- Secrets: **app settings -> Secrets**, edit and save; the app restarts.
- Code: push to the GitHub repo; Community Cloud redeploys automatically.
- Free apps go to sleep after inactivity and restart on the next visit. Because
  the free disk is temporary, `data/usage.json` and `data/chroma/` reset on
  restart (the index rebuilds automatically; today's daily counter starts over).

## Data source

The documents in `data/raw/` are the English Markdown docs of the
[FastAPI](https://github.com/fastapi/fastapi) project (folder `docs/en/docs`).

- License: MIT, Copyright (c) 2018 Sebastián Ramírez.
  See https://github.com/fastapi/fastapi/blob/master/LICENSE
- The MIT license allows free use, copying and modification as long as the
  copyright and license notice are kept.
- Download them again with: `python src/fetch_docs.py`
  (the script prints the commit it used, the file count, the total word count and the 5 largest files).
