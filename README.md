# FastAPI Docs Q&A

A question-answering app that answers only from the FastAPI documentation, cites the passages it used, and says “I don’t know” when the docs don’t contain the answer.

**Live demo:** https://fastapi-docs-llm.streamlit.app/

![Answered question with cited sources](docs/screenshots/answer_1440.png)

## What it does

Ask a question about FastAPI and the app searches the bundled documentation, then answers using only the passages it found. Every answer shows the full cited passages beside it, so you can verify each claim yourself. If no matching passage contains the answer, it says “I don’t know based on the documentation” instead of guessing. If the AI service is unavailable or its free quota is used up, it still shows you the most relevant passages.

## How well it works

Measured on a 50-question test set (`eval/questions.jsonl`): 40 questions the docs can answer, 10 deliberately unanswerable ones. Baseline vs. final, from [`eval/experiments.md`](eval/experiments.md):

| Metric | Baseline | Final |
|---|---:|---:|
| Correct answers | 34/40 (85.0%) | 37/40 (92.5%) |
| Wrongly refused | 5/40 (12.5%) | 0/40 (0.0%) |
| Hallucination rate | 0/50 (0.0%) | 0/50 (0.0%) |
| Refusal accuracy | 10/10 (100.0%) | 10/10 (100.0%) |

One honest caveat: the 50 questions were scored automatically by an LLM judge (the same Gemini model used for answers), not by human raters, and the same 50 questions were used for every experiment — so read these figures as a small-sample comparison between versions, not as a guarantee for unseen questions. Full evidence: [`eval/BASELINE.md`](eval/BASELINE.md), [`eval/experiments.md`](eval/experiments.md), and the final results file [`eval/results_20261218_163055.json`](eval/results_20261218_163055.json).

## How it works

```mermaid
flowchart LR
    Q["Question"] --> S["Hybrid search<br/>embeddings + keyword (BM25)"]
    S --> P["Top 5 passages"]
    P --> L["LLM answer with citations<br/>only from those passages"]
    L --> D["Answer + cited passages<br/>shown side by side"]
```

- Your question is matched against the docs locally, by meaning (embeddings) and by exact technical terms (BM25 keyword search), then the two rankings are merged.
- Only the top passages are sent to the AI model, with instructions to use nothing else and to cite passages like `[1]`.
- The cited passages are displayed next to the answer so every claim can be checked.
- Failures are classified (quota, overloaded, timeout, auth, …), logged without secrets, and answered with a cause-specific message plus the passages.

## What I tried

Full log in [`eval/experiments.md`](eval/experiments.md); in short:

- Baseline diagnosis: all 5 wrong refusals were cases where the answer-bearing section ranked outside the top 5 — a retrieval problem, not a prompting problem.
- Looser prompt (“answer with partial info”) — **reverted**: wrong refusals fell but hallucinations appeared (0% → 2.0%) and correct answers did not improve.
- Retrieving more passages (k=5 → 8) — **reverted**: one question fixed, another regressed, correct stayed at 34/40.
- Retrieval V2 (merged tiny chunks, page title + heading in the indexed text, hybrid vector + BM25 search) — **kept**: correct 34/40 → 37/40, wrong refusals 5/40 → 0/40, hallucinations stayed 0.
- Smaller chunks (300 words) tied with the kept version and were not adopted — no gain for extra complexity.

## Tech stack

| Part | Used for | Local or API |
|---|---|---|
| sentence-transformers `multi-qa-MiniLM-L6-cos-v1` | Embeddings for meaning-based search | Local (free) |
| Chroma | Vector store for passage embeddings | Local (free) |
| BM25 (`rank-bm25`) | Keyword search for exact terms like `python-multipart` | Local (free) |
| Reciprocal Rank Fusion | Merges vector + keyword rankings | Local |
| Gemini API (`gemini-3.5-flash-lite`) | Writes the cited answer and acts as eval judge | API (free tier; Groq also supported in code) |
| Streamlit | Web interface | Local / hosted |
| Streamlit Community Cloud | Hosting for the live demo | Hosted (free) |

## Limitations

- Free API quota: when the daily free limit is reached, AI answers pause and only the matched passages are shown (a fallback model gets one try first).
- Coverage is only the FastAPI documentation — one documentation version, in English.
- Vague questions give weak results; precise questions work best.
- The test set is small (50 questions) and was scored by an LLM judge, not humans — see “How well it works”.
- Answers can still be wrong despite citations; the cited passages are there so a human can check.

## Run it locally

You need Python 3.11 or newer. Copy `.env.example` to `.env` and fill in your own free API key (see the example file — never commit `.env`).

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

On first start the app downloads the embedding model and builds the search index from `data/chunks.jsonl` (already in the repo), which takes a while on a slow connection. To rebuild everything from freshly downloaded docs instead (see [`data/README.md`](data/README.md)):

```powershell
python src/fetch_docs.py   # download FastAPI docs into data/raw/
python src/chunker.py      # rebuild data/chunks.jsonl
python src/index.py        # rebuild the Chroma index
```

Tests (no network, no API key needed):

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Evaluation (calls the real API, so it needs a key in `.env` and uses your free quota; questions are sent with a delay — see `delay_seconds` in the results files):

```powershell
python -m eval.run_eval                 # full run, writes eval/results_<timestamp>.json
python -m eval.run_eval --retry-errors  # re-run only errored questions from the latest results
python eval/fast_check.py --hybrid      # retrieval-only check, no answering LLM call
```

## Cost and deployment notes

The live demo runs on Streamlit Community Cloud (free tier) from this repository’s `main` branch (`app.py` entry point); API keys are provided through the app’s Secrets settings, never committed.

What would it cost on a paid API? Pricing checked on the official Gemini pricing page on **2026-12-18** ([ai.google.dev/gemini-api/docs/pricing](https://ai.google.dev/gemini-api/docs/pricing)): `gemini-3.5-flash-lite` Standard tier is free on the free tier, and $0.30 per 1M input tokens / $2.50 per 1M output tokens (including thinking tokens) on the paid tier.

Token use measured for this estimate (2026-12-18, using `tiktoken` cl100k as the counting method — Gemini’s own tokenizer differs slightly): building the prompt for the 50 evaluation questions averaged **1,703 input tokens per question** (question + top 5 passages), and the stored answers from the final evaluation run averaged **42 output tokens per question**. At the paid prices above that is roughly **$0.51 input + $0.11 output ≈ $0.62 per 1,000 questions**, before thinking tokens (output price includes them, but they were not recorded in the results files, so they are not measured here). On the free tier the same usage costs $0 within quota; quota exhaustion is handled by showing passages only.

## License

This project’s code is MIT-licensed — see [`LICENSE`](LICENSE). The FastAPI documentation in `data/raw/` (not included in this repo; see [`data/README.md`](data/README.md)) is used under the FastAPI project’s own license: [github.com/fastapi/fastapi/blob/master/LICENSE](https://github.com/fastapi/fastapi/blob/master/LICENSE).
