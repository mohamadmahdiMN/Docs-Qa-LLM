# BASELINE (2026-12-17)

- Results file: `eval/results_20261217_185506.json`
- Provider: `gemini` (Groq is blocked from this network with HTTP 403)
- Answer model: `gemini-3.5-flash-lite`
- Judge model: `gemini-3.5-flash-lite`
- Status: **completed, 50/50 scored, 0 errors**
- Note: question `q025` first failed with a dropped connection, then was re-run with
  `python -m eval.run_eval --retry-errors` and judged correct. Only that question was re-run.

All percentages are over scored questions (50/50 here). Answer correctness and refusal
metrics use the 40 answerable / 10 unanswerable split.

| Metric | Count | Rate |
|---|---:|---:|
| Retrieval hit rate (answerable) | 39/40 | 97.5% |
| Answer-in-context rate (answerable) | 34/40 | 85.0% |
| Correct (answerable) | 34/40 | 85.0% |
| Partly correct (answerable) | 1/40 | 2.5% |
| Wrong (answerable) | 5/40 | 12.5% |
| Refusal accuracy (unanswerable refused) | 10/10 | 100.0% |
| Wrongly refused (answerable refused) | 5/40 | 12.5% |
| Hallucination rate (all scored) | 0/50 | 0.0% |

`eval/baseline_answer_in_context.json` stores the per-question answer-in-context verdicts
(computed with the same judge model from the saved baseline contexts: 34 yes, 6 no).

## 5 worst failures

All 5 are wrong refusals on answerable questions. After printing the full top-5 chunks and
checking the reference-answer facts programmatically and by reading, **all 5 are Type A
(answer absent from the retrieved chunks)**, even though 4 of 5 retrieved the right source file:

1. `q020` — `Union` / `anyOf` / "different models" absent from top-5 (expected file not retrieved).
   Answer-bearing chunk: `extra-models.md#6` (heading `` `Union` or `anyOf` ``, 77 words).
2. `q011` — `python-multipart` absent from top-5 (only `multipart/form-data` appears).
   Answer-bearing chunk: `request-files.md#0` (heading `Request Files`, 44 words).
3. `q013` — `hyphen` and `convert_underscores` absent from top-5.
   Answer-bearing chunk: `header-params.md#1` (heading `Automatic conversion`, 154 words).
4. `q022` — `UUID`, `datetime`, `Decimal` absent from top-5.
   Answer-bearing chunk: `extra-data-types.md#1` (heading `Other data types`, 266 words).
5. `q027` — `notify` and the "your app calls their app instead of users calling your API" explanation
   absent from top-5. Answer-bearing chunk: `openapi-webhooks.md#0` (heading `OpenAPI Webhooks`, 75 words).

Diagnosis: source-level retrieval hit rate (39/40) hid section-level retrieval misses. The
answer-bearing chunk existed in the corpus for every one of the 5 questions, but was ranked out
of top-5. This points to retrieval / chunking experiments rather than prompt strictness.
