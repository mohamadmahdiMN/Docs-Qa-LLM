# Experiments log

All experiments use the same answer model (`gemini-3.5-flash-lite`), judge model
(`gemini-3.5-flash-lite`), 50-question evaluation set, and cache rules. Percentages use
scored questions only. A run is valid only when errors = 0. Keep rule: correct must go up,
hallucination stays 0–2%, and refusal accuracy stays >=90%.

Baseline: `eval/results_20261217_185506.json` (provider `gemini`).

| Experiment | Change | Why (linked to diagnosis) | Correct | Wrongly refused | Hallucination | Refusal accuracy | Answer-in-context | Retrieval hit | Errors | Decision | Results file |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Baseline | none | — | 34/40 (85.0%) | 5/40 (12.5%) | 0/50 (0.0%) | 10/10 (100.0%) | 34/40 (85.0%) | 39/40 (97.5%) | 0 | baseline | `eval/results_20261217_185506.json` |
| (a) Prompt: answer partial info when relevant, refuse only when nothing relevant | `build_prompt` refusal rule | Diagnosis showed all 5 refusals were Type A, but ordered experiment tested whether partial-context answers help and whether strict refusal can relax safely | 34/40 (85.0%) | 2/40 (5.0%) | 1/50 (2.0%) | 9/10 (90.0%) | 34/40 (85.0%) | 39/40 (97.5%) | 0 | **Reverted**: correct did not go up; q049 answered an unanswerable question | `eval/results_20261218_155011.json` |
| (b1) Retrieve k=5 → 8 | `TOP_K = 8` in `src/answer.py` | All 5 Type A failures had the answer-bearing chunk outside top-5; more passages could pull missed sections in | 34/40 (85.0%) | 2/40 (5.0%) | 0/50 (0.0%) | 10/10 (100.0%) | 35/40 (87.5%) | 39/40 (97.5%) | 0 | **Reverted**: correct tied (q011 fixed, but q002 dropped correct→partly); q022/q027 answered wrong, q020/q013 still refused | `eval/results_20261218_160020.json` |
| Retrieval V2 (hybrid + merged chunks + title/heading text, k=5) | V1 chunk merge + title/heading embedding text + V2 vector/BM25 RRF; baseline prompt and k=5 kept | Fast retrieval-only check selected V2 after V1/V3 comparison; targets section-level misses behind Type A refusals | 37/40 (92.5%) | 0/40 (0.0%) | 0/50 (0.0%) | 10/10 (100.0%) | 37/40 (92.5%) | 40/40 (100.0%) | 0 | **Kept**: correct +3 vs baseline; no wrong refusals, no hallucinations | `eval/results_20261218_163055.json` |

## Fast retrieval-only variants (saved time after stopping k=3)

The planned k=3 full run was stopped immediately when the plan changed; it was not
evaluated. `eval/fast_check.py` then measured answer-in-context on the 40 answerable
questions without calling the answering LLM. For baseline passages it reuses the cached
context-judge verdicts (`34/40`); for new variants it uses a generic programmatic keyword
check (IDF-weighted coverage of reference-answer terms plus technical identifiers). The
keyword-only check agrees with the baseline judge on `32/40`. Each check runs locally in
under a minute.

| Variant | Change | Why | Fast answer-in-context | Missed questions | Decision |
|---|---|---|---:|---|---|
| Fast baseline | exact baseline index/chunks, vector k=5 | Reference point for local retrieval checks | 34/40 (85.0%), cached judge (`32/40` keyword-only) | q004, q011, q013, q020, q022, q027 | baseline |
| V1 | Prepend page title + section heading before embedding and in BM25 text; merge chunks under 100 words into a same-file neighbor (repeatedly). Chunk size 500, overlap 80; 919 chunks; vector-only k=5 | Small section chunks (`extra-models.md#6`, `request-files.md#0`, `openapi-webhooks.md#0`) lacked surrounding context and title/heading words were not searchable | 35/40 (87.5%) | q003, q004, q013, q016, q020 | Candidate; fixed q011, q022, q027 but lost q003, q016 |
| V2 | V1 + hybrid vector + BM25 search with Reciprocal Rank Fusion (`RRF_K=60`, 30 candidates from each retriever), still k=5 | Exact technical terms (e.g. `python-multipart`, `convert_underscores`, `UUID`) are rare tokens that keyword BM25 can surface while vectors miss them | 36/40 (90.0%) | q003, q004, q016, q020 | **Best**: fixed q013 vs V1; selected for full eval |
| V3 | V2 + chunk size 300 words (overlap 80), same merge/title/heading/hybrid setup; 960 chunks | Test whether smaller chunks recover remaining 4 misses (>3 trigger) | 36/40 (90.0%) | q003, q004, q016, q020 | Tied V2 with identical misses; not chosen (extra index change/complexity, no gain) |

## Experiment details

- **(a) Prompt change — reverted.** Fewer wrong refusals (5 -> 2: q020 and q022 still refused; q013's mixed answer was judged wrong), but correct stayed 34/40. The relaxed wording caused 1 hallucination (q049, GraphQL subscriptions) and refusal accuracy dropped to 90.0%, exactly at the minimum threshold. Fails "correct must go up"; prompt restored to baseline.
- **(b1) k=8 — reverted.** Answer-in-context improved by one (q011: `request-files.md#0` entered ranks 6–8 and was answered correctly), but q002 dropped from correct to partly, so correct stayed 34/40. q022 and q027 were no longer refused but judged wrong; q020 and q013 remained refusals.
- **Retrieval V2 — kept.** Integrated into `src/chunker.py` (merge tiny chunks, store page title), `src/index.py` (embed title + heading + text), and `src/retrieve.py` (hybrid vector + BM25 with RRF). Added `rank-bm25==0.2.2` to `requirements.txt`, rebuilt `data/chunks.jsonl` (919 chunks) and the Chroma index, and confirmed `eval/fast_check.py --hybrid` reproduces `36/40 (90.0%)`. Full eval run once with the baseline prompt, k=5, and the same Gemini Flash-Lite answer/judge models: correct **34/40 → 37/40 (92.5%)**, wrongly refused **5/40 → 0/40**, hallucination **0/50 (0.0%)**, refusal accuracy **10/10 (100.0%)**, answer-in-context **34/40 → 37/40**, retrieval hit **39/40 → 40/40**, errors **0**. Meets the keep rule (correct up, hallucination 0–2%, refusal accuracy >=90%).
