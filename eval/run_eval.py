"""Run every question in eval/questions.jsonl through the answer system and score it.

Run from the project root:
    python -m eval.run_eval                 # full evaluation from scratch
    python -m eval.run_eval --retry-errors  # re-run only errored questions from the latest results file

Metrics (also written into the results file):
- Total / scored / errors. A failed answer call or failed judge call is recorded
  with status "error": it is never "wrong" and never a hallucination.
- Retrieval hit rate: for scored answerable questions, how often expected_source
  is among the retrieved top-k sources (k = TOP_K from src/answer.py).
- Answer-in-context rate: for scored answerable questions, an LLM judge checks
  whether the retrieved passages contain the key facts of the reference answer.
  This is stricter than source-level retrieval hit rate.
- Correctness (scored answerable only): an LLM judge compares the system answer
  with reference_answer and returns correct / partly / wrong.
  A refusal ("I don't know ...") on an answerable question counts as wrong
  without spending a judge call.
- Refusal accuracy: share of scored unanswerable questions correctly refused,
  and share of scored answerable questions wrongly refused.
- Hallucination rate (over scored questions): (answerable questions answered
  confidently but judged wrong) + (unanswerable questions answered instead of refused).
- All percentages are calculated over scored questions only.

Free-tier friendly: waits DELAY_SECONDS after each real (non-cached) LLM call,
answer() uses its local cache keyed by provider + model + question, and ask_llm()
already retries 429/5xx errors with exponential backoff (400/401/403 stop the
startup preflight immediately). Results are checkpoint-saved after every question.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `python eval/run_eval.py` works too, not only `-m`

from src.answer import (
    DONT_KNOW,
    LLMError,
    TOP_K,
    answer,
    ask_llm,
    build_prompt,
    cache_key,
    get_judge_model,
    get_settings,
    load_cache,
    preflight,
)
from src.retrieve import retrieve

# ---- Settings you can tune ----
# Wait after each real (non-cached) LLM call, to respect free rate limits.
# 4s works for Gemini Flash-Lite. For Groq's 8K tokens/min free limit, set
# EVAL_DELAY_SECONDS=20 in the environment before running.
DELAY_SECONDS = float(os.getenv("EVAL_DELAY_SECONDS", "4.0"))

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "questions.jsonl"
JUDGE_CACHE_FILE = EVAL_DIR / "judge_cache.json"  # judge verdicts, so reruns do not re-spend quota


def load_questions():
    with QUESTIONS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def judge_key(provider, model, question, answer_text):
    """Cache key for a judge verdict: same provider + model + question + answer = same verdict."""
    raw = f"{provider}\n{model}\n{question}\n{answer_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def context_key(provider, model, question, reference_answer, passages):
    """Cache key for an answer-in-context verdict: same passages + question + reference = same verdict."""
    context = "\n\n".join(
        f"{p['source']} | {p['heading']}\n{p['text']}" for p in passages
    )
    raw = f"{provider}\n{model}\n{question}\n{reference_answer}\n{context}"
    return "context:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_judge_cache():
    if not JUDGE_CACHE_FILE.exists():
        return {}
    try:
        return json.loads(JUDGE_CACHE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_judge_cache(cache):
    JUDGE_CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def judge(question, reference_answer, system_answer, provider, model, api_key):
    """Ask the judge model to grade one answer against the reference. Returns (verdict, raw_reply)."""
    prompt = f"""You are grading an answer about FastAPI documentation.

Question: {question}

Reference answer (ground truth): {reference_answer}

System answer to grade: {system_answer}

Reply with exactly one word:
- correct: the system answer gets the main point(s) of the reference right
- partly: the main point is partly right, but key detail is missing or there is a minor error
- wrong: the system answer is wrong, contradicts the reference, misses the main point, or refuses to answer

Your reply (one word only):"""
    raw = ask_llm(prompt, model, api_key, provider=provider).strip()
    match = re.search(r"\b(correct|partly|wrong)\b", raw.lower())
    if not match:
        # No usable verdict: this is a judge failure (status "error"), not a wrong answer.
        raise LLMError(f"Could not parse judge verdict from reply: {raw[:200]!r}")
    return match.group(1), raw


def severity(entry):
    """How bad is this scored result? Used only to pick the 5 worst failures to print."""
    if entry.get("status") == "error":
        return 0  # errors are not graded failures
    points = 0
    if entry["answerable"]:
        if entry["verdict"] == "wrong" and not entry["refused"]:
            points = 4  # confident hallucination
        elif entry["verdict"] == "wrong":
            points = 3  # wrong refusal
        elif entry["verdict"] == "partly":
            points = 2
        if points and entry["retrieval_hit"] is False:
            points += 1  # missed the expected source too
    elif not entry["refused"]:
        points = 4  # answered an unanswerable question
    return points


def evaluate_one(item, provider, answer_model, judge_model, api_key, judge_cache):
    """Run one question through answer() + retrieve(), then grade it."""
    entry = {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "expected_source": item["expected_source"],
        "reference_answer": item["reference_answer"],
        "status": "scored",  # becomes "error" if the answer or judge call fails
        "answer": "",
        "cited_sources": [],
        "retrieved_sources": [],
        "retrieval_hit": None,
        "answer_in_context": None,
        "context_judge_raw": None,
        "refused": False,
        "verdict": None,
        "hallucination": False,
        "judge_raw": None,
        "error": None,
    }

    found = retrieve(item["question"], k=TOP_K)
    entry["retrieved_sources"] = [
        {"source": r["source"], "heading": r["heading"], "score": round(r["score"], 3)}
        for r in found
    ]
    if item["answerable"]:
        entry["retrieval_hit"] = item["expected_source"] in [r["source"] for r in found]

    prompt = build_prompt(item["question"], found)
    cached = load_cache().get(cache_key(provider, answer_model, item["question"], prompt))
    answer_was_cached = bool(
        cached and cached.get("provider") == provider and cached.get("model") == answer_model
    )

    try:
        text, cited = answer(item["question"])  # uses the local answer cache when possible
    except Exception as error:  # keep going: one failed question should not kill the whole eval
        entry["status"] = "error"
        entry["error"] = f"answer: {type(error).__name__}: {error}"
        return entry

    entry["answer"] = text
    entry["cited_sources"] = cited
    if not answer_was_cached:
        time.sleep(DELAY_SECONDS)  # space out real LLM calls (retries already waited on errors)

    entry["refused"] = text.strip() == DONT_KNOW

    if not item["answerable"]:
        entry["hallucination"] = not entry["refused"]
        return entry

    # Check whether the reference answer's key facts were actually in the retrieved passages.
    ctx_key = context_key(provider, judge_model, item["question"], item["reference_answer"], found)
    if ctx_key in judge_cache:
        entry["answer_in_context"] = judge_cache[ctx_key]["verdict"] == "yes"
        entry["context_judge_raw"] = judge_cache[ctx_key]["raw"]
    else:
        try:
            ctx_verdict, ctx_raw = judge_context(
                item["question"], item["reference_answer"], found, provider, judge_model, api_key
            )
        except Exception as error:
            entry["status"] = "error"
            entry["error"] = f"context judge: {type(error).__name__}: {error}"
            return entry
        entry["answer_in_context"] = ctx_verdict == "yes"
        entry["context_judge_raw"] = ctx_raw
        judge_cache[ctx_key] = {"verdict": ctx_verdict, "raw": ctx_raw}
        save_judge_cache(judge_cache)
        time.sleep(DELAY_SECONDS)

    if entry["refused"]:
        entry["verdict"] = "wrong"  # refused an answerable question: wrong, no judge call needed
        entry["judge_raw"] = "refused (no judge call)"
        return entry

    key = judge_key(provider, judge_model, item["question"], entry["answer"])
    if key in judge_cache:  # already judged in an earlier run: reuse, spend no quota
        entry["verdict"] = judge_cache[key]["verdict"]
        entry["judge_raw"] = judge_cache[key]["raw"]
        return entry

    try:
        verdict, raw = judge(
            item["question"], item["reference_answer"], entry["answer"], provider, judge_model, api_key
        )
    except Exception as error:  # a failed judge call is an error for this question, not "wrong"
        entry["status"] = "error"
        entry["error"] = f"judge: {type(error).__name__}: {error}"
        return entry

    entry["verdict"] = verdict
    entry["judge_raw"] = raw
    judge_cache[key] = {"verdict": verdict, "raw": raw}
    save_judge_cache(judge_cache)
    time.sleep(DELAY_SECONDS)
    return entry


def judge_context(question, reference_answer, passages, provider, model, api_key):
    """Ask the judge whether the retrieved passages contain the reference answer's key facts."""
    numbered = "\n\n".join(
        f"[{i}] (source: {p['source']}; heading: {p['heading']})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    prompt = f"""You are checking whether retrieved documentation passages contain enough information to answer a question.

Question: {question}

Reference answer (ground truth): {reference_answer}

Retrieved passages:
{numbered}

Using ONLY the passages above (no outside knowledge), reply with exactly one word:
- yes: the passages contain the key facts needed to write the reference answer, even if worded differently
- no: any key fact needed for the reference answer is missing from the passages

Your reply (one word only):"""
    raw = ask_llm(prompt, model, api_key, provider=provider).strip()
    match = re.search(r"\b(yes|no)\b", raw.lower())
    if not match:
        raise LLMError(f"Could not parse context verdict from reply: {raw[:200]!r}")
    return match.group(1), raw


def summarize(entries, provider, answer_model, judge_model):
    """Compute and print metrics. Percentages use only scored questions (status != 'error')."""
    scored = [e for e in entries if e.get("status") != "error"]
    errors = [e for e in entries if e.get("status") == "error"]
    scored_answerable = [e for e in scored if e["answerable"]]
    scored_unanswerable = [e for e in scored if not e["answerable"]]

    hits = sum(1 for e in scored_answerable if e["retrieval_hit"])
    in_context = sum(1 for e in scored_answerable if e.get("answer_in_context"))
    counts = {v: sum(1 for e in scored_answerable if e["verdict"] == v) for v in ("correct", "partly", "wrong")}
    refused_un = sum(1 for e in scored_unanswerable if e["refused"])
    refused_ans = sum(1 for e in scored_answerable if e["refused"])
    hallucinated = sum(1 for e in scored if e["hallucination"])

    def rate(part, total):
        return part / total if total else None

    def pct(part, total):
        return f"{100 * part / total:.1f}%" if total else "n/a"

    summary = {
        "total": len(entries),
        "scored": len(scored),
        "errors": len(errors),
        "error_ids": [e["id"] for e in errors],
        "answerable_total": sum(1 for e in entries if e["answerable"]),
        "answerable_scored": len(scored_answerable),
        "unanswerable_total": sum(1 for e in entries if not e["answerable"]),
        "unanswerable_scored": len(scored_unanswerable),
        "retrieval_hits": hits,
        "retrieval_hit_rate": rate(hits, len(scored_answerable)),
        "answer_in_context_count": in_context,
        "answer_in_context_rate": rate(in_context, len(scored_answerable)),
        "correct": counts["correct"],
        "partly": counts["partly"],
        "wrong": counts["wrong"],
        "correct_rate": rate(counts["correct"], len(scored_answerable)),
        "partly_rate": rate(counts["partly"], len(scored_answerable)),
        "wrong_rate": rate(counts["wrong"], len(scored_answerable)),
        "unanswerable_refused": refused_un,
        "refusal_accuracy": rate(refused_un, len(scored_unanswerable)),
        "answerable_wrongly_refused": refused_ans,
        "false_refusal_rate": rate(refused_ans, len(scored_answerable)),
        "hallucinations": hallucinated,
        "hallucination_rate": rate(hallucinated, len(scored)),
    }

    print("\n================ EVAL SUMMARY ================")
    print(f"Provider: {provider} | answer model: {answer_model} | judge model: {judge_model}")
    print(f"Total: {summary['total']} | Scored: {summary['scored']} | Errors: {summary['errors']}")
    print(
        f"Scored questions: {len(scored_answerable)} answerable, {len(scored_unanswerable)} unanswerable, "
        f"top-k = {TOP_K}"
    )
    print("\n| Metric | Count | Rate |")
    print("|---|---:|---:|")
    print(f"| Retrieval hit rate (answerable) | {hits}/{len(scored_answerable)} | {pct(hits, len(scored_answerable))} |")
    print(f"| Answer-in-context rate (answerable) | {in_context}/{len(scored_answerable)} | {pct(in_context, len(scored_answerable))} |")
    print(f"| Correct (answerable) | {counts['correct']}/{len(scored_answerable)} | {pct(counts['correct'], len(scored_answerable))} |")
    print(f"| Partly correct (answerable) | {counts['partly']}/{len(scored_answerable)} | {pct(counts['partly'], len(scored_answerable))} |")
    print(f"| Wrong (answerable) | {counts['wrong']}/{len(scored_answerable)} | {pct(counts['wrong'], len(scored_answerable))} |")
    print(f"| Refusal accuracy (unanswerable refused) | {refused_un}/{len(scored_unanswerable)} | {pct(refused_un, len(scored_unanswerable))} |")
    print(f"| Wrongly refused (answerable refused) | {refused_ans}/{len(scored_answerable)} | {pct(refused_ans, len(scored_answerable))} |")
    print(f"| Hallucination rate (all scored) | {hallucinated}/{len(scored)} | {pct(hallucinated, len(scored))} |")
    if errors:
        print(f"\nNOT A BASELINE: {len(errors)} error(s) ({', '.join(summary['error_ids'])}).")
        print("Fix them with:  python -m eval.run_eval --retry-errors")
    else:
        print("\n0 errors: this run can be used as a baseline.")
    return summary


def print_worst(entries, limit=5):
    scored = [e for e in entries if e.get("status") != "error"]
    worst = sorted(scored, key=lambda e: (-severity(e), e["id"]))
    worst = [e for e in worst if severity(e) > 0][:limit]
    print(f"\n================ {len(worst)} WORST FAILURES ================")
    for e in worst:
        label = e["verdict"] or ("answered-unanswerable" if e["hallucination"] else "unknown")
        print(f"\n[{e['id']}] verdict={label} retrieval_hit={e['retrieval_hit']} expected={e['expected_source']}")
        print(f"Q: {e['question']}")
        print(f"A: {' '.join(e['answer'].split())[:350]}")
        print(f"Ref: {' '.join(e['reference_answer'].split())[:250]}")
        print("Retrieved:")
        for i, r in enumerate(e["retrieved_sources"], start=1):
            score = f" [score {r['score']:.3f}]" if r.get("score") is not None else ""
            print(f"  [{i}] {r['source']} — {r['heading']}{score}")


def save_results(entries, stamp, completed, provider, answer_model, judge_model, summary=None, based_on=None):
    """Write the results file. Called after every question, so a killed run still leaves its partial results."""
    out_file = EVAL_DIR / f"results_{stamp}.json"
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "completed": completed,
        "provider": provider,
        "answer_model": answer_model,
        "judge_model": judge_model,
        "top_k": TOP_K,
        "delay_seconds": DELAY_SECONDS,
        "summary": summary,
        "results": entries,
    }
    if based_on:
        data["retried_from"] = based_on
    out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_file


def latest_results_file():
    """Newest results_*.json in eval/ (not recursive, so archived runs are never picked)."""
    files = list(EVAL_DIR.glob("results_*.json"))
    if not files:
        return None
    return max(files, key=lambda p: (p.stat().st_mtime, p.name))


def display_path(path):
    """Show a nice relative path when possible (tests may use a temp folder outside the project)."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def retry_errors(provider, answer_model, judge_model, api_key, judge_cache, stamp):
    """Re-run only questions whose status is 'error' in the latest results file, then merge."""
    previous_file = latest_results_file()
    if previous_file is None:
        raise SystemExit("No results file found. Run a full evaluation first:  python -m eval.run_eval")

    previous = json.loads(previous_file.read_text(encoding="utf-8"))
    prev_provider = previous.get("provider")
    prev_answer = previous.get("answer_model")
    prev_judge = previous.get("judge_model")
    if (prev_provider, prev_answer, prev_judge) != (provider, answer_model, judge_model):
        raise SystemExit(
            f"Cannot retry {previous_file.name}: it used provider={prev_provider!r}, "
            f"answer_model={prev_answer!r}, judge_model={prev_judge!r}; current settings are "
            f"provider={provider!r}, answer_model={answer_model!r}, judge_model={judge_model!r}. "
            "Use the same answer and judge models throughout; restore .env first."
        )

    questions = load_questions()
    entries = previous.get("results", [])
    present_ids = {e["id"] for e in entries}
    missing_ids = [q["id"] for q in questions if q["id"] not in present_ids]
    if missing_ids:
        raise SystemExit(
            f"{previous_file.name} is incomplete (missing {len(missing_ids)} question(s), "
            f"e.g. {missing_ids[:3]}). Run a full evaluation again instead of --retry-errors."
        )

    error_ids = [e["id"] for e in entries if e.get("status") == "error" or e.get("error")]
    if not error_ids:
        print(f"No errored questions in {previous_file.name}. Nothing to retry.")
        return None

    questions_by_id = {q["id"]: q for q in questions}
    print(
        f"Retrying {len(error_ids)} errored question(s) from {previous_file.name} "
        f"| provider={provider} | answer_model={answer_model} | judge_model={judge_model}"
    )

    for index, entry in enumerate(entries):
        if entry["id"] not in error_ids:
            continue
        new_entry = evaluate_one(
            questions_by_id[entry["id"]], provider, answer_model, judge_model, api_key, judge_cache
        )
        entries[index] = new_entry
        save_results(
            entries, stamp, False, provider, answer_model, judge_model, based_on=previous_file.name
        )
        grade = new_entry["status"] if new_entry["status"] == "error" else (
            new_entry["verdict"] or ("REFUSED-ok" if new_entry["refused"] else "ANSWERED-unanswerable")
        )
        print(f"[retry] {new_entry['id']}: {grade}", flush=True)

    summary = summarize(entries, provider, answer_model, judge_model)
    print_worst(entries)
    out_file = save_results(
        entries, stamp, True, provider, answer_model, judge_model,
        summary=summary, based_on=previous_file.name,
    )
    print(f"\nResults saved to {display_path(out_file)}")
    return out_file


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate the FastAPI docs Q&A system.")
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="re-run only questions with status 'error' in the latest results file and merge the results",
    )
    args = parser.parse_args()

    provider, answer_model, api_key = get_settings()
    judge_model = get_judge_model(provider)

    # Startup preflight: one tiny call per model before answering/evaluating anything.
    # Stops immediately on HTTP 400/401/403 (bad model/key or blocked region); retries only 429/5xx.
    try:
        preflight(provider, answer_model, api_key)
        if judge_model != answer_model:
            preflight(provider, judge_model, api_key)
    except LLMError as error:
        print(f"\nStartup preflight failed (no questions were evaluated):\n{error}", file=sys.stderr)
        sys.exit(1)

    retrieve("test", k=1)  # fail fast (with a clear message) if the index is missing

    judge_cache = load_judge_cache()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.retry_errors:
        retry_errors(provider, answer_model, judge_model, api_key, judge_cache, stamp)
        return

    questions = load_questions()
    print(
        f"Evaluating {len(questions)} questions | provider={provider} | answer_model={answer_model} "
        f"| judge_model={judge_model} | top-k={TOP_K} | delay={DELAY_SECONDS}s"
    )

    entries = []
    for i, item in enumerate(questions, start=1):
        entry = evaluate_one(item, provider, answer_model, judge_model, api_key, judge_cache)
        entries.append(entry)
        save_results(entries, stamp, False, provider, answer_model, judge_model)  # checkpoint

        if entry["status"] == "error":
            grade = f"ERROR ({entry['error'][:90]})"
        elif not entry["answerable"]:
            grade = "REFUSED-ok" if entry["refused"] else "ANSWERED-unanswerable"
        else:
            grade = entry["verdict"] or "unscored"
        print(f"[{i}/{len(questions)}] {entry['id']}: {grade}", flush=True)

    summary = summarize(entries, provider, answer_model, judge_model)
    print_worst(entries)

    out_file = save_results(
        entries, stamp, True, provider, answer_model, judge_model, summary=summary
    )
    print(f"\nResults saved to {display_path(out_file)}")


if __name__ == "__main__":
    main()
