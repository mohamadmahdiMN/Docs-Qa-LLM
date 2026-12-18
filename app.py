"""Streamlit web interface for the FastAPI documentation Q&A app.

Start it from the project root:
    streamlit run app.py

The app reuses src.answer.answer() and src.retrieve.retrieve(), so it shares the
same hybrid retrieval, prompt, local answer cache, and error handling as the CLI.
"""
import logging
import re
from pathlib import Path

import streamlit as st

from src import answer as ans
from src import limits
from src import retrieve as retrieval

ROOT = Path(__file__).resolve().parent
EXPERIMENTS_FILE = ROOT / "eval" / "experiments.md"
logger = logging.getLogger(__name__)

MAX_QUESTIONS = 10
EXAMPLES = [
    "How do I add CORS middleware to a FastAPI app?",
    "How do I create a dependency with Depends?",
    "How do I return a custom HTTP status code?",
]
LIMIT_MESSAGE = (
    "You have reached the limit of 10 questions for this session. "
    "Refresh the page to start a new session."
)
LLM_FALLBACK_MESSAGE = (
    "The AI answer service is temporarily unavailable right now. "
    "Here are the most relevant FastAPI documentation passages for your question:"
)
SEARCH_FALLBACK_MESSAGE = (
    "Sorry, the documentation search is unavailable right now. Please try again in a moment."
)
PASSAGES_ONLY_NOTICE = (
    "The AI answer service is not reachable right now, so the app is running in "
    "passages-only mode. Ask a question to see the most relevant FastAPI documentation passages."
)


def daily_cap_message(limit):
    return (
        f"The shared daily limit of {limit} questions has been reached. "
        "Here are the most relevant FastAPI documentation passages for your question. "
        "Please try again tomorrow."
    )


def log_line(message, level=logging.INFO):
    """Write to the server log without ever including an API key."""
    logger.log(level, message)
    print(message, flush=True)


def load_platform_secrets():
    """Load .streamlit/secrets.toml if present so top-level keys become env vars.

    Streamlit Community Cloud does this at server startup; calling it here also
    covers direct/headless runs and keeps the app's config in one place.
    """
    try:
        st.secrets.load_if_toml_exists()
    except Exception:
        pass  # no secrets file (for example local .env setup) is fine


@st.cache_resource(show_spinner=False)
def prepare_runtime():
    """Build the index (first start only) and load the embedding model once per process."""
    with st.spinner(
        "Loading the embedding model and preparing the FastAPI search index. "
        "The first start can take 1-2 minutes..."
    ):
        retrieval.warm_up()
    return True


@st.cache_resource(show_spinner=False)
def check_llm():
    """Run one tiny LLM health check and log the result; keep the key out of logs."""
    ok, message = ans.health_check()
    log_line(f"LLM health check: {'OK' if ok else 'FAILED'} - {message}")
    return {"ok": ok, "message": message}


def load_evaluation_table(path=EXPERIMENTS_FILE):
    """Read baseline and kept final results from eval/experiments.md as a Markdown table."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    header = None
    baseline = None
    final = None
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if header is not None and (baseline is not None or final is not None):
                break
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if header is None:
            if "Experiment" in cells and "Correct" in cells:
                header = cells
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        row = dict(zip(header, cells))
        name = row.get("Experiment", "")
        if name == "Baseline":
            baseline = row
        elif final is None and "**Kept**" in row.get("Decision", ""):
            final = row

    if not header or not baseline or not final:
        return None

    metrics = [
        "Correct",
        "Wrongly refused",
        "Hallucination",
        "Refusal accuracy",
        "Answer-in-context",
        "Retrieval hit",
    ]
    table = ["| Metric | Baseline | Final |", "|---|---:|---:|"]
    for metric in metrics:
        if metric in header:
            table.append(f"| {metric} | {baseline.get(metric, '—')} | {final.get(metric, '—')} |")
    return "\n".join(table)


def cited_passages(answer_text, sources, passages):
    """Match cited sources to their full retrieved passage text, keeping citation numbers."""
    if answer_text == ans.DONT_KNOW:
        return []

    number_by_source = {}
    for match in re.finditer(r"\[(\d+)\]", answer_text):
        number = int(match.group(1))
        if 1 <= number <= len(passages):
            passage = passages[number - 1]
            key = (passage["source"], passage["heading"])
            number_by_source.setdefault(key, number)

    result = []
    seen = set()
    for source in sources:
        key = (source["source"], source["heading"])
        if key in seen:
            continue
        seen.add(key)
        text = next(
            (
                p["text"]
                for p in passages
                if p["source"] == source["source"] and p["heading"] == source["heading"]
            ),
            "",
        )
        result.append(
            {
                "number": number_by_source.get(key),
                "source": source["source"],
                "heading": source["heading"],
                "text": text,
            }
        )
    return result


def ask_question(question, llm_ready=True):
    """Run the existing retrieve + answer pipeline and package a display-ready result."""
    try:
        passages = retrieval.retrieve(question, k=ans.TOP_K)
    except (Exception, SystemExit):
        # Never show raw errors in the UI.
        return {"kind": "error", "message": SEARCH_FALLBACK_MESSAGE, "passages": []}

    if not llm_ready:
        return {"kind": "passages_only", "message": PASSAGES_ONLY_NOTICE, "passages": passages}

    allowed, _used, limit = limits.try_consume()
    if not allowed:
        return {"kind": "cap", "message": daily_cap_message(limit), "passages": passages}

    try:
        answer_text, cited_sources = ans.answer(question)
    except (Exception, SystemExit):
        # Keep the retrieved documentation visible when the LLM is unavailable.
        return {"kind": "error", "message": LLM_FALLBACK_MESSAGE, "passages": passages}

    if answer_text == ans.DONT_KNOW:
        return {"kind": "dont_know", "answer": answer_text, "sources": []}

    return {
        "kind": "answer",
        "answer": answer_text,
        "sources": cited_passages(answer_text, cited_sources, passages),
    }


def show_sources(passages, title="Sources", expanded=False, show_citation_numbers=True):
    """Show full passage text for each source in an expandable section."""
    with st.expander(f"{title} ({len(passages)})", expanded=expanded):
        if not passages:
            st.caption("No passages were cited.")
            return
        for index, passage in enumerate(passages, start=1):
            number = passage.get("number") if show_citation_numbers else None
            label = f"[{number}] " if number else ""
            filename = Path(passage["source"]).name
            st.markdown(f"**{label}{filename} — {passage['heading']}**")
            st.markdown(passage["text"])
            if index < len(passages):
                st.divider()


def fill_example(question):
    """Button callback: put an example in the input box and ask it on the next run."""
    st.session_state.question_input = question
    st.session_state.auto_ask = True


def main():
    st.set_page_config(page_title="FastAPI Docs Q&A", page_icon="📚")
    load_platform_secrets()

    if "questions_used" not in st.session_state:
        st.session_state.questions_used = 0
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "auto_ask" not in st.session_state:
        st.session_state.auto_ask = False

    try:
        prepare_runtime()
    except (Exception, SystemExit) as error:
        log_line(f"Startup failed while preparing the search index: {error}", level=logging.ERROR)
        st.error("The documentation search could not start. Please check the app logs and try again.")
        st.stop()
        return

    llm_status = check_llm()
    llm_ready = bool(llm_status["ok"])
    used_today, daily_limit = limits.usage_summary()

    st.title("FastAPI Documentation Q&A")
    st.markdown(
        "Ask a question about FastAPI and get a concise answer with citations to the docs.  \n"
        "It answers only from the bundled FastAPI documentation."
    )
    if not llm_ready:
        st.warning(PASSAGES_ONLY_NOTICE)
    elif daily_limit and used_today >= daily_limit:
        st.warning(daily_cap_message(daily_limit))

    limit_reached = st.session_state.questions_used >= MAX_QUESTIONS
    question_value = st.text_input(
        "Your question",
        key="question_input",
        placeholder="Ask something about FastAPI...",
        disabled=limit_reached,
    )
    ask_clicked = st.button("Ask", type="primary", disabled=limit_reached)

    st.caption("Try an example:")
    example_columns = st.columns(3)
    for index, (column, example) in enumerate(zip(example_columns, EXAMPLES)):
        column.button(
            example,
            key=f"example_{index}",
            on_click=fill_example,
            args=(example,),
            disabled=limit_reached,
            width="stretch",
        )

    if st.session_state.auto_ask:
        st.session_state.auto_ask = False
        question_to_ask = (question_value or "").strip()
    elif ask_clicked:
        question_to_ask = (question_value or "").strip()
    else:
        question_to_ask = None

    if limit_reached:
        st.warning(LIMIT_MESSAGE)
    elif question_to_ask is not None:
        if not question_to_ask:
            st.warning("Please enter a question first.")
        else:
            st.session_state.questions_used += 1
            with st.spinner("Searching the FastAPI docs and asking the AI..."):
                st.session_state.last_result = ask_question(question_to_ask, llm_ready=llm_ready)
            if st.session_state.questions_used >= MAX_QUESTIONS:
                st.warning(LIMIT_MESSAGE)

    st.caption(
        f"Questions asked this session: {st.session_state.questions_used}/{MAX_QUESTIONS}"
    )

    # Read the shared counter again after a question so the sidebar is up to date.
    used_today, daily_limit = limits.usage_summary()
    with st.sidebar:
        st.header("How it works")
        st.markdown(
            "1. **Find passages.** Your question is matched against the FastAPI docs using "
            "local vector and keyword search.\n"
            "2. **Build a prompt.** The top passages are sent to the AI with instructions to "
            "use only those passages.\n"
            "3. **Answer with citations.** The AI writes an answer and cites passages like "
            "[1], [2], or says it doesn't know.\n"
            "4. **Show sources.** The cited passages are listed below the answer so you can "
            "check them yourself."
        )
        st.divider()
        st.header("Evaluation results")
        evaluation_table = load_evaluation_table()
        if evaluation_table:
            st.markdown(evaluation_table)
            st.caption("Baseline vs final run, read from `eval/experiments.md`.")
        else:
            st.caption("Evaluation results are not available.")
        st.divider()
        st.header("Service status")
        if daily_limit:
            st.caption(f"Questions today (shared): {used_today}/{daily_limit}")
        else:
            st.caption("Daily question limit: unlimited")
        if llm_ready:
            st.caption("AI answer service: reachable")
        else:
            st.caption("AI answer service: unavailable (passages-only mode)")
            if st.button("Retry AI connection"):
                check_llm.clear()
                st.rerun()

    result = st.session_state.last_result
    if not result:
        return

    st.divider()
    if result["kind"] == "answer":
        st.markdown(result["answer"])
        show_sources(result["sources"])
    elif result["kind"] == "dont_know":
        st.info(
            "**I don't know based on the documentation.**\n\n"
            "I couldn't find that in the FastAPI docs. Try rephrasing the question or asking "
            "about another FastAPI topic."
        )
    else:
        st.warning(result["message"])
        if result["passages"]:
            show_sources(
                result["passages"],
                title="Retrieved passages",
                expanded=True,
                show_citation_numbers=False,
            )


if __name__ == "__main__":
    main()
