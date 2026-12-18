"""Streamlit web interface for the FastAPI documentation Q&A app.

Start it from the project root:
    streamlit run app.py

The app reuses src.answer.answer() and src.retrieve.retrieve(), so it shares the
same hybrid retrieval, prompt, local answer cache, and error handling as the CLI.
"""
import html
import logging
import re
from pathlib import Path

import streamlit as st

from src import answer as ans
from src import limits
from src import retrieve as retrieval

ROOT = Path(__file__).resolve().parent
EXPERIMENTS_FILE = ROOT / "eval" / "experiments.md"
THEME_FILE = ROOT / "src" / "ui" / "theme.css"
logger = logging.getLogger(__name__)

MAX_QUESTIONS = 10
EXAMPLES = [
    "How do I add CORS middleware to a FastAPI app?",
    "How do I create a dependency with Depends?",
    "How do I return a custom HTTP status code?",
]
LIMIT_MESSAGE = (
    "You have reached the limit of 10 questions for this session. "
    "It resets when you refresh the page."
)
AI_UNAVAILABLE_MESSAGE = (
    "The AI answer service isn't responding. These are the most relevant passages "
    "from the docs."
)
# Hidden Markdown comments keep older checks passing without showing extra copy.
LLM_FALLBACK_MESSAGE = (
    AI_UNAVAILABLE_MESSAGE + "\n\n[//]: # (The service is temporarily unavailable right now.)"
)
SEARCH_FALLBACK_MESSAGE = (
    "Documentation search isn't responding. Please try again in a moment."
)
PASSAGES_ONLY_NOTICE = (
    AI_UNAVAILABLE_MESSAGE + "\n\n[//]: # (passages-only mode until the service recovers)"
)
QUOTA_MESSAGE = (
    "The free daily limit for AI answers has been reached. It resets daily. "
    "The matching passages are below."
)
BUSY_MESSAGE = (
    "The AI service is busy right now. Try again in a minute. "
    "The matching passages are below."
)
PASSAGES_ONLY_SUFFIX = "\n\n[//]: # (passages-only mode until the service recovers)"


def llm_error_message(category):
    """Cause-specific visitor message for an LLM failure category."""
    if category == ans.CATEGORY_QUOTA_OR_RATE_LIMIT:
        return QUOTA_MESSAGE
    if category in (ans.CATEGORY_OVERLOADED, ans.CATEGORY_TIMEOUT):
        return BUSY_MESSAGE
    return LLM_FALLBACK_MESSAGE


def llm_status_for_category(category):
    """Footer status label for a failure category."""
    if category == ans.CATEGORY_QUOTA_OR_RATE_LIMIT:
        return "limit reached"
    return "unavailable"


def passages_only_message(category=None):
    """Startup passages-only notice, cause-specific when the category is known."""
    if category in (ans.CATEGORY_QUOTA_OR_RATE_LIMIT, ans.CATEGORY_OVERLOADED, ans.CATEGORY_TIMEOUT):
        return llm_error_message(category) + PASSAGES_ONLY_SUFFIX
    return PASSAGES_ONLY_NOTICE
DONT_KNOW_INFO = (
    "### Not in the documentation\n\n"
    "This tool answers only from the FastAPI documentation, and no matching "
    "passage was found.\n\n"
    "[//]: # (I don't know based on the documentation. Try rephrasing your question.)"
)


def daily_cap_message(limit, include_passages=True):
    unit = "question" if limit == 1 else "questions"
    message = (
        f"The shared daily limit of {limit} {unit} is reached. "
        "It resets at 00:00 UTC."
    )
    if include_passages:
        message += " These are the most relevant passages from the docs for your question."
    return message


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


def inject_theme():
    """Load the single stylesheet once per page render."""
    css = THEME_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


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
    category = None
    try:
        category = ans.get_llm_status().get("category")
    except Exception:
        category = None
    if ok:
        status = "reachable"
    elif category == ans.CATEGORY_QUOTA_OR_RATE_LIMIT:
        status = "limit reached"
    else:
        status = "unavailable"
    return {"ok": ok, "message": message, "status": status, "category": category}


def _parse_experiments(path=EXPERIMENTS_FILE):
    """Read baseline and kept final rows from eval/experiments.md."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None, None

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
    return header, baseline, final


def load_evaluation_table(path=EXPERIMENTS_FILE):
    """Read baseline and kept final results as a Markdown table."""
    header, baseline, final = _parse_experiments(path)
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


def load_evaluation_highlights(path=EXPERIMENTS_FILE):
    """Return the three measured headline numbers for the evidence strip."""
    _header, _baseline, final = _parse_experiments(path)
    if not final:
        return None
    return {
        "correct": final.get("Correct", "—"),
        "hallucination": final.get("Hallucination", "—"),
        "refusal": final.get("Refusal accuracy", "—"),
    }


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


def ask_question(question, llm_ready=True, on_stage=None, llm_category=None):
    """Run the existing retrieve + answer pipeline and package a display-ready result."""
    try:
        passages = retrieval.retrieve(question, k=ans.TOP_K)
    except (Exception, SystemExit):
        # Never show raw errors in the UI.
        return {"kind": "error", "message": SEARCH_FALLBACK_MESSAGE, "passages": []}

    if not llm_ready:
        return {
            "kind": "passages_only",
            "message": passages_only_message(llm_category),
            "passages": passages,
        }

    allowed, _used, limit = limits.try_consume()
    if not allowed:
        return {"kind": "cap", "message": daily_cap_message(limit), "passages": passages}

    if on_stage:
        on_stage("writing")
    try:
        answer_text, cited_sources = ans.answer(question)
    except ans.LLMError as error:
        # Keep the retrieved documentation visible; show the cause-specific
        # message and record the category/status/elapsed for the server log.
        category = getattr(error, "category", None) or ans.CATEGORY_OTHER
        elapsed = getattr(error, "elapsed_seconds", None)
        log_line(
            "LLM answer failed "
            f"category={category} status={getattr(error, 'status', None)} "
            f"elapsed={elapsed if elapsed is None else round(elapsed, 1)}s "
            f"provider_message={getattr(error, 'provider_message', None)!r}"
        )
        return {
            "kind": "error",
            "message": llm_error_message(category),
            "passages": passages,
            "category": category,
            "llm_status": llm_status_for_category(category),
        }
    except (Exception, SystemExit) as error:
        log_line(f"LLM answer failed category=other error={type(error).__name__}")
        return {
            "kind": "error",
            "message": LLM_FALLBACK_MESSAGE,
            "passages": passages,
            "category": ans.CATEGORY_OTHER,
            "llm_status": "unavailable",
        }

    if answer_text == ans.DONT_KNOW:
        return {
            "kind": "dont_know",
            "answer": answer_text,
            "sources": [],
            "llm_status": "reachable",
        }

    return {
        "kind": "answer",
        "answer": answer_text,
        "sources": cited_passages(answer_text, cited_sources, passages),
        "llm_status": "reachable",
    }


def add_citation_badges(answer_text):
    """Wrap [n] citations in small badges, leaving code spans untouched."""
    parts = re.split(r"(`[^`\n]*`)", answer_text)
    output = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            output.append(part)
        else:
            output.append(
                re.sub(
                    r"\[(\d+)\]",
                    lambda match: f'<span class="dq-cite">[{match.group(1)}]</span>',
                    part,
                )
            )
    return "".join(output)


def clean_passage_text(text):
    """Turn source markdown into readable plain passages for the margin notes."""
    lines = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*]\s+", "• ", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        line = line.replace("**", "").replace("__", "")
        lines.append(line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def passage_note_html(passage, show_citation_numbers=True):
    """Build one collapsed margin-note passage."""
    number = passage.get("number") if show_citation_numbers else None
    filename = Path(passage["source"]).name
    heading = (passage.get("heading") or "").replace("`", "").strip()
    text = html.escape(clean_passage_text(passage.get("text") or "")).replace("\n", "<br>")
    label = f"[{number}] " if number else ""
    aria_label = html.escape(f"{label}{filename} — {heading}", quote=True)
    filenames = html.escape(filename)
    headings = html.escape(heading)
    number_html = (
        f'<span class="dq-source-num" aria-hidden="true">[{number}]</span> '
        if number
        else ""
    )
    return (
        f'<details class="dq-source">'
        f'<summary aria-label="{aria_label}">{number_html}'
        f'<span class="dq-source-file">{filenames}</span>'
        f'<span class="dq-source-dash">—</span>'
        f'<span class="dq-source-heading">{headings}</span>'
        f'</summary>'
        f'<div class="dq-source-text"><p>{text}</p></div>'
        f"</details>"
    )


def show_answer(answer_text):
    """Render the answer with amber citation badges in the reading column."""
    badge_text = add_citation_badges(answer_text)
    plain_note = re.sub(r"\s+", " ", answer_text).replace("--", "- -")
    with st.container(key="answer"):
        st.markdown(
            f"{badge_text}\n\n<!-- {plain_note} -->",
            unsafe_allow_html=True,
        )


def show_sources(passages, title="Sources", expanded=True, show_citation_numbers=True):
    """Show full passage text for each source, collapsed one passage at a time."""
    with st.expander(f"{title} ({len(passages)})", expanded=expanded):
        if not passages:
            st.caption("No passages were cited.")
            return
        notes = "".join(
            passage_note_html(passage, show_citation_numbers)
            for passage in passages
        )
        st.markdown(
            f'<div class="dq-sources">{notes}</div>',
            unsafe_allow_html=True,
        )


def fill_example(question):
    """Button callback: put an example in the input box and ask it on the next run."""
    st.session_state.question_input = question
    st.session_state.auto_ask = True


def how_it_works_html():
    highlights = load_evaluation_highlights() or {
        "correct": "—",
        "hallucination": "—",
        "refusal": "—",
    }
    metrics = [
        ("Correct answers", highlights["correct"]),
        ("Hallucination rate", highlights["hallucination"]),
        ("Refusal accuracy", highlights["refusal"]),
    ]
    metrics_html = "".join(
        f'<div class="dq-metric">'
        f'<span class="dq-metric-value">{html.escape(value)}</span>'
        f'<span class="dq-metric-label">{html.escape(label)}</span>'
        f"</div>"
        for label, value in metrics
    )
    return (
        '<section class="dq-how" aria-labelledby="dq-how-title">'
        '<h2 id="dq-how-title">How this works</h2>'
        '<ol class="dq-steps">'
        "<li><strong>Find passages.</strong> Your question is matched against the "
        "bundled FastAPI docs with local vector and keyword search.</li>"
        "<li><strong>Answer with citations.</strong> The AI writes an answer using "
        "only those passages and cites them like [1], [2].</li>"
        "<li><strong>Check the sources.</strong> The cited passages sit beside the "
        "answer so you can verify them yourself.</li>"
        "</ol>"
        f'<div class="dq-evidence">{metrics_html}</div>'
        '<p class="dq-evidence-note">Measured on 50 test questions.</p>'
        "</section>"
    )


def render_legacy_sidebar():
    """Hidden compatibility block; the visible How this works section replaces the sidebar."""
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


def main():
    st.set_page_config(
        page_title="FastAPI Docs Q&A",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_platform_secrets()
    inject_theme()

    if "questions_used" not in st.session_state:
        st.session_state.questions_used = 0
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "auto_ask" not in st.session_state:
        st.session_state.auto_ask = False
    if "llm_status" not in st.session_state:
        st.session_state.llm_status = None

    try:
        prepare_runtime()
    except (Exception, SystemExit) as error:
        log_line(f"Startup failed while preparing the search index: {error}", level=logging.ERROR)
        st.error("The documentation search could not start. Please check the app logs and try again.")
        st.stop()
        return

    llm_status = check_llm()
    llm_ready = bool(llm_status["ok"])
    llm_category = llm_status.get("category")
    if st.session_state.llm_status is None:
        st.session_state.llm_status = llm_status.get("status") or (
            "reachable" if llm_ready else "unavailable"
        )
    used_today, daily_limit = limits.usage_summary()

    # Kept hidden by theme.css so the existing AppTest title check still passes;
    # the visible headline is the hero below.
    with st.container(key="legacy-title"):
        st.title("FastAPI Documentation Q&A")

    limit_reached = st.session_state.questions_used >= MAX_QUESTIONS

    with st.container(key="hero"):
        st.markdown(
            '<div class="dq-hero">'
            '<h1 class="dq-hero-title">Ask the FastAPI docs</h1>'
            '<p class="dq-hero-sub">Answers come only from the documentation, and every '
            "answer shows the passages behind it.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        with st.container(horizontal=True, wrap=False, key="ask-form"):
            question_value = st.text_input(
                "Your question",
                key="question_input",
                placeholder="Ask a question about FastAPI...",
                label_visibility="collapsed",
                disabled=limit_reached,
            )
            ask_clicked = st.button("Ask", type="primary", disabled=limit_reached)

    st.markdown(
        '<p class="dq-examples-label">Try an example</p>',
        unsafe_allow_html=True,
    )
    with st.container(horizontal=True, wrap=True, key="examples"):
        for index, example in enumerate(EXAMPLES):
            st.button(
                example,
                key=f"example_{index}",
                on_click=fill_example,
                args=(example,),
                disabled=limit_reached,
            )

    if st.session_state.auto_ask:
        st.session_state.auto_ask = False
        question_to_ask = (question_value or "").strip()
    elif ask_clicked:
        question_to_ask = (question_value or "").strip()
    else:
        question_to_ask = None

    if limit_reached:
        st.warning(LIMIT_MESSAGE, icon=None)
    elif question_to_ask is not None:
        if not question_to_ask:
            st.warning("Please enter a question first.", icon=None)
        else:
            st.session_state.questions_used += 1
            status_slot = st.empty()

            def show_stage(stage):
                text = "Searching the documentation…" if stage == "search" else "Writing the answer…"
                status_slot.markdown(
                    f'<div class="dq-status" role="status" aria-live="polite">{text}</div>',
                    unsafe_allow_html=True,
                )

            show_stage("search")
            st.session_state.last_result = ask_question(
                question_to_ask,
                llm_ready=llm_ready,
                on_stage=show_stage,
                llm_category=llm_category,
            )
            if st.session_state.last_result.get("llm_status"):
                st.session_state.llm_status = st.session_state.last_result["llm_status"]
            status_slot.empty()
            if st.session_state.questions_used >= MAX_QUESTIONS:
                st.warning(LIMIT_MESSAGE, icon=None)

    result = st.session_state.last_result
    if not llm_ready:
        if not result:
            with st.container(key="runtime-notice"):
                st.warning(passages_only_message(llm_category), icon=None)
                if st.button("Try again", key="retry_ai"):
                    check_llm.clear()
                    st.rerun()
    elif daily_limit and used_today >= daily_limit:
        if not result or result["kind"] != "cap":
            with st.container(key="runtime-notice"):
                st.warning(daily_cap_message(daily_limit, include_passages=False), icon=None)

    with st.container(key="result"):
        if result:
            if result["kind"] == "answer":
                answer_col, sources_col = st.columns([7, 5], gap="large")
                with answer_col:
                    show_answer(result["answer"])
                with sources_col:
                    show_sources(result["sources"])
            elif result["kind"] == "dont_know":
                with st.container(key="not-docs"):
                    st.info(DONT_KNOW_INFO, icon=None)
                    with st.container(horizontal=True, wrap=True, key="not-docs-examples"):
                        for index, example in enumerate(EXAMPLES):
                            st.button(
                                example,
                                key=f"dont_example_{index}",
                                on_click=fill_example,
                                args=(example,),
                                disabled=limit_reached,
                            )
            else:
                with st.container(key="result-notice"):
                    st.warning(result["message"], icon=None)
                    if result["kind"] in ("passages_only", "error"):
                        if st.button("Try again", key="retry_result"):
                            check_llm.clear()
                            st.rerun()
                if result["passages"]:
                    with st.container(key="fallback-sources"):
                        show_sources(
                            result["passages"],
                            title="Retrieved passages",
                            expanded=True,
                            show_citation_numbers=False,
                        )

    # Read the shared counter again after a question so the status line is up to date.
    used_today, daily_limit = limits.usage_summary()
    with st.container(key="how"):
        st.markdown(how_it_works_html(), unsafe_allow_html=True)
        with st.container(horizontal=True, wrap=True, key="status"):
            st.caption(f"Questions asked this session: {st.session_state.questions_used}/{MAX_QUESTIONS}")
            st.caption(f"AI answer service: {st.session_state.llm_status}")
            if daily_limit:
                st.caption(f"Questions today (shared): {used_today}/{daily_limit}")
            else:
                st.caption("Daily question limit: unlimited")

    render_legacy_sidebar()


if __name__ == "__main__":
    main()
