"""Build docs/PROJECT_GUIDE.pdf, a plain-language study guide for this project.

Run from the project root:
    python docs/build_guide.py

Uses only reportlab (free). The guide is based on the repo itself: app.py,
src/, eval/, docs/design.md, the screenshots, and README.md. Every number in
the guide comes from those files or from the token measurement recorded in
README.md (2026-12-18).
"""
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "docs" / "PROJECT_GUIDE.pdf"
SCREENSHOT = ROOT / "docs" / "screenshots" / "answer_1440.png"

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN

pdfmetrics.registerFontFamily(
    "Helvetica",
    normal="Helvetica",
    bold="Helvetica-Bold",
    italic="Helvetica-Oblique",
    boldItalic="Helvetica-BoldOblique",
)

INK = colors.HexColor("#102327")
TEAL = colors.HexColor("#00796B")
PALE = colors.HexColor("#EAF2F1")
RULE = colors.HexColor("#9DB8B4")

body = ParagraphStyle("Body", fontName="Helvetica", fontSize=11, leading=15.5,
                      textColor=INK, alignment=TA_LEFT, spaceAfter=7)
body_first = ParagraphStyle("BodyFirst", parent=body, spaceBefore=0)
bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=4)
h1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=17, leading=21,
                    textColor=TEAL, spaceBefore=16, spaceAfter=9, keepWithNext=1)
h2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                    textColor=INK, spaceBefore=12, spaceAfter=6, keepWithNext=1)
cell = ParagraphStyle("Cell", parent=body, fontSize=11, leading=14.5, spaceAfter=0)
cell_b = ParagraphStyle("CellB", parent=cell, fontName="Helvetica-Bold")
cell_h = ParagraphStyle("CellH", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
caption = ParagraphStyle("Caption", parent=body, fontSize=9, leading=12,
                         textColor=colors.HexColor("#44565A"), alignment=TA_CENTER, spaceBefore=4)
title_style = ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=27, leading=33,
                             textColor=INK, alignment=TA_LEFT, spaceAfter=10)
subtitle_style = ParagraphStyle("Subtitle", parent=body, fontSize=13, leading=18, spaceAfter=8)
quote_style = ParagraphStyle("Quote", parent=body, leftIndent=16, rightIndent=16,
                             fontName="Helvetica-Oblique", spaceBefore=4, spaceAfter=8)


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(item, bullet, bulletText="•") for item in items]


def styled_table(rows, widths, header=True):
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.6, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), TEAL)]
    table.setStyle(TableStyle(style))
    return table


def header_row(labels):
    return [Paragraph(label, cell_h) for label in labels]


def row(*texts):
    return [Paragraph(text, cell) for text in texts]


def flow_diagram():
    """Diagram 1: the journey of one question (left to right)."""
    drawing = Drawing(CONTENT_W, 118)
    labels = [
        ["Visitor types", "a question"],
        ["Hybrid search", "finds passages"],
        ["Prompt built", "(passages only)"],
        ["LLM answers", "with citations"],
        ["Answer + sources", "shown together"],
    ]
    box_w, box_h, gap = 88, 44, 14
    total = 5 * box_w + 4 * gap
    x0 = (CONTENT_W - total) / 2
    y = 62
    for i, lines in enumerate(labels):
        x = x0 + i * (box_w + gap)
        fill = PALE if i % 2 == 0 else colors.white
        drawing.add(Rect(x, y, box_w, box_h, fillColor=fill, strokeColor=TEAL, strokeWidth=1.1))
        for j, line in enumerate(lines):
            drawing.add(String(x + box_w / 2, y + box_h - 20 - j * 14, line,
                               fontName="Helvetica-Bold" if j == 0 else "Helvetica",
                               fontSize=9.5, textAnchor="middle", fillColor=INK))
        if i < 4:
            ax = x + box_w
            ay = y + box_h / 2
            drawing.add(Line(ax + 2, ay, ax + gap - 3, ay, strokeColor=TEAL, strokeWidth=1.4))
            drawing.add(Polygon([ax + gap - 3, ay - 4, ax + gap - 3, ay + 4, ax + gap + 1, ay],
                                fillColor=TEAL, strokeColor=TEAL))
    drawing.add(String(CONTENT_W / 2, 30,
                       "Each box is a step in section 2, with the real file and function named.",
                       fontName="Helvetica-Oblique", fontSize=9.5, textAnchor="middle",
                       fillColor=colors.HexColor("#44565A")))
    drawing.add(String(CONTENT_W / 2, 16,
                       "If the AI service fails, the passages are still shown without an answer.",
                       fontName="Helvetica-Oblique", fontSize=9.5, textAnchor="middle",
                       fillColor=colors.HexColor("#44565A")))
    return drawing


def hybrid_diagram():
    """Diagram 2: hybrid search (vector + keyword merged with rank fusion)."""
    drawing = Drawing(CONTENT_W, 176)
    box_w, box_h = 190, 40

    def box(x, y, line1, line2, fill):
        drawing.add(Rect(x, y, box_w, box_h, fillColor=fill, strokeColor=TEAL, strokeWidth=1.1))
        drawing.add(String(x + box_w / 2, y + box_h - 17, line1, fontName="Helvetica-Bold",
                           fontSize=10, textAnchor="middle", fillColor=INK))
        drawing.add(String(x + box_w / 2, y + 11, line2, fontName="Helvetica",
                           fontSize=9.5, textAnchor="middle", fillColor=INK))

    def arrow_down(cx, y_from, y_to):
        drawing.add(Line(cx, y_from, cx, y_to + 4, strokeColor=TEAL, strokeWidth=1.4))
        drawing.add(Polygon([cx - 4, y_to + 4, cx + 4, y_to + 4, cx, y_to],
                            fillColor=TEAL, strokeColor=TEAL))

    cx = CONTENT_W / 2
    box(cx - box_w - 18, 128, "Vector search", "by meaning (embeddings + Chroma)", PALE)
    box(cx + 18, 128, "Keyword search", "by exact words (BM25)", colors.white)
    arrow_down(cx - 60, 128, 106)
    arrow_down(cx + 60, 128, 106)
    box(cx - box_w / 2, 64, "Merge: rank fusion (RRF)", "both rankings combined into one list", PALE)
    arrow_down(cx, 64, 50)
    box(cx - box_w / 2, 8, "Top 5 passages", "sent to the AI model with the question", colors.white)
    return drawing


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#44565A"))
    canvas.drawString(MARGIN, 12 * mm, "FastAPI Docs Q&A — project study guide")
    canvas.drawRightString(PAGE_W - MARGIN, 12 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, 15 * mm, PAGE_W - MARGIN, 15 * mm)
    canvas.restoreState()


class GuideDoc(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=16 * mm, bottomMargin=18 * mm, title="FastAPI Docs Q&A — Project Study Guide", **kw)
        self._heading_counter = 0
        cover_frame = Frame(MARGIN, 18 * mm, CONTENT_W, PAGE_H - 34 * mm, id="cover")
        body_frame = Frame(MARGIN, 18 * mm, CONTENT_W, PAGE_H - 34 * mm, id="body")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[cover_frame]),
            PageTemplate(id="body", frames=[body_frame], onPage=footer),
        ])

    def handle_documentBegin(self):
        super().handle_documentBegin()
        self._heading_counts = {}

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name not in ("H1", "H2"):
                return
            text = flowable.getPlainText()
            if text == "Contents":
                return
            seen = self._heading_counts.get(text, 0)
            self._heading_counts[text] = seen + 1
            key = f"heading-{abs(hash(text)) % 10**8}-{seen}"
            level = 0 if style_name == "H1" else 1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level, False)
            self.notify("TOCEntry", (level, text, self.page, key))


def build():
    story = []

    # ---- Cover ----
    story.append(Spacer(1, 30 * mm))
    story.append(P("FastAPI Docs Q&amp;A", title_style))
    story.append(P("A plain-language study guide for presenting and defending this project", subtitle_style))
    story.append(Spacer(1, 6 * mm))
    story.append(P(
        "This guide was prepared on 2026-12-18 and is based only on the files in this "
        "repository: the code in <b>app.py</b> and <b>src/</b>, the evaluation files in "
        "<b>eval/</b>, <b>README.md</b>, <b>docs/design.md</b>, and the screenshots in "
        "<b>docs/screenshots/</b>. It is generated by <b>docs/build_guide.py</b> — change the "
        "script, run it again, and this PDF is rebuilt. Where something was not measured or "
        "not built, the guide says so.", body))
    story.append(Spacer(1, 8 * mm))
    story.append(P("Live demo: https://fastapi-docs-llm.streamlit.app/", body))
    story.append(P("Code: https://github.com/mohamadmahdiMN/Docs-Qa-LLM", body))
    story.append(NextPageTemplate("body"))
    story.append(PageBreak())

    # ---- Table of contents ----
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("TOC1", fontName="Helvetica-Bold", fontSize=11, leading=16, leftIndent=4),
        ParagraphStyle("TOC2", fontName="Helvetica", fontSize=11, leading=15, leftIndent=16),
    ]
    toc.dotsMinLevel = 0
    story.append(P("Contents", h1))
    story.append(toc)
    story.append(PageBreak())

    # ---- Section 1 ----
    story.append(P("1. The project in one page", h1))
    story.append(P(
        "This project answers questions about <b>FastAPI</b>, a popular Python toolkit for "
        "building websites that serve data to other programs. It answers <b>only</b> from the "
        "official FastAPI documentation supplied with the project. A visitor types a question, "
        "receives a short answer, and beside the answer sees the exact documentation passages "
        "the answer was built from. If the documentation does not contain the answer, the app "
        "says so instead of inventing one.", body_first))
    story.append(P(
        "In technical words: the app is a <b>retrieval-augmented generation</b> system, shortened "
        "to <b>RAG</b>. <b>Retrieval</b> means finding relevant text first. <b>Generation</b> means "
        "an AI model writes new text. <b>RAG</b> puts the two together: find passages, then let "
        "the AI write using only those passages. The AI model here is a <b>large language model</b>, "
        "shortened to <b>LLM</b> — a program that predicts and writes text. The app reaches the LLM "
        "through an <b>API</b> (application programming interface), which is the address and format "
        "the two programs use to talk to each other over the internet.", body))
    story.append(P("<b>Who it is for.</b> Programmers learning FastAPI, and clients or recruiters who "
                   "want to judge in a few minutes whether this work is careful. The design goal in "
                   "<b>docs/design.md</b> is speed of judgement: one calm page, a large question box, "
                   "an answer with proof beside it, and an honest explanation section at the bottom.", body))
    story.append(P("<b>What the visitor sees.</b> A headline, “Ask the FastAPI docs”, and one large "
                   "question box with an “Ask” button. Three example questions sit quietly underneath "
                   "and can be clicked instead of typing. After asking, the answer appears on the left "
                   "and its sources on the right; on a phone the sources appear below the answer. "
                   "Below that, a “How this works” section explains the system in three steps and shows "
                   "the measured evaluation results. The footer always shows two counters plus the AI "
                   "service status, for example “AI answer service: reachable”.", body))
    img_w = CONTENT_W * 0.54
    iw, ih = ImageReader(str(SCREENSHOT)).getSize()
    screenshot = Image(str(SCREENSHOT), width=img_w, height=img_w * ih / iw)
    screenshot.hAlign = "CENTER"
    story.append(screenshot)
    story.append(P("Figure 1: An answered question — amber [4] markers are citations; "
                   "the passage is in Sources, right.", caption))
    story.append(P(
        "Three honest behaviours are built in and visible in the screenshots in "
        "<b>docs/screenshots/</b>: an answered question, a “Not in the documentation” result, "
        "and a fallback that shows passages when the AI service cannot answer.", body))

    # ---- Section 2 ----
    story.append(P("2. The journey of one question", h1))
    story.append(P(
        "Follow one question — “How do I add CORS middleware to a FastAPI app?” — from the visitor’s "
        "keyboard to the screen. Each step names the real file and function. First, two things happen "
        "before any question is asked: at startup, <b>app.py</b> runs <b>prepare_runtime()</b>, which "
        "calls <b>warm_up()</b> in <b>src/retrieve.py</b> to load the search index and embedding model "
        "once; and <b>check_llm()</b> in <b>app.py</b> calls <b>health_check()</b> in <b>src/answer.py</b> "
        "for one tiny test call to the AI provider. <b>Embedding</b> means turning text into a list of "
        "numbers that captures its meaning, so similar meanings get similar numbers.", body_first))
    story.append(flow_diagram())
    steps = [
        "<b>Step 1 — Typing (app.py, main()).</b> The visitor types into the text box "
        "(<b>st.text_input</b>, key <b>question_input</b>) and clicks “Ask”, a primary "
        "<b>st.button</b>. Clicking an example instead runs <b>fill_example()</b> in <b>app.py</b>, "
        "which fills the box and asks automatically on the next screen refresh.",
        "<b>Step 2 — Limit check (app.py, ask_question(); src/limits.py, try_consume()).</b> Before "
        "any AI call, two counters are checked: at most 10 questions in one browser session, and a "
        "shared daily cap (<b>DAILY_QUESTION_LIMIT</b>, default 200, stored in "
        "<b>data/usage.json</b>). If the daily cap is full, the visitor gets the matching passages "
        "without an AI answer.",
        "<b>Step 3 — Search (src/retrieve.py, retrieve()).</b> The question is searched two ways at "
        "once (details in section 4) and the best five passages come back. Each passage is a "
        "<b>chunk</b>: one section of one documentation page, with its file name and heading. "
        "The live screen shows the status text “Searching the documentation…” during this step, "
        "set by <b>show_stage()</b> inside <b>main()</b> in <b>app.py</b>.",
        "<b>Step 4 — Prompt built (src/answer.py, build_prompt()).</b> A <b>prompt</b> is the exact "
        "text sent to the AI model. <b>build_prompt()</b> numbers the five passages [1] to [5] and "
        "adds rules: answer only from these passages, cite them, or reply with the exact sentence "
        "“I don't know based on the documentation.” The prompt text is never logged.",
        "<b>Step 5 — Cache check (src/answer.py, answer(), load_cache(), cache_key()).</b> "
        "<b>answer()</b> first looks in <b>data/answer_cache.json</b>. The cache key combines the "
        "provider, the model name, the normalised question, and a fingerprint of the exact prompt. "
        "A hit means the same question with the same passages returns instantly, with no AI call. "
        "Only successful answers are stored.",
        "<b>Step 6 — AI call with safety rails (src/answer.py, ask_llm()).</b> <b>ask_llm()</b> "
        "retries temporary failures (rate limits, server errors, timeouts) with doubling waits, "
        "but everything — retries plus any fallback try — must fit in a 30-second budget "
        "(<b>LLM_TIME_BUDGET_SECONDS</b>). Each single HTTP try is <b>_call_once()</b>, which calls "
        "<b>call_provider()</b> to post the prompt to the provider. The screen now shows "
        "“Writing the answer…”. If the main model fails with a quota or overloaded error, "
        "<b>ask_llm()</b> makes exactly one try with the fallback model "
        "(<b>LLM_FALLBACK_MODEL</b>) inside the same budget.",
        "<b>Step 7 — Failure handling (src/answer.py, classify_error(); app.py, llm_error_message()).</b> "
        "Every failed try is classified — <b>quota_or_rate_limit</b>, <b>overloaded</b>, "
        "<b>region_blocked</b>, <b>auth_or_key</b>, <b>model_not_found</b>, <b>timeout</b>, or "
        "<b>other</b> — and logged with category, HTTP status, a short provider message, and "
        "elapsed seconds. The API key and the prompt are never logged. The visitor sees a "
        "cause-specific message (section 8), and the footer status is updated from the last call "
        "(<b>get_llm_status()</b> in <b>src/answer.py</b>, shown by <b>main()</b> in <b>app.py</b>).",
        "<b>Step 8 — Citations matched (src/answer.py, cited_sources(); app.py, cited_passages()).</b> "
        "The answer contains markers like [1] and [4]. <b>cited_sources()</b> turns them into source "
        "files and headings; <b>cited_passages()</b> in <b>app.py</b> then matches each cited source "
        "back to its full passage text, keeping the same numbers.",
        "<b>Step 9 — Display (app.py, show_answer(), show_sources(), passage_note_html()).</b> "
        "<b>show_answer()</b> renders the answer with small amber citation badges "
        "(<b>add_citation_badges()</b>). <b>show_sources()</b> lists one collapsed margin note per "
        "source, built by <b>passage_note_html()</b>; expanding one (<b>clean_passage_text()</b> "
        "makes the raw documentation Markdown readable) shows the passage text. On desktop the "
        "answer is the left column, sources the right; on mobile they stack. Styling lives in "
        "<b>src/ui/theme.css</b>, loaded once per page by <b>inject_theme()</b>, with base colours "
        "in <b>.streamlit/config.toml</b>.",
    ]
    for item in steps:
        story.append(P(item, body))

    # ---- Section 3 ----
    story.append(P("3. The files", h1))
    story.append(P(
        "The table lists every file in the public GitHub repository, plus this guide and the "
        "script that generates it. Root-only working files that are intentionally not published "
        "(the raw documentation download, the generated search index, API caches, and older "
        "partial evaluation runs) are described in <b>data/README.md</b> and section 7.", body_first))
    file_rows = [
        ("app.py", "The whole web page: question box, answer display, limits, status line, and the hidden sidebar kept for older tests."),
        ("src/answer.py", "Builds prompts, calls the AI provider with retries/fallback/time budget, classifies and logs failures, caches answers."),
        ("src/retrieve.py", "Hybrid search: vector search (Chroma) plus BM25 keyword search, merged with rank fusion, returning the top passages."),
        ("src/chunker.py", "Offline script that splits downloaded documentation into chunks and writes data/chunks.jsonl (standard library only)."),
        ("src/fetch_docs.py", "Offline script that downloads the English FastAPI Markdown docs into data/raw/ (standard library only)."),
        ("src/index.py", "Embeds every chunk (with title and heading) into the local Chroma database; the app rebuilds this automatically on first start."),
        ("src/limits.py", "The shared daily question counter (DAILY_QUESTION_LIMIT, default 200) stored in data/usage.json."),
        ("src/ui/theme.css", "All page styling: colours, fonts, layout, focus states, responsive mobile rules, reduced-motion support."),
        ("data/chunks.jsonl", "The chunked documentation text the app searches; built by src/chunker.py (919 chunks in the kept run)."),
        ("data/README.md", "Explains what is excluded from the repo, how to download the raw docs, and the FastAPI docs license."),
        ("eval/questions.jsonl", "The 50 evaluation questions: 40 answerable, 10 deliberately unanswerable, each with a reference answer."),
        ("eval/run_eval.py", "Runs all 50 questions through the system, scores them with an LLM judge, and writes a results JSON file."),
        ("eval/fast_check.py", "Fast retrieval-only check (no answering AI calls) used to compare search variants locally."),
        ("eval/BASELINE.md", "The baseline measurement write-up: results file, metric table, and the diagnosis of the 5 worst failures."),
        ("eval/experiments.md", "The experiment log: baseline vs. final metrics and every change tried, kept or reverted, with reasons."),
        ("eval/baseline_answer_in_context.json", "Stored per-question answer-in-context verdicts for the baseline passages (34 yes, 6 no)."),
        ("eval/results_20261218_163055.json", "The final (kept) evaluation run: all 50 questions, answers, verdicts, and summary counts."),
        ("tests/test_answer.py", "Tests for prompts, the AI call, retries, failure classification, fallback, time budget, health check, and caching."),
        ("tests/test_app.py", "Tests for the web page itself: layout, answers, refusals, limits, failure messages, and status line."),
        ("tests/test_limits.py", "Tests for the shared daily question counter."),
        ("tests/test_run_eval.py", "Tests for the evaluation scorer, including that errors are never counted as wrong answers."),
        ("docs/design.md", "The design plan: colours with measured contrast, fonts, page wireframes, and the phase-3 screenshot review."),
        ("docs/CLIENT_OVERVIEW.md", "A one-page plain-language overview for business clients: benefits, needs, delivery, risks."),
        ("docs/screenshots/home_1440.png", "Desktop screenshot of the home page before asking."),
        ("docs/screenshots/home_390.png", "Mobile screenshot of the home page before asking."),
        ("docs/screenshots/answer_1440.png", "Desktop screenshot of an answered question with citations and the Sources list."),
        ("docs/screenshots/answer_390.png", "Mobile screenshot of an answered question (sources stack below the answer)."),
        ("docs/screenshots/not-in-docs_1440.png", "Desktop screenshot of the honest “Not in the documentation” result."),
        ("docs/screenshots/not-in-docs_390.png", "Mobile screenshot of the “Not in the documentation” result."),
        ("docs/screenshots/ai-unavailable_1440.png", "Desktop screenshot of the AI-unavailable fallback showing retrieved passages."),
        ("docs/screenshots/ai-unavailable_390.png", "Mobile screenshot of the AI-unavailable fallback."),
        ("docs/build_guide.py", "The script that generates this PDF (run: python docs/build_guide.py)."),
        ("docs/PROJECT_GUIDE.pdf", "This study guide."),
        ("README.md", "The public front page: demo link, screenshot, measured results, stack, limits, run instructions, cost note."),
        ("LICENSE", "The project license (MIT)."),
        (".env.example", "Template settings file listing every variable with comments; real values go in a private .env that is never committed."),
        (".streamlit/config.toml", "Streamlit theme settings: base colours, fonts, and corner radii matching src/ui/theme.css."),
        (".streamlit/secrets.toml.example", "Template for the hosting secrets (top-level keys, no real values)."),
        ("requirements.txt", "Runtime dependencies with pinned versions (Streamlit, Chroma, sentence-transformers, rank-bm25, torch CPU)."),
        (".gitignore", "Lists files that must never be committed: .env, secrets, caches, the generated index, and more."),
    ]
    def display_name(name):
        if name.startswith("docs/screenshots/"):
            return "docs/screenshots/<br/>" + name.split("/", 2)[2]
        if name == "eval/results_20261218_163055.json":
            return "eval/results_<br/>20261218_163055.json"
        if name == "eval/baseline_answer_in_context.json":
            return "eval/baseline_answer_<br/>in_context.json"
        return name

    rows = [header_row(["File", "What it does (one sentence)"])]
    for name, desc in file_rows:
        rows.append([Paragraph(f"<b>{display_name(name)}</b>", cell), Paragraph(desc, cell)])
    story.append(styled_table(rows, [196, CONTENT_W - 196]))

    # ---- Section 4 ----
    story.append(P("4. Five ideas I must really understand", h1))
    story.append(P(
        "Presenters get caught on ideas, not code. For each idea below: a simple analogy, where it "
        "appears in this project, and what would go wrong without it.", body_first))

    ideas = [
        ("4.1 Embeddings",
         "<b>Embedding</b> means turning a piece of text into a list of numbers (a <b>vector</b>) "
         "that captures its meaning, so that texts with similar meanings get similar number lists. "
         "<b>Analogy:</b> like giving every book a set of coordinates on a huge map — books about the "
         "same topic land near each other, even if they use different words. Searching then means "
         "“find the coordinates closest to my question’s coordinates”.",
         "In this project, <b>src/index.py</b> embeds every chunk together with its page title and "
         "heading, using the local model <b>sentence-transformers/multi-qa-MiniLM-L6-cos-v1</b>, and "
         "stores the number lists in the <b>Chroma</b> database. <b>src/retrieve.py</b> embeds the "
         "question the same way and asks Chroma for the nearest chunks. The model runs on the same "
         "machine as the app and costs nothing per question. The model itself is downloaded once "
         "and cached; that download is part of the slow first start mentioned in section 7.",
         "Without embeddings, search could only match exact words. A question asking “how do I turn "
         "something on?” would not find a passage titled “Enable CORS”. Meaning-based matching is "
         "what makes natural questions work."),
        ("4.2 Hybrid search: vector + keyword + rank fusion",
         "<b>Analogy:</b> two librarians. One understands meaning but may miss an exact catalogue "
         "number; the other only matches exact words. You ask both, then merge their lists fairly. "
         "Here the second librarian is <b>BM25</b>, a classic keyword-scoring method that rewards "
         "rare, technical words. <b>Rank fusion</b> (specifically <b>Reciprocal Rank Fusion</b>, "
         "RRF) merges two ranked lists by rewarding items that rank highly in either list, without "
         "needing the two scores to be on the same scale.",
         "In <b>src/retrieve.py</b>, the vector search (Chroma) and the BM25 search "
         "(<b>rank-bm25</b>) each return 30 candidates, fused with RRF (constant <b>RRF_K=60</b>) "
         "into one ranking, of which the top 5 are kept. Both searches run over the same text: the "
         "chunk text with its page title and heading prepended, so a section can be found by its "
         "heading words too.",
         "Vector search alone missed exact technical terms such as <b>python-multipart</b> or "
         "<b>convert_underscores</b> — rare tokens that embeddings treat as unimportant but BM25 "
         "prizes. That is exactly what the baseline diagnosis found, and adding keyword search is "
         "part of Retrieval V2 that was kept (measured in section 5)."),
        ("4.3 RAG (retrieval-augmented generation)",
         "<b>Analogy:</b> an open-book exam. The student (the AI model) may only look at the pages "
         "the invigilator (the search step) hands over — never at memory or the internet. Answers "
         "stay tied to the book in front of them.",
         "This project is RAG end to end: <b>src/retrieve.py</b> hands over five numbered passages; "
         "<b>build_prompt()</b> in <b>src/answer.py</b> instructs the model to answer only from "
         "them; the model used for evaluation and the live demo is Gemini’s "
         "<b>gemini-3.5-flash-lite</b>, called through the provider API in <b>call_provider()</b>. "
         "Because the retrieved passages — not the model’s training — are the evidence, swapping "
         "the documents means swapping the knowledge.",
         "Without RAG, the model would answer from its general training: fluent, confident, and "
         "sometimes wrong about this documentation version, with nothing to check against. The "
         "refusal rule also only makes sense inside RAG: “not in these passages” is a meaningful, "
         "checkable statement."),
        ("4.4 Citations and refusals",
         "<b>Citation</b> means the answer marks which passage each claim came from, like footnotes "
         "in an essay. <b>Refusal</b> means the system declines to answer when the evidence is not "
         "there. <b>Analogy:</b> a consultant who shows you the contract clause behind every claim — "
         "and says “that isn’t in the contract” rather than guessing.",
         "The prompt in <b>build_prompt()</b> requires markers like [1] and mandates one exact "
         "refusal sentence. <b>cited_sources()</b> and <b>cited_passages()</b> map those markers to "
         "full passages, shown beside the answer as collapsed notes "
         "(<b>passage_note_html()</b>). If the model replies with the refusal sentence, the app "
         "shows a distinct “Not in the documentation” result with working example questions "
         "(<b>DONT_KNOW_INFO</b> in <b>app.py</b>) — never a fake answer.",
         "Without citations, a wrong answer looks exactly like a right one and the visitor cannot "
         "verify anything. Without refusals, unanswerable questions get invented answers — in "
         "evaluation terms, hallucinations (next section). Both behaviours are measured, not "
         "assumed."),
        ("4.5 Evaluation",
         "<b>Evaluation</b> means testing the system against fixed questions with known answers, "
         "scoring the results, and comparing versions fairly. A <b>baseline</b> is the first honest "
         "measurement before changes. An <b>LLM judge</b> is a second AI model that scores answers "
         "against reference answers — cheaper and faster than human marking, but not infallible. "
         "<b>Analogy:</b> timing the same runner on the same track before and after training, with "
         "the same stopwatch.",
         "In this project, <b>eval/run_eval.py</b> runs the 50 questions in "
         "<b>eval/questions.jsonl</b> through the real system, scores correctness and refusal with "
         "the same Gemini model as judge, and writes a results JSON. <b>eval/fast_check.py</b> is a "
         "faster retrieval-only comparison that needs no answering-AI calls. The scored outcomes, "
         "including error handling (“an error is recorded as error — never wrong, never a "
         "hallucination”), are documented in <b>eval/experiments.md</b> and "
        "<b>eval/BASELINE.md</b>.",
         "Without evaluation, every “improvement” is a guess. This project’s one kept change and "
         "two reverted changes were decided by measured numbers under a written keep-rule "
         "(correct must rise, hallucination near zero, refusals stay accurate) — see section 6."),
    ]
    for title, analogy, where, without in ideas:
        story.append(P(title, h2))
        story.append(P(analogy, body))
        story.append(P(where, body))
        story.append(P(without, body))
    story.append(hybrid_diagram())
    story.append(P("Figure 2: Hybrid search in src/retrieve.py — meaning-based (vector) search and "
                   "exact-word (BM25) search each propose candidates; rank fusion (RRF) merges "
                   "them into the final top 5.", caption))

    # ---- Section 5 ----
    story.append(P("5. The numbers, explained for a manager", h1))
    story.append(P(
        "All figures below come from <b>eval/experiments.md</b> (baseline file "
        "<b>eval/results_20261217_185506.json</b>; final file "
        "<b>eval/results_20261218_163055.json</b>). Percentages use scored questions only; a run "
        "counts as valid only with zero errors.", body_first))
    story.append(P("<b>Correct answers</b> — of the 40 questions the documentation can answer, how "
                   "many got a correct answer (judge-verdict “correct”). Baseline 34/40 (85.0%), "
                   "final 37/40 (92.5%).", body))
    story.append(P("<b>Wrongly refused</b> — answerable questions the system wrongly declined to "
                   "answer. Baseline 5/40 (12.5%), final 0/40 (0.0%).", body))
    story.append(P("<b>Hallucination rate</b> — answers that invented facts not in the retrieved "
                   "passages, counted over all 50 questions. Baseline 0/50 (0.0%), final 0/50 (0.0%).", body))
    story.append(P("<b>Refusal accuracy</b> — of the 10 questions the documentation cannot answer, "
                   "how many were correctly refused. Baseline 10/10 (100.0%), final 10/10 (100.0%).", body))
    story.append(P("<b>Answer-in-context</b> — an LLM judge checks whether the retrieved passages "
                   "themselves contained the answer (regardless of the final answer text). "
                   "Baseline 34/40 (85.0%), final 37/40 (92.5%). This separates “search failed” "
                   "from “writing failed”. <b>Retrieval hit</b> (also in the log) checks whether the "
                   "expected source file appeared in the top 5: baseline 39/40 (97.5%), final "
                   "40/40 (100.0%).", body))
    rows = [header_row(["Metric", "Baseline", "Final (kept)"])]
    for metric, base_v, final_v in [
        ("Correct answers", "34/40 (85.0%)", "37/40 (92.5%)"),
        ("Wrongly refused", "5/40 (12.5%)", "0/40 (0.0%)"),
        ("Hallucination rate", "0/50 (0.0%)", "0/50 (0.0%)"),
        ("Refusal accuracy", "10/10 (100.0%)", "10/10 (100.0%)"),
        ("Answer-in-context", "34/40 (85.0%)", "37/40 (92.5%)"),
        ("Retrieval hit", "39/40 (97.5%)", "40/40 (100.0%)"),
    ]:
        rows.append(row(metric, base_v, final_v))
    story.append(styled_table(rows, [200, 150, CONTENT_W - 350]))
    story.append(P("Table 1: Baseline vs. final results from eval/experiments.md. The final run "
                   "changed only retrieval (Retrieval V2); prompt, model, and questions were the same.", caption))
    story.append(P("<b>What the test set honestly is.</b> Fifty questions stored in "
                   "<b>eval/questions.jsonl</b>: 40 the documentation can answer, 10 it cannot. "
                   "Answers were scored automatically by an LLM judge — the same Gemini model that "
                   "writes the answers — not by human raters. The same 50 questions were used for "
                   "every experiment, including the tuning decisions.", body))
    story.append(P("<b>Limits of these numbers.</b> (1) Small sample: one question is 2.5 percentage "
                   "points of the answerable score, so small differences are fragile. (2) Same-set "
                   "tuning: variants were chosen because they scored well on these exact questions. "
                   "(3) Judge bias: an LLM judge can mis-score, and here judge and answerer are the "
                   "same model. (4) One documentation version, English only.", body))
    story.append(P("<b>Unseen questions: missing.</b> No result on questions held back from tuning "
                   "exists in <b>eval/</b> — I checked. It matters because the final figures may be "
                   "optimistic for genuinely new questions; a held-out test would measure "
                   "generalisation. Until that is measured, the honest claim is “improved on our test "
                   "set”, not “92.5% on any question”.", body))

    # ---- Section 6 ----
    story.append(P("6. The experiments: tried, kept, reverted", h1))
    story.append(P(
        "The full log is <b>eval/experiments.md</b>. The keep-rule, written before the results: "
        "correct must go up, hallucination must stay within 0–2%, refusal accuracy must stay at or "
        "above 90%, and the run must have zero errors. Same model, same judge, same 50 questions "
        "throughout.", body_first))
    story.append(P("<b>Diagnosis first (baseline).</b> The 5 wrong refusals were all “Type A”: the "
                   "answer-bearing section existed in the documentation but ranked outside the top 5, "
                   "even though the right file was usually retrieved (<b>eval/BASELINE.md</b>). "
                   "Conclusion: a retrieval/chunking problem — so retrieval experiments came first.", body))
    story.append(P("<b>Experiment (a) — looser prompt: reverted.</b> The refusal rule was relaxed to "
                   "“answer with partial information when relevant”. Wrong refusals fell from 5 to 2, "
                   "but correct answers stayed at 34/40, one unanswerable question was answered "
                   "anyway (hallucination 0/50 → 1/50, 2.0%), and refusal accuracy fell to the 90% "
                   "floor. Correct did not rise, so the change was reverted and the strict baseline "
                   "prompt restored. Lesson for the client: asking the model to “try harder” moved "
                   "errors rather than removing them.", body))
    story.append(P("<b>Experiment (b1) — more passages (k=5 → 8): reverted.</b> Sending the model "
                   "eight passages instead of five let one missed section in (that question became "
                   "correct), but another question dropped from correct to partly correct and two "
                   "previously refused questions became wrong answers. Correct stayed 34/40, so this "
                   "too was reverted. Lesson: more context is not automatically better context.", body))
    story.append(P("<b>Fast retrieval variants (no AI answering calls).</b> To save time, "
                   "<b>eval/fast_check.py</b> compared search variants locally. <b>V1</b> (title + "
                   "heading text indexed, tiny chunks merged) scored 35/40 answer-in-context. "
                   "<b>V3</b> (smaller 300-word chunks) tied with V2 at 36/40 with identical misses "
                   "and was not adopted — no gain for extra complexity.", body))
    story.append(P("<b>Retrieval V2 — kept.</b> V2 combined the V1 chunking/indexing changes with "
                   "hybrid search (vector + BM25, fused with RRF), keeping the baseline prompt and "
                   "k=5. Verified locally at 36/40 answer-in-context by the fast check, then run "
                   "through the full evaluation once: correct 34/40 → 37/40 (92.5%), wrongly refused "
                   "5/40 → 0/40, hallucination 0/50 (0.0%), refusal accuracy 10/10 (100.0%), errors 0. "
                   "It met the keep-rule, so it became the shipped system. The changes live in "
                   "<b>src/chunker.py</b>, <b>src/index.py</b>, and <b>src/retrieve.py</b>.", body))

    # ---- Section 7 ----
    story.append(P("7. Problems we hit, and how they were solved", h1))
    story.append(P(
        "Each problem is told as symptom, cause, fix, lesson. Only what the repository files and "
        "git history actually show is included.", body_first))
    story.append(P("<b>Problem 1 — Regional blocks on cloud LLM APIs.</b>", h2))
    story.append(P("<b>Symptom:</b> early work records that one provider (Groq) was unusable from this "
                   "network — <b>eval/BASELINE.md</b> states “Groq is blocked from this network with "
                   "HTTP 403”, and <b>src/answer.py</b> still carries a plain-words 403 explanation "
                   "(<b>fatal_error_message()</b>) naming blocked region/network as a likely cause. "
                   "<b>Cause:</b> providers restrict some regions and networks; an HTTP 403 can mean "
                   "“your region/network is blocked” or “your key lacks permission”. <b>Fix:</b> the "
                   "provider is switchable by environment variables (<b>get_settings()</b> in "
                   "<b>src/answer.py</b>), so evaluation and the demo ran on Gemini "
                   "(<b>gemini-3.5-flash-lite</b>) while Groq support remains in the code; failures "
                   "are now classified (<b>classify_error()</b>: <b>region_blocked</b> vs "
                   "<b>auth_or_key</b>) instead of guessed at. <b>Lesson:</b> provider availability "
                   "is a deployment fact to check early — classify failures, never guess silently.", body))
    story.append(P("<b>Problem 2 — An error in the first evaluation run.</b>", h2))
    story.append(P("<b>Symptom:</b> the first complete-looking run "
                   "(<b>eval/results_20261217_183345.json</b> in the working repo) scored only 49 of "
                   "50 questions: question q025 failed with a dropped connection "
                   "(“RemoteDisconnected”), recorded as status “error” with no verdict. "
                   "<b>Cause:</b> a network drop during the answer call — not a wrong answer. "
                   "<b>Fix:</b> <b>eval/BASELINE.md</b> records that only q025 was re-run with "
                   "<b>python -m eval.run_eval --retry-errors</b>, after which the run completed "
                   "50/50 with 0 errors; the scoring rules in <b>eval/run_eval.py</b> state that a "
                   "failed call is recorded as “error” — never “wrong”, never a hallucination — and "
                   "<b>eval/experiments.md</b> declares a run valid only when errors = 0. "
                   "<b>Lesson:</b> “the system failed” and “the system answered wrongly” are "
                   "different failures; scoring must keep them apart or every network hiccup "
                   "silently becomes a quality problem. (The files show the error was excluded from "
                   "scoring rather than counted as wrong — the rules exist precisely to keep it that way.)", body))
    story.append(P("<b>Problem 3 — The answer was in the docs but never retrieved.</b>", h2))
    story.append(P("<b>Symptom:</b> baseline wrongly refused 5 answerable questions even though the "
                   "right source file usually appeared in the top 5. <b>Cause:</b> "
                   "<b>eval/BASELINE.md</b> diagnosed all five as “Type A”: the specific "
                   "answer-bearing section (sometimes a very short chunk, e.g. 44–77 words) ranked "
                   "outside the top 5 — section-level misses hidden by a good file-level hit rate. "
                   "<b>Fix:</b> Retrieval V2 — merge tiny chunks into neighbours, index page title + "
                   "heading with the text, and add BM25 keyword search fused with vector search "
                   "(<b>src/chunker.py</b>, <b>src/index.py</b>, <b>src/retrieve.py</b>), measured in "
                   "section 6. <b>Lesson:</b> measure the retrieval step separately from the answer "
                   "step (answer-in-context vs. correct), or you will “fix” the prompt when the "
                   "search is at fault.", body))
    story.append(P("<b>Problem 4 — Answers could hang for minutes.</b>", h2))
    story.append(P("<b>Symptom:</b> the live app could keep a visitor waiting through repeated retries; "
                   "separately, the very first visit after a restart waits while the index builds "
                   "(the loading text in <b>prepare_runtime()</b> in <b>app.py</b> warns the first "
                   "start “can take 1-2 minutes”). <b>Cause:</b> the pre-budget retry policy visible "
                   "in git history allowed 5 attempts, waits of 5+10+20+40 seconds between them, and "
                   "up to 60 seconds per HTTP call — by arithmetic from those constants, over "
                   "300 seconds of worst-case waiting, with no overall limit. "
                   "<b>Fix:</b> <b>ask_llm()</b> in <b>src/answer.py</b> now enforces one hard "
                   "30-second budget (<b>LLM_TIME_BUDGET_SECONDS</b>) covering retries and the single "
                   "fallback-model try, with shorter first waits (1s, doubling) and per-call timeouts "
                   "bounded by the remaining budget; expired budgets end in the honest busy message "
                   "plus passages. Startup work is cached per process (<b>prepare_runtime()</b>, "
                   "<b>warm_up()</b>). <b>Lesson:</b> retries without a total time budget are a hang "
                   "waiting to happen — bound the whole operation, not each try.", body))

    # ---- Section 8 ----
    story.append(P("8. What can go wrong in production", h1))
    story.append(P(
        "“Built” means the protection exists in the code today. “Idea only” means it is not built; "
        "saying so plainly protects credibility with a client.", body_first))
    rows = [header_row(["Risk", "What the system does today", "Status"])]
    for risk, what, status in [
        ("Wrong answers despite citations",
         "Prompt forbids outside knowledge (build_prompt); every answer shows its cited passages for checking; unanswerable questions get the exact refusal sentence. Measured hallucination 0/50 on the test set — not a guarantee for new questions.",
         "<b>Built</b> (mitigation, not a guarantee)"),
        ("Outdated documents",
         "The app searches the snapshot in data/chunks.jsonl. Updating means re-downloading docs (src/fetch_docs.py), re-chunking (src/chunker.py), and rebuilding the index — a manual procedure, documented in data/README.md. No automatic freshness check exists.",
         "<b>Partly built</b> (manual process; automation is an idea)"),
        ("AI provider outage or overload",
         "Failures are classified and logged (classify_error, _log_llm_failure); visitors get a cause-specific message with the retrieved passages still shown; one fallback model gets a try (LLM_FALLBACK_MODEL); the health check also tries the fallback and the footer shows the last-call status.",
         "<b>Built</b>"),
        ("Quota limits (free tiers)",
         "Cause-specific quota message; fallback model on quota errors; app-level caps — 10 questions per session and a shared daily cap (src/limits.py, default 200/day). On the free tier, answers pause at the limit and passages still show.",
         "<b>Built</b>"),
        ("Confidential data leaving your network",
         "Only the question and the top passages are sent to the AI provider; the API key is never logged (messages are redacted in _redact) and prompts are never logged. There is no built-in redaction of sensitive document content and no access control in the app — provider choice, region, and retention terms remain the client’s decision.",
         "<b>Partly built</b> (key/prompt logging protected; data controls are an idea)"),
        ("Cost growth",
         "Hard per-question time budget and daily/session caps bound usage; token use was measured (≈1,703 input + 42 output tokens per question on the eval set) so cost scales predictably — see section 9. Billing alerts and spend caps are provider-side settings, not built into the app.",
         "<b>Partly built</b> (caps built; billing alerts are an idea)"),
    ]:
        rows.append(row(risk, what, status))
    story.append(styled_table(rows, [120, CONTENT_W - 120 - 105, 105]))
    story.append(P("Table 2: Production risks and the honest state of each protection.", caption))

    # ---- Section 9 ----
    story.append(P("9. Cost, in plain numbers", h1))
    story.append(P(
        "Token use was <b>measured</b> (2026-12-18): building the prompt for each of the 50 "
        "evaluation questions — question plus top 5 passages — averaged <b>1,703 input tokens</b> "
        "per question, and the stored answers from the final evaluation run averaged "
        "<b>42 output tokens</b> per question. Counting used the <b>tiktoken</b> cl100k tokenizer "
        "as the measuring method; Gemini’s own tokenizer differs slightly, so treat the counts as "
        "close estimates, not billing-grade figures.", body_first))
    story.append(P(
        "Prices were read from the official Gemini pricing page on <b>2026-12-18</b> "
        "(https://ai.google.dev/gemini-api/docs/pricing): <b>gemini-3.5-flash-lite</b> is free on "
        "the free tier, and on the paid Standard tier it costs <b>$0.30 per 1M input tokens</b> "
        "and <b>$2.50 per 1M output tokens</b> (output price includes thinking tokens). "
        "At measured usage that works out to roughly $0.51 of input + $0.11 of output ≈ "
        "<b>$0.62 per 1,000 questions</b> — an <b>estimate</b>. Thinking tokens are billed as "
        "output but were not recorded in the results files, so they are <b>not measured</b> here "
        "and would add to the output part. On the free tier, the same usage costs $0 until the "
        "daily quota stops AI answers (passages still show). The search half of the system "
        "(embeddings, Chroma, BM25) runs locally and costs nothing per question.", body))

    # ---- Section 10 ----
    story.append(P("10. The 15 questions a client is most likely to ask", h1))
    story.append(P("Short, honest answers you can say aloud. Each answer is tied to something "
                   "measured or built — where the truthful answer is “not measured” or “not built”, "
                   "it says so.", body_first))
    qa = [
        ("Can it be 100% accurate?",
         "No system built on an AI model can promise that, and I won’t. On our 50-question test set "
         "the final version answered 37 of 40 answerable questions correctly with zero invented "
         "facts and zero wrong refusals — but that set is small and was used during tuning. What the "
         "system does guarantee structurally is narrower: answers can only restate the passages "
         "shown beside them, and when nothing matches it refuses instead of inventing. Treat the "
         "citations as the audit trail, and keep human review for consequential decisions."),
        ("Where does our data go?",
         "The search runs on the machine hosting the app — documents, embeddings, and the index "
         "never leave it. Only two things go to the AI provider (Google, for Gemini) per question: "
         "the visitor’s question and the top five matched passages, so the model can write the "
         "answer. The API key and the full prompt are never written to logs. What I cannot control "
         "inside the app is the provider’s own retention terms, which is why the provider choice "
         "is a deliberate decision — and why documents you may not share with a third-party API "
         "should not be indexed without extra safeguards, which are not built today."),
        ("What does it cost per month?",
         "The search side costs nothing per question because it runs locally. The AI side depends "
         "on question volume: measured on our test set, one question uses about 1,703 input tokens "
         "and 42 output tokens, which at today’s paid Gemini prices (checked 2026-12-18) is about "
         "$0.62 per 1,000 questions — an estimate that excludes thinking tokens, which we did not "
         "measure. So 10,000 questions a month would be roughly $6 at those rates, before any "
         "hosting cost. On the free tier it is $0 until the daily quota pauses AI answers; the app "
         "also enforces its own daily cap (default 200 questions) which you can set to bound spend."),
        ("What if the AI provider is down?",
         "Visitors still get value: the app classifies the failure (overloaded, timeout, quota, "
         "auth, region, model, other), logs it safely, shows a message that names the actual cause, "
         "and displays the most relevant passages without an AI-written answer. Before giving up it "
         "tries a second, fallback model once within a 30-second budget. The footer status line "
         "(reachable / limit reached / unavailable) always reflects the last call, so you can see "
         "the state at a glance. Search itself is local, so retrieval keeps working during an "
         "AI outage."),
        ("How do we update the documents?",
         "Re-run the three offline steps, then restart/redeploy the app: download your documents "
         "(src/fetch_docs.py does this for FastAPI’s public docs; for your own documents the same "
         "step is “export the approved documents”), rebuild the chunks (src/chunker.py), and rebuild "
         "the local index (src/index.py) — on the hosted demo the index rebuilds automatically on "
         "first start from data/chunks.jsonl. There is no automatic freshness check today, so "
         "updates are a deliberate, repeatable procedure owned by whoever maintains the documents."),
        ("How long to adapt this to our documents?",
         "Honestly: nobody can price that from this repo alone, because it depends on your "
         "documents’ format and quality, and on building a test set from your real questions — that "
         "evaluation step is what makes the result trustworthy and it is most of the work. The "
         "reusable parts already exist (chunking, hybrid search, cited answers, refusal handling, "
         "evaluation harness in eval/). A sensible first step is a one-document pilot with a small "
         "test set, measured before any wider rollout."),
        ("Who owns the code?",
         "This project’s code is MIT-licensed (see the LICENSE file): you may use, modify, and "
         "redistribute it, including commercially, keeping the license notice. The FastAPI "
         "documentation it indexes remains under FastAPI’s own MIT license. For a client build, "
         "ownership and license terms for the delivered system would be agreed in the contract — "
         "the public code here is a starting point, not a lock-in."),
        ("What do you need from us?",
         "Four things: the documents in a readable form (Markdown, HTML, or text export works "
         "best); a named owner who keeps them current; an AI provider account paid by you (for "
         "example a Gemini API key) plus a hosting decision; and a set of real questions — including "
         "questions the documents should refuse — for honest testing. docs/CLIENT_OVERVIEW.md lists "
         "the same needs in one page you can hand over."),
        ("What happens when the documents don’t contain the answer?",
         "The model is instructed to reply with one exact sentence — “I don't know based on the "
         "documentation.” — and the app shows a distinct “Not in the documentation” result with "
         "example questions, never an invented answer. On the test set, all 10 deliberately "
         "unanswerable questions were refused correctly in both baseline and final runs. That "
         "behaviour is the main defence against confident nonsense."),
        ("Can visitors trust an answer just because it has citations?",
         "Citations make an answer checkable, not automatically right: the model could still "
         "misstate a passage. What the design gives you is verification in seconds — the passage "
         "sits beside the claim, numbered to match. In evaluation we also measured whether the "
         "retrieved passages contained the answer at all (answer-in-context), which found search "
         "failures that answer-scoring alone would have misattributed to the writer."),
        ("Which languages does it cover?",
         "English only in this build: the indexed snapshot is the English FastAPI documentation "
         "(docs/en/docs), and nothing in the repo measures other languages. Supporting another "
         "language would mean indexing documentation in that language and re-measuring — treat it "
         "as new work, not a switch to flip."),
        ("How fast is it, and what if it hangs?",
         "Every AI call now lives inside a hard 30-second budget for the whole question — retries "
         "and the fallback-model try included — after which the visitor gets the busy message plus "
         "passages instead of an endless wait. Two honest caveats: the very first visit after a "
         "restart waits while the local index builds (the loading screen says so), and “fast” on "
         "the free tier still depends on the provider’s current load, which is why the budget and "
         "the fallback exist."),
        ("Can it use our existing helpdesk or website?",
         "The interface here is a standalone Streamlit page, chosen so the whole system could be "
         "demonstrated and tested cheaply. The parts a client usually keeps — chunking, hybrid "
         "search, the answering pipeline, evaluation — are plain Python functions (src/retrieve.py, "
         "src/answer.py) that other front-ends can call. Embedding this exact page into an existing "
         "site is not built; adapting it is client work, scoped after a pilot."),
        ("What testing was actually done?",
         "Three layers, all in the repo: automated unit tests (71 tests, no network) covering the "
         "pipeline, failure classification, fallback, time budget, limits, and the page itself "
         "(tests/); a 50-question end-to-end evaluation with baseline/final results files "
         "(eval/); and screenshot checks of all four states — home, answered, refused, AI-down — "
         "on desktop and mobile (docs/screenshots/). What was not done: human scoring of answers "
         "and any test on questions held back from tuning — both are named as gaps in section 5."),
        ("What would you improve next, honestly?",
         "In order: a held-out question set the tuning never sees, so the accuracy claim can be "
         "stress-tested; human spot-checks of judged answers; automatic document-update and "
         "freshness signalling; and access control if the audience is not public. Each is an idea, "
         "not built code — the guide marks them as such wherever they appear (section 8)."),
    ]
    for i, (q, a) in enumerate(qa, start=1):
        story.append(P(f"<b>Q{i}. {q}</b>", body))
        story.append(P(a, body))

    # ---- Section 11 ----
    story.append(P("11. Your 60-second summary and 3-minute demo", h1))
    story.append(P("<b>The 60-second spoken summary</b> (about 150 words — breathe normally, this "
                   "takes just over a minute):", body_first))
    story.append(P(
        "“This app answers questions about FastAPI using only the official documentation. When you "
        "ask something, it searches the docs locally — by meaning and by exact keyword — takes the "
        "five most relevant passages, and has an AI model write an answer citing those passages. "
        "The passages sit right beside the answer, so anyone can check it in seconds. If the answer "
        "isn’t in the docs, it says so instead of inventing one. I measured it on 50 test questions: "
        "correct answers rose from 85% to 92.5% after I fixed how passages are retrieved, with zero "
        "invented facts — and two changes that didn’t help were tested and reverted. Everything — "
        "code, test questions, results, even the failed experiments — is in the public repository.”", quote_style))
    story.append(P("<b>The 3-minute live demo.</b> Open the live demo "
                   "(https://fastapi-docs-llm.streamlit.app/). If it is the first visit after a "
                   "restart, say: “The search index is building — this happens once after a restart "
                   "and the loading message explains it.” Then, in this order:", body))
    demo_steps = [
        "<b>Ask a question with a known good answer</b> — click “How do I add CORS middleware to a "
        "FastAPI app?” While it loads, say: “The status line tells you what is happening — first it "
        "searches the documentation locally, then the AI writes the answer from those passages.” "
        "When it lands, point at one amber citation, expand its source (“Show passage”), and say: "
        "“Every claim points at its passage — you never have to take the AI’s word for anything.”",
        "<b>Ask something the docs cannot answer</b> — type “How do I bake a chocolate cake?” Say: "
        "“Same system, unfair question — watch what honesty looks like.” Point at the “Not in the "
        "documentation” result and the working example questions, and say: “It refuses rather than "
        "inventing, and it offers questions it can answer.”",
        "<b>Show the trust furniture quickly</b> — scroll to “How this works” and the measured "
        "results (37/40 correct, 0 hallucinations on our test set), then the footer: session "
        "counter, shared daily counter, and “AI answer service: reachable”. Say: “Limits and service "
        "health are visible to the visitor, not hidden — and the full experiment log behind these "
        "numbers is public in the repository.”",
        "<b>If the AI service is slow:</b> say “Individual AI calls are capped by a 30-second budget "
        "for the whole question, retries included — after today’s fix it cannot hang forever. If the "
        "budget runs out you get this busy message, and the passages still appear.” Total demo time "
        "stays predictable because the budget, not hope, bounds the wait.",
        "<b>If the passages-only fallback appears:</b> say “This is the degraded mode working as "
        "designed: the AI service is unreachable or its free quota is used up, so instead of an "
        "error page you still get the retrieved passages to read yourself, plus a ‘Try again’ "
        "button. The footer status shows the cause, and the server log shows the classified reason "
        "— quota, overloaded, timeout — without ever logging the API key.” Then either click "
        "“Try again” or move on; do not apologise for the machinery, explain it.",
    ]
    for item in demo_steps:
        story.append(P(item, body))

    # ---- Section 12 ----
    story.append(P("12. Self-test: can you defend it?", h1))
    story.append(P("Answer aloud in one or two sentences each. The answer key starts on the last "
                   "page — no peeking.", body_first))
    questions = [
        "In one sentence, what does this system do that a plain chatbot does not?",
        "What is an embedding, in your own words?",
        "Why does the search use keyword matching (BM25) on top of vector search?",
        "What does RRF do, and where is it in the code?",
        "Walk through one question: which file and function handle the search step?",
        "Where does the refusal sentence come from, and what does the app show instead of an answer?",
        "How are citations turned back into full passages on screen? Name the two functions.",
        "What are the four headline metrics, and what were the final values?",
        "What is honest to say about the 50-question test set?",
        "Does an unseen-questions result exist? Why does its absence matter?",
        "Which experiment raised hallucinations, and what happened numerically?",
        "Why was sending 8 passages reverted even though one question improved?",
        "Name the fix inside Retrieval V2 — there were three ingredients.",
        "What does the 30-second budget cover, and what does the visitor see when it runs out?",
        "If the client asks “where does our data go?”, what is the accurate answer in two sentences?",
    ]
    for i, q in enumerate(questions, start=1):
        story.append(P(f"<b>{i}.</b> {q}", body))

    # ---- Answer key (new page) ----
    story.append(PageBreak())
    story.append(P("Answer key", h1))
    answers = [
        "It answers only from supplied documentation passages, shows them beside every answer, and refuses when they contain no answer — instead of answering from general model memory.",
        "An embedding turns text into a list of numbers (a vector) capturing meaning, so similar meanings get similar numbers and can be found by closeness. Here: sentence-transformers model in src/index.py, stored in Chroma.",
        "Vector search can miss rare exact technical terms (e.g. python-multipart, convert_underscores); BM25 keyword search prizes those exact words. Hybrid fixes both failure modes.",
        "Reciprocal Rank Fusion merges the vector and BM25 rankings into one list, rewarding items ranked highly by either. It is in src/retrieve.py (RRF_K=60, 30 candidates from each side, top 5 kept).",
        "Searching happens in retrieve() in src/retrieve.py, called from ask_question() in app.py (and again inside answer() in src/answer.py for the prompt).",
        "The prompt built by build_prompt() in src/answer.py mandates the exact sentence “I don't know based on the documentation.” The app then shows the “Not in the documentation” result with working examples (DONT_KNOW_INFO in app.py).",
        "cited_sources() in src/answer.py extracts [n] markers to source files/headings; cited_passages() in app.py matches each to its full passage text, keeping the numbers; show_sources()/passage_note_html() render them.",
        "Correct 37/40 (92.5%); wrongly refused 0/40 (0.0%); hallucination 0/50 (0.0%); refusal accuracy 10/10 (100.0%) — final run, eval/experiments.md. (Answer-in-context was also 37/40.)",
        "50 questions (40 answerable, 10 unanswerable) in eval/questions.jsonl, scored automatically by an LLM judge (same Gemini model), not humans; the same set was used for every experiment, so figures are a small-sample comparison.",
        "No — no held-out/unseen result exists in eval/. It matters because tuning on the same questions can overstate accuracy on genuinely new questions; the honest claim today is improvement on our test set.",
        "Experiment (a), the looser prompt: hallucination rose 0/50 → 1/50 (2.0%), refusal accuracy fell 100% → 90%, correct stayed 34/40 — so it was reverted.",
        "k=8 fixed one question but dropped another from correct to partly and turned two refusals into wrong answers; correct stayed 34/40, failing the keep-rule.",
        "Merge tiny chunks into neighbours (src/chunker.py); index page title + heading with the chunk text (src/index.py); hybrid vector + BM25 search fused with RRF (src/retrieve.py).",
        "The whole ask_llm() operation in src/answer.py — retries plus the one fallback try — inside LLM_TIME_BUDGET_SECONDS. On exhaustion the visitor gets the busy message (overloaded/timeout wording) with the passages still shown.",
        "Search (documents, embeddings, index) stays on the hosting machine; only the visitor’s question and the top passages are sent to the AI provider per answer. API keys and prompts are never logged; provider retention terms are the client’s decision, and content redaction/access control are not built.",
    ]
    key_body = ParagraphStyle("KeyBody", parent=body, spaceAfter=4)
    for i, a in enumerate(answers, start=1):
        story.append(P(f"<b>{i}.</b> {a}", key_body))
    story.append(P("End of guide. Rebuild anytime with: python docs/build_guide.py", caption))

    doc = GuideDoc(str(OUT_FILE))
    doc.multiBuild(story)
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    build()
