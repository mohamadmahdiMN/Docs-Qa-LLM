"""Split the Markdown docs in data/raw/ into chunks and save them to data/chunks.jsonl.

Run from the project root:  python src/chunker.py
Uses only the Python standard library.

How it works:
1. Clean each file (remove front matter, code-include lines, HTML tags).
2. Split it at headings, so each section is one topic.
3. Merge very short sections into the next one.
4. If a section is longer than CHUNK_SIZE words, cut it into pieces
   at paragraph boundaries, repeating about OVERLAP words between pieces.
"""
import html
import json
import random
import re
import sys
from pathlib import Path

# ---- Settings you can tune ----
CHUNK_SIZE = 500         # maximum words per chunk (target)
OVERLAP = 80             # words repeated between pieces of a long section
MIN_SECTION_WORDS = 40   # sections shorter than this are merged into the next one
SMALL_CHUNK_WORDS = 100  # chunks shorter than this merge into a neighbor in the same file
NUM_EXAMPLES = 3         # random chunks to print at the end
PREVIEW_CHARS = 900      # how much of each example to print

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "chunks.jsonl"

# ---- Patterns ----
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")  # the "{ #first-steps }" at the end of headings
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")  # start or end of a code block
ADMONITION = re.compile(r"^///\s*(\w+)(?:\s*\|\s*(.*))?$")  # "/// tip" or "/// note | Title"
HTML_TAG = re.compile(r"</?(?:div|span|font|u|b|i|br|img|details|summary)\b[^>]*>")


def word_count(text):
    return len(text.split())


def update_fence(line, fence):
    """Track code blocks. Returns None outside code, or the opening marker inside code."""
    match = FENCE.match(line)
    if not match:
        return fence
    marker, rest = match.groups()
    if fence is None:
        return marker
    if marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
        return None
    return fence


def strip_html(line):
    """Remove layout tags such as <div> and <span>, and decode things like &apos;."""
    if HTML_TAG.search(line):
        return html.unescape(HTML_TAG.sub("", line))
    return line


# ---- Step 1: clean ----
def clean(text):
    # Remove the front matter block at the top of the file
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)

    out = []
    fence = None
    console = False  # True while inside a ```console block
    for line in text.split("\n"):
        new_fence = update_fence(line, fence)
        if fence is None and new_fence is not None:
            console = FENCE.match(line).group(2).strip().startswith("console")
        in_code = fence is not None or new_fence is not None
        fence = new_fence

        if in_code:
            # Only console output has HTML colour tags. Other code stays untouched.
            out.append(strip_html(line) if console else line)
            continue

        if line.startswith("{*"):  # points to a code file we do not have
            continue
        if line.strip() == "///":  # end of a tip/note box
            continue
        match = ADMONITION.match(line)
        if match:  # "/// tip" becomes "Tip:"
            title = match.group(2) or match.group(1)
            line = title[0].upper() + title[1:] + ":"
        out.append(strip_html(line))

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ---- Step 2: split at headings ----
def split_sections(text, fallback_heading):
    """Return a list of sections: {"heading", "heading_line", "lines"}."""
    current = {"heading": fallback_heading, "heading_line": "", "lines": []}
    sections = []
    fence = None
    for line in text.split("\n"):
        new_fence = update_fence(line, fence)
        in_code = fence is not None or new_fence is not None
        fence = new_fence

        match = None if in_code else HEADING.match(line)  # "#" inside code is not a heading
        if match:
            sections.append(current)
            title = ANCHOR.sub("", match.group(2)).strip()
            heading_line = f"{match.group(1)} {title}"
            current = {"heading": title, "heading_line": heading_line, "lines": [heading_line]}
        else:
            current["lines"].append(line)
    sections.append(current)
    return sections


def section_words(section):
    return word_count("\n".join(section["lines"]))


def body_words(section):
    """Words in the section, not counting heading lines."""
    return sum(word_count(line) for line in section["lines"] if not HEADING.match(line))


# ---- Step 3: merge short sections ----
def merge_small(sections):
    merged = []
    for section in sections:
        if merged:
            previous = merged[-1]
            small = section_words(previous) < MIN_SECTION_WORDS
            if small and section_words(previous) + section_words(section) <= CHUNK_SIZE:
                merged.pop()
                section = {
                    "heading": section["heading"],  # the heading closest to the main text
                    "heading_line": section["heading_line"],
                    "lines": previous["lines"] + section["lines"],
                }
        merged.append(section)
    return merged


# ---- Step 4: cut long sections ----
def to_blocks(lines):
    """Group lines into blocks: paragraphs split by blank lines. A code block stays whole."""
    blocks, current = [], []
    fence = None

    def flush():
        if current:
            blocks.append("\n".join(current))
            current.clear()

    for line in lines:
        new_fence = update_fence(line, fence)
        if fence is None and new_fence is not None:
            flush()  # a code block starts: close the paragraph before it
        if line.strip() == "" and new_fence is None:
            flush()
        else:
            current.append(line)
        if fence is not None and new_fence is None:
            flush()  # the code block just ended
        fence = new_fence
    flush()
    return blocks


def pack_lines(lines, size):
    """Group lines into pieces of at most `size` words. Cuts a single huge line by words."""
    pieces, current, count = [], [], 0
    for line in lines:
        words = line.split()
        if len(words) > size:
            if current:
                pieces.append("\n".join(current))
                current, count = [], 0
            for i in range(0, len(words), size):
                pieces.append(" ".join(words[i:i + size]))
            continue
        if current and count + len(words) > size:
            pieces.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += len(words)
    if current:
        pieces.append("\n".join(current))
    return pieces


def split_big_block(block):
    """Cut a block that is longer than CHUNK_SIZE. Code pieces keep their own ``` lines."""
    lines = block.split("\n")
    match = FENCE.match(lines[0])
    if not match:
        return pack_lines(lines, CHUNK_SIZE)

    marker = match.group(1)
    last = FENCE.match(lines[-1]) if len(lines) > 1 else None
    inner = lines[1:-1] if last and not last.group(2).strip() else lines[1:]
    return [f"{lines[0]}\n{piece}\n{marker}" for piece in pack_lines(inner, CHUNK_SIZE)]


def overlap_tail(blocks):
    """Pick the end of the finished chunk (about OVERLAP words) to repeat in the next one."""
    if OVERLAP <= 0:
        return []
    tail, total = [], 0
    for block in reversed(blocks):
        words = word_count(block)
        if total + words > OVERLAP:
            break
        tail.insert(0, block)
        total += words
    if tail:
        return tail

    # The last block alone is too big. Use its last words, but never cut code in half.
    last = blocks[-1]
    if FENCE.match(last.split("\n")[0]):
        return []
    words = last.split()[-OVERLAP:]
    for i, word in enumerate(words[:-1]):  # start at the beginning of a sentence if we can
        if word.endswith((".", "!", "?")):
            words = words[i + 1:]
            break
    return [" ".join(words)]


def pack_blocks(blocks):
    """Fill chunks with whole blocks until CHUNK_SIZE is reached."""
    # First make sure no single block is bigger than a chunk
    small_blocks = []
    for block in blocks:
        if word_count(block) > CHUNK_SIZE:
            small_blocks.extend(split_big_block(block))
        else:
            small_blocks.append(block)

    pieces = []
    current, count, new_words = [], 0, 0  # new_words ignores the repeated overlap text
    for block in small_blocks:
        words = word_count(block)
        if new_words > 0 and count + words > CHUNK_SIZE:
            pieces.append("\n\n".join(current))
            current = overlap_tail(current)
            count = sum(word_count(b) for b in current)
            new_words = 0
        current.append(block)
        count += words
        new_words += words
    if new_words > 0:
        pieces.append("\n\n".join(current))
    return pieces


def file_title(text, fallback):
    """Use the first H1 heading as the page title, else a readable filename."""
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback.replace("-", " ").replace("_", " ").title()


def merge_tiny_chunks(chunks, min_words=SMALL_CHUNK_WORDS):
    """Merge any chunk under min_words into a neighbor in the same file, repeatedly."""
    items = [dict(chunk) for chunk in chunks]

    def combine(first, second, heading):
        return {
            "source": first["source"],
            "heading": heading,
            "text": first["text"] + "\n\n" + second["text"],
            "words": first["words"] + second["words"],
        }

    while len(items) > 1:
        small_index = next((i for i, c in enumerate(items) if c["words"] < min_words), None)
        if small_index is None:
            break
        if small_index + 1 < len(items):
            neighbor = items[small_index + 1]
            items[small_index:small_index + 2] = [
                combine(items[small_index], neighbor, neighbor["heading"])
            ]
        else:
            neighbor = items[small_index - 1]
            items[small_index - 1:small_index + 1] = [
                combine(neighbor, items[small_index], neighbor["heading"])
            ]
    return items


# ---- Put it together ----
def chunk_file(path):
    source = path.relative_to(ROOT).as_posix()
    text = clean(path.read_text(encoding="utf-8"))
    sections = merge_small(split_sections(text, fallback_heading=path.stem))
    title = file_title(text, path.stem)

    chunks = []
    for section in sections:
        if body_words(section) == 0:  # only a heading, nothing to answer questions with
            continue
        pieces = pack_blocks(to_blocks(section["lines"]))
        for i, piece in enumerate(pieces):
            # Later pieces of a long section start with the heading, so they make sense alone
            heading_line = section["heading_line"]
            if i > 0 and heading_line and not piece.startswith(heading_line):
                piece = f"{heading_line}\n\n{piece}"
            chunks.append({
                "id": f"{source}#{len(chunks)}",
                "source": source,
                "heading": section["heading"],
                "text": piece,
                "words": word_count(piece),
            })

    chunks = merge_tiny_chunks(chunks, SMALL_CHUNK_WORDS)
    for i, chunk in enumerate(chunks):
        chunk["id"] = f"{source}#{i}"
        chunk["title"] = title
    return chunks


def main():
    # Windows consoles can choke on non-English letters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    files = sorted(RAW_DIR.rglob("*.md"))
    chunks = []
    for path in files:
        chunks.extend(chunk_file(path))

    with OUT_FILE.open("w", encoding="utf-8", newline="\n") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = [c["words"] for c in chunks]
    print(f"Files read: {len(files)}")
    print(f"Chunks created: {len(chunks)}  (saved to {OUT_FILE.relative_to(ROOT).as_posix()})")
    print(f"Words per chunk: min {min(sizes)}, average {sum(sizes) // len(sizes)}, max {max(sizes)}")

    for chunk in random.sample(chunks, min(NUM_EXAMPLES, len(chunks))):
        preview = chunk["text"][:PREVIEW_CHARS]
        if len(chunk["text"]) > PREVIEW_CHARS:
            preview += " [...]"
        print("\n" + "=" * 70)
        print(f"id: {chunk['id']}  |  heading: {chunk['heading']}  |  {chunk['words']} words")
        print("-" * 70)
        print(preview)


if __name__ == "__main__":
    main()
