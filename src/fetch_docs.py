"""Download the English FastAPI docs (Markdown only) into data/raw/.

Run from the project root:  python src/fetch_docs.py
Uses only the Python standard library.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "fastapi/fastapi"
BRANCH = "master"
DOCS_FOLDER = "docs/en/docs"  # where the English docs live in the repo
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def get(url):
    """Download a URL and return the raw bytes."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main():
    # Pin to one commit, so the download is the same set of files all the way through
    commit = json.loads(get(f"https://api.github.com/repos/{REPO}/commits/{BRANCH}"))["sha"]
    print(f"Commit: {commit}")

    # One API call lists every file inside the docs folder
    tree_url = f"https://api.github.com/repos/{REPO}/git/trees/{commit}:{DOCS_FOLDER}?recursive=1"
    tree = json.loads(get(tree_url))
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a partial file list; cannot continue.")
    md_paths = [item["path"] for item in tree["tree"] if item["type"] == "blob" and item["path"].endswith(".md")]
    print(f"Downloading {len(md_paths)} Markdown files...")

    for rel_path in md_paths:
        target = (OUT_DIR / rel_path).resolve()
        # Safety check: never write outside data/raw/
        if OUT_DIR.resolve() not in target.parents:
            raise RuntimeError(f"Unsafe path from server: {rel_path}")
        raw_url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{DOCS_FOLDER}/{urllib.parse.quote(rel_path)}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(get(raw_url))

    print_stats()


def print_stats():
    """Print file count, total words and the 5 largest files."""
    files = sorted(OUT_DIR.rglob("*.md"))
    words = {}
    for f in files:
        words[f] = len(f.read_text(encoding="utf-8").split())

    print(f"\nFiles: {len(files)}")
    print(f"Total words: {sum(words.values())}")
    print("5 largest files:")
    for f in sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:5]:
        print(f"  {f.relative_to(OUT_DIR).as_posix()}: {f.stat().st_size} bytes, {words[f]} words")


if __name__ == "__main__":
    main()
