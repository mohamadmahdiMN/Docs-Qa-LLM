"""Find the chunks of the docs that best match a question.

Hybrid search: vector similarity (Chroma) plus BM25 keyword matching
(rank_bm25), fused with Reciprocal Rank Fusion (RRF). Both search the same
chunk text with its page title and section heading prepended.

Use it from the project root:
    python -m src.retrieve "How do I declare path parameters?"
    python -m src.retrieve "How do I enable CORS?" -k 3

Or from Python:
    from src.retrieve import retrieve
    results = retrieve("How do I enable CORS?", k=5)

Run  python src/chunker.py  and  python src/index.py  first.
"""
import argparse
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # hide a harmless Windows warning

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Use the same model, database and collection that index.py used
from src.index import CHROMA_DIR, COLLECTION_NAME, MODEL_NAME, ensure_index

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "data" / "chunks.jsonl"

RRF_K = 60        # standard Reciprocal Rank Fusion constant
CANDIDATES = 30   # take this many candidates from each retriever before fusing


def tokenize(text):
    """Lowercase alphanumeric tokens for BM25 (splits underscores and hyphens)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_text(chunk):
    """File title + heading + chunk text, the same text used for embeddings."""
    return f"{chunk.get('title', '')}\n{chunk.get('heading', '')}\n{chunk['text']}"


@lru_cache(maxsize=1)
def _load():
    """Load the model, database and BM25 index once, then reuse them."""
    if not CHUNKS_FILE.exists():
        raise SystemExit("No chunks found. Run  python src/chunker.py  first.")

    # A clean checkout (for example on a hosting platform) has no Chroma index,
    # so build it once from data/chunks.jsonl before loading the model.
    ensure_index()

    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    chunks_by_id = {c["id"]: c for c in chunks}
    bm25 = BM25Okapi([tokenize(bm25_text(c)) for c in chunks])

    model = SentenceTransformer(MODEL_NAME)
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    if collection.count() != len(chunks):
        raise SystemExit("The index is out of date. Run  python src/index.py  first.")
    return model, collection, chunks, chunks_by_id, bm25


def warm_up():
    """Load the model, index and BM25 data before the first user question."""
    _load()


def retrieve(question, k=5):
    """Return the k best chunks using hybrid vector + BM25 search fused with RRF.

    Each result is a dict with: source, heading, text, score.
    The score is the RRF fusion score (higher means a better combined rank).
    """
    model, collection, chunks, chunks_by_id, bm25 = _load()

    # 1. Vector candidates from Chroma.
    vector = model.encode([question]).tolist()
    n_results = min(max(CANDIDATES, k), len(chunks))
    found = collection.query(
        query_embeddings=vector,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    vector_ids = found["ids"][0]

    # 2. BM25 keyword candidates over all chunks.
    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_order = sorted(range(len(chunks)), key=lambda i: (-bm25_scores[i], chunks[i]["id"]))

    # 3. Reciprocal Rank Fusion: 1/(RRF_K + rank) from each retriever, added together.
    fused = {}
    for rank, chunk_id in enumerate(vector_ids[:CANDIDATES], start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, index in enumerate(bm25_order[:CANDIDATES], start=1):
        chunk_id = chunks[index]["id"]
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)

    ordered_ids = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))
    results = []
    for chunk_id in ordered_ids[:k]:
        chunk = chunks_by_id[chunk_id]
        results.append({
            "source": chunk["source"],
            "heading": chunk["heading"],
            "text": chunk["text"],
            "score": fused[chunk_id],
        })
    return results


def main():
    # Windows consoles can choke on emoji and non-English letters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Search the FastAPI docs.")
    parser.add_argument("question", help="your question, in quotes")
    parser.add_argument("-k", type=int, default=5, help="how many chunks to return (default 5)")
    parser.add_argument("--preview", type=int, default=250, help="characters of text to show (default 250)")
    args = parser.parse_args()

    print(f"Question: {args.question}\n")
    for rank, r in enumerate(retrieve(args.question, args.k), start=1):
        preview = " ".join(r["text"].split())[:args.preview]
        print(f"{rank}. score {r['score']:.4f}  {r['source']}")
        print(f"   heading: {r['heading']}")
        print(f"   {preview}...\n")


if __name__ == "__main__":
    main()
