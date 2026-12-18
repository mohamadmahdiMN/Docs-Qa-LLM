"""Turn the chunks in data/chunks.jsonl into embeddings and store them in a local Chroma database.

Run from the project root:  python src/index.py
Safe to re-run: the old collection is deleted and rebuilt from scratch each time.

Each chunk is embedded together with its page title and section heading, so the
vector search sees which page and section the text belongs to. The stored passage
text itself stays unchanged.

Everything is free and runs on your own computer. The model is downloaded once
from Hugging Face and cached after that.
"""
import json
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---- Settings you can tune ----
# Small English model made for semantic search (384-dimensional vectors).
# Model card: https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1
MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
COLLECTION_NAME = "docs"
BATCH_SIZE = 64  # chunks embedded and stored at a time

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "data" / "chunks.jsonl"
CHROMA_DIR = ROOT / "data" / "chroma"


def load_chunks():
    """Read data/chunks.jsonl: one JSON chunk per line."""
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embedding_text(chunk):
    """File title + section heading + chunk text, used only for embedding."""
    return f"{chunk.get('title', '')}\n{chunk.get('heading', '')}\n{chunk['text']}"


def index_is_ready():
    """Return True when the Chroma index exists and has one entry per chunk."""
    if not CHROMA_DIR.exists() or not CHUNKS_FILE.exists():
        return False
    try:
        chunks = load_chunks()
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(COLLECTION_NAME)
        return collection.count() == len(chunks)
    except Exception:
        return False


def build_index():
    """Build the Chroma index from scratch and return the number of stored chunks."""
    start = time.perf_counter()

    if not CHUNKS_FILE.exists():
        raise SystemExit(f"{CHUNKS_FILE} not found. Run  python src/chunker.py  first.")
    chunks = load_chunks()
    print(f"Chunks to index: {len(chunks)}", flush=True)

    print(f"Loading embedding model: {MODEL_NAME} (downloaded and cached on first run)", flush=True)
    model = SentenceTransformer(MODEL_NAME)

    # Start clean: remove the old collection if there is one, then create a new one.
    # We compute the vectors ourselves, so Chroma gets no embedding function.
    # "cosine" is the distance this model was trained for.
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )

    # Embed and store the chunks in batches, with a progress bar
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Indexing", unit="batch"):
        batch = chunks[i:i + BATCH_SIZE]
        vectors = model.encode([embedding_text(c) for c in batch], show_progress_bar=False)
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=vectors.tolist(),
            documents=[c["text"] for c in batch],  # the text is stored next to its vector
            metadatas=[
                {"source": c["source"], "heading": c["heading"], "words": c["words"]}
                for c in batch
            ],
        )

    # Sanity check: everything we sent must be in the database
    stored = collection.count()
    if stored != len(chunks):
        raise SystemExit(f"Problem: stored {stored} chunks but expected {len(chunks)}.")

    elapsed = time.perf_counter() - start
    print(f"\nDone: {stored} chunks stored in {CHROMA_DIR.relative_to(ROOT).as_posix()}/", flush=True)
    print(f"Total time: {elapsed:.1f} seconds", flush=True)
    return stored


def ensure_index():
    """Build the index only when it is missing or out of date. Returns True if built."""
    if index_is_ready():
        return False
    print("Search index missing or out of date; building it now...", flush=True)
    build_index()
    return True


def main():
    build_index()


if __name__ == "__main__":
    main()
