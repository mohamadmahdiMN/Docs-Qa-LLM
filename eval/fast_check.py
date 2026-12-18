"""Fast retrieval-only answer-in-context check (no answering LLM calls).

Run from the project root:
    python -m eval.fast_check
    python -m eval.fast_check --chunks-file <path> --chroma-dir <path> --hybrid

For each answerable question:
1. Retrieve top-k passages (local embeddings; optional hybrid vector + BM25 with RRF).
2. Reuse the cached context-judge verdict when the exact question/reference/passages
   combination was already judged in eval/judge_cache.json.
3. Otherwise run a programmatic keyword check: reference-answer content terms are
   weighted by IDF in the corpus and technical identifiers must appear in the context.

This script never calls an answering LLM, so it finishes in seconds.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import context_key, load_judge_cache
from src.index import COLLECTION_NAME, MODEL_NAME, ROOT as PROJECT_ROOT

QUESTIONS_FILE = ROOT / "eval" / "questions.jsonl"
DEFAULT_CHUNKS_FILE = ROOT / "data" / "chunks.jsonl"
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma"
DEFAULT_PROVIDER = "gemini"
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash-lite"

RRF_K = 60          # reciprocal rank fusion constant
CANDIDATES = 30     # candidates from each retriever before fusing ranks

STOPWORDS = set("""a an the and or but if then than so because as of to in on at by for from with
without into over under about after before between through during is are was were be been being do does
did doing have has had having can could should would may might must will shall this that these those it its
they them their there here you your yours we our ours i me my mine he she his her not no yes use used using
also more most such only same other any all some each every both few many much very just like example
examples e g eg etc based according page docs documentation say says said way""".split())


def file_title(source):
    """Read the page title (first H1) from the raw Markdown file; fallback to filename."""
    path = PROJECT_ROOT / source
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return Path(source).stem.replace("-", " ").replace("_", " ").title()


def stem(word):
    word = word.lower()
    for suffix in ("ization", "ations", "ation", "ingly", "edly", "ing", "ies", "ied", "ers", "er", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def words_in(text):
    """Split text into lowercase word parts (keeps compound identifiers as one token too)."""
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.\-/:]*", text.lower())
    out = []
    for token in raw:
        token = token.strip(".,;:()[]`\"'")
        if not token:
            continue
        parts = [token] + [p for p in re.split(r"[_\-/:.]", token) if p]
        for part in parts:
            part = part.strip(".")
            if len(part) >= 2 and part not in STOPWORDS and not part.isdigit():
                out.append(part)
    return out


def technical_terms(reference_answer):
    """Code-looking tokens from the reference answer (identifiers, CamelCase, numbers)."""
    found = []
    for match in re.finditer(r"[A-Za-z0-9_./:\-]+", reference_answer):
        token = match.group(0).strip(".,;:()'\"")
        if len(token) < 2:
            continue
        has_structure = any(ch in token for ch in "_./-:") or any(ch.isdigit() for ch in token)
        is_camel = bool(re.search(r"[a-z][A-Z]", token) or re.search(r"[A-Z]{2,}", token))
        if (has_structure or is_camel) and token.lower() not in {"http", "https", "e.g"}:
            found.append(token)
    return list(dict.fromkeys(found))


def build_idf(chunks):
    """Inverse document frequency for stems over the chunk corpus."""
    df = Counter()
    for chunk in chunks:
        text = f"{chunk.get('title', '')} {chunk.get('heading', '')} {chunk['text']}"
        df.update(set(stem(t) for t in words_in(text)))
    total = len(chunks)
    return lambda term: math.log((total + 1) / (df.get(stem(term), 0) + 1)) + 1


def keyword_check(reference_answer, passages, idf):
    """Programmatic key-fact check: IDF-weighted coverage >= 0.5 and >= 50% tech identifiers."""
    context_text = "\n".join(
        f"{p.get('source', '')} {p.get('heading', '')} {p['text']}" for p in passages
    ).lower()
    context_stems = set(
        stem(t)
        for p in passages
        for t in words_in(f"{p.get('source', '')} {p.get('heading', '')} {p['text']}")
    )
    terms = list(dict.fromkeys(stem(t) for t in words_in(reference_answer)))
    present = [t for t in terms if t in context_stems]
    missing = [t for t in terms if t not in context_stems]
    total_weight = sum(idf(t) for t in terms) or 1.0
    coverage = sum(idf(t) for t in present) / total_weight

    tech = technical_terms(reference_answer)
    tech_present = [t for t in tech if t.lower() in context_text]
    tech_missing = [t for t in tech if t.lower() not in context_text]
    tech_ratio = len(tech_present) / len(tech) if tech else 1.0
    in_context = coverage >= 0.5 and tech_ratio >= 0.5

    missing_key = sorted(missing, key=lambda t: -idf(t))[:6]
    return {
        "in_context": in_context,
        "coverage": round(coverage, 3),
        "tech_ratio": round(tech_ratio, 3),
        "missing_key_facts": missing_key,
        "missing_technical_terms": tech_missing,
    }


def tokenize_for_bm25(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_bm25(chunks):
    from rank_bm25 import BM25Okapi

    corpus = []
    for chunk in chunks:
        text = chunk.get("bm25_text") or (
            f"{chunk.get('title', '')}\n{chunk.get('heading', '')}\n{chunk['text']}"
        )
        corpus.append(tokenize_for_bm25(text))
    return BM25Okapi(corpus)


def retrieve_variant(question, k, chunks, chunks_by_id, collection, model, bm25, hybrid):
    """Retrieve top-k passages locally: vector search or hybrid vector + BM25 with RRF."""
    query_vector = model.encode([question]).tolist()
    n_results = min(max(CANDIDATES, k), len(chunks))
    found = collection.query(
        query_embeddings=query_vector,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    vector_ids = found["ids"][0]
    vector_results = []
    for chunk_id, text, meta, distance in zip(
        vector_ids, found["documents"][0], found["metadatas"][0], found["distances"][0]
    ):
        vector_results.append({
            "id": chunk_id,
            "source": meta["source"],
            "heading": meta["heading"],
            "text": text,
            "score": 1 - distance,
        })

    if not hybrid:
        return vector_results[:k]

    bm25_scores = bm25.get_scores(tokenize_for_bm25(question))
    bm25_order = sorted(range(len(chunks)), key=lambda i: (-bm25_scores[i], chunks[i]["id"]))

    fused = {}
    for rank, chunk_id in enumerate(vector_ids[:CANDIDATES], start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, index in enumerate(bm25_order[:CANDIDATES], start=1):
        chunk_id = chunks[index]["id"]
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)

    ordered_ids = sorted(fused, key=lambda cid: (-fused[cid], cid))
    results = []
    for chunk_id in ordered_ids[:k]:
        chunk = chunks_by_id[chunk_id]
        results.append({
            "id": chunk_id,
            "source": chunk["source"],
            "heading": chunk["heading"],
            "text": chunk["text"],
            "score": fused[chunk_id],
        })
    return results


def load_questions():
    with QUESTIONS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and json.loads(line)["answerable"]]


def run_check(chunks_file, chroma_dir, hybrid, k, provider, judge_model):
    chunks = load_chunks(chunks_file)
    chunks_by_id = {c["id"]: c for c in chunks}
    idf = build_idf(chunks)
    bm25 = build_bm25(chunks) if hybrid else None

    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    collection = chromadb.PersistentClient(path=str(chroma_dir)).get_collection(COLLECTION_NAME)
    judge_cache = load_judge_cache()

    rows = []
    missed = []
    for item in load_questions():
        passages = retrieve_variant(
            item["question"], k, chunks, chunks_by_id, collection, model, bm25, hybrid
        )
        key = context_key(
            provider, judge_model, item["question"], item["reference_answer"], passages
        )
        kw = keyword_check(item["reference_answer"], passages, idf)
        if key in judge_cache:
            in_context = judge_cache[key]["verdict"] == "yes"
            method = "judge_cache"
        else:
            in_context = kw["in_context"]
            method = "keyword"
        row = {
            "id": item["id"],
            "in_context": in_context,
            "method": method,
            "keyword_in_context": kw["in_context"],
            "keyword": kw,
            "retrieved_sources": [f"{p['source']} — {p['heading']}" for p in passages],
        }
        rows.append(row)
        if not in_context:
            missed.append(row)

    total = len(rows)
    hit_count = sum(1 for r in rows if r["in_context"])
    kw_count = sum(1 for r in rows if r["keyword_in_context"])
    cache_count = sum(1 for r in rows if r["method"] == "judge_cache")

    print(f"Chunks file: {chunks_file}")
    print(f"Chroma dir:  {chroma_dir}")
    print(f"Mode: {'hybrid (vector + BM25, RRF)' if hybrid else 'vector'} | k={k} | corpus chunks={len(chunks)}")
    print(f"Rate: {hit_count}/{total} ({100 * hit_count / total:.1f}%) | cached-judge={cache_count} keyword={total - cache_count}")
    print(f"Keyword-only rate (all {total}): {kw_count}/{total} ({100 * kw_count / total:.1f}%)")
    print(f"\nMissed questions ({len(missed)}):")
    for r in missed:
        kw = r["keyword"]
        detail = []
        if kw["missing_technical_terms"]:
            detail.append("missing ids: " + ", ".join(kw["missing_technical_terms"]))
        if kw["missing_key_facts"]:
            detail.append("missing key facts: " + ", ".join(kw["missing_key_facts"]))
        print(
            f"  {r['id']} [{r['method']}] coverage={kw['coverage']:.2f} tech={kw['tech_ratio']:.2f}"
            + (" | " + " | ".join(detail) if detail else "")
        )
        print(f"      top sources: {'; '.join(r['retrieved_sources'])}")
    return rows, hit_count, kw_count


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Fast local retrieval answer-in-context check.")
    parser.add_argument("--chunks-file", default=str(DEFAULT_CHUNKS_FILE))
    parser.add_argument("--chroma-dir", default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--hybrid", action="store_true", help="use vector + BM25 with RRF")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--provider", default=os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER)
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    rows, hit_count, kw_count = run_check(
        args.chunks_file, args.chroma_dir, args.hybrid, args.k, args.provider, args.judge_model
    )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "chunks_file": args.chunks_file,
                    "chroma_dir": args.chroma_dir,
                    "hybrid": args.hybrid,
                    "k": args.k,
                    "count": hit_count,
                    "total": len(rows),
                    "keyword_count": kw_count,
                    "rows": rows,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
