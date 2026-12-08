"""
Retrieve: embed a question and find the top-5 nearest chunks.

  - search_pgvector: Postgres does the ranking (sql/002_match_chunks.sql)
  - (next step) search_numpy: the same cosine ranking written by hand

Run from the project root:
    venv/bin/python src/retrieve.py "Can I cancel my order after placing it?"
    venv/bin/python src/retrieve.py "Can I cancel my order after placing it?" fixed
"""
import json
import sys

import numpy as np

from store import EMBED_MODEL, connect

TOP_K = 5


# --- Piece 1: question -> vector ----------------------------------------------------
def embed_query(vo, question: str) -> list[float]:
    """Decision #13: questions are 'query' (chunks were stored as 'document').

    Same model as the chunks (EMBED_MODEL is imported from store.py, so the two
    can never drift apart).
    """
    return vo.embed([question], model=EMBED_MODEL, input_type="query").embeddings[0]


# --- Piece 2: pgvector search ---------------------------------------------------------
def search_pgvector(sb, query_vector: list[float], method: str = "sections",
                    k: int = TOP_K) -> list[dict]:
    """Ask Postgres for the k nearest chunks (cosine, decision #14)."""
    return sb.rpc("match_chunks", {
        "query_embedding": query_vector,
        "match_method": method,
        "match_count": k,
    }).execute().data


# --- Piece 2b: the same search, by hand in NumPy -----------------------------------
def load_vectors(sb, method: str = "sections") -> tuple[list[dict], np.ndarray]:
    """Fetch every chunk of one method, fresh from Supabase (decision #15).

    Returns the rows (text + shelf mark) and a matrix: one row of 1024 numbers per chunk.
    """
    rows = sb.table("chunks").select(
        "id, doc_name, method, chunk_index, section, page_start, page_end, page_breaks, content, embedding"
    ).eq("method", method).execute().data
    vectors = [r.pop("embedding") for r in rows]  # take the vectors out of the rows
    vectors = [json.loads(v) if isinstance(v, str) else v for v in vectors]
    return rows, np.array(vectors, dtype=np.float64)


def search_numpy(query_vector: list[float], rows: list[dict], matrix: np.ndarray,
                 k: int = TOP_K) -> list[dict]:
    """Cosine similarity by hand: (q . c) / (|q| * |c|) for every chunk c, top k."""
    q = np.array(query_vector, dtype=np.float64)
    dots = matrix @ q  # q . c for ALL chunks at once: one number per chunk
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q)  # |q| * |c| per chunk
    similarity = dots / lengths
    top = np.argsort(-similarity)[:k]  # positions of the k highest scores, best first
    return [{**rows[i], "similarity": float(similarity[i])} for i in top]


# --- Piece 3: command line ------------------------------------------------------------
def show(results: list[dict]) -> None:
    """Print the ranked chunks: score, shelf mark, and the start of the text."""
    for rank, r in enumerate(results, start=1):
        pages = f"p{r['page_start']}" + (f"-{r['page_end']}" if r["page_end"] != r["page_start"] else "")
        label = r["section"] or "(fixed chunk)"
        flat = " ".join(r["content"].split())
        print(f"{rank}. similarity {r['similarity']:.3f} | {r['method']} #{r['chunk_index']} | {pages} | {label[:50]}")
        print(f"   {flat[:110]}...\n")


def check(sb, query_vector: list[float], method: str = "sections") -> bool:
    """Session 2 exit test: pgvector and NumPy must agree on the same question vector."""
    db = search_pgvector(sb, query_vector, method)
    rows, matrix = load_vectors(sb, method)
    mine = search_numpy(query_vector, rows, matrix)

    print(f"{'rank':<6}{'pgvector':<22}{'numpy':<22}{'score gap':>10}")
    for rank, (a, b) in enumerate(zip(db, mine), start=1):
        gap = abs(a["similarity"] - b["similarity"])
        print(f"{rank:<6}{'#%d  %.6f' % (a['chunk_index'], a['similarity']):<22}"
              f"{'#%d  %.6f' % (b['chunk_index'], b['similarity']):<22}{gap:>10.1e}")

    same_order = [r["id"] for r in db] == [r["id"] for r in mine]
    max_gap = max(abs(a["similarity"] - b["similarity"]) for a, b in zip(db, mine))
    passed = same_order and max_gap < 1e-5
    print(f"\nsame chunks, same order: {same_order} | biggest score gap: {max_gap:.1e}")
    print("PASS: NumPy matches pgvector" if passed else "FAIL: the two searches disagree")
    return passed


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit('Usage: venv/bin/python src/retrieve.py "your question" [sections|fixed] [--check]')
    question = args[0]
    method = args[1] if len(args) > 1 else "sections"

    vo, sb = connect()
    query_vector = embed_query(vo, question)  # embed ONCE: both searches share it
    print(f"Q: {question}\n")
    if "--check" in sys.argv:
        sys.exit(0 if check(sb, query_vector, method) else 1)
    results = search_pgvector(sb, query_vector, method)
    print(f"Top {len(results)} '{method}' chunks (pgvector, cosine):\n")
    show(results)
