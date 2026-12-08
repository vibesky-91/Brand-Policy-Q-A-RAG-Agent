"""
Embed + store: chunk a cleaned document with BOTH chunkers (decision #12),
embed every chunk with voyage-4-lite, and save the rows in Supabase's `chunks`.

Run from the project root (re-running is safe: it replaces the document's rows):
    venv/bin/python src/store.py data/clean/swiggy_refund_policy.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import voyageai
from dotenv import load_dotenv
from supabase import create_client

from chunking import chunk_fixed, chunk_sections

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBED_MODEL = "voyage-4-lite"  # questions MUST use this same model later
EMBED_DIM = 1024  # must match the vector(1024) column (decision #4)


# --- Piece 1: connections + embedding --------------------------------------------
def connect():
    """Return (voyage_client, supabase_client), with keys read from .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    vo = voyageai.Client(max_retries=2)  # reads VOYAGE_API_KEY; retry temporary errors twice (#28)
    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    return vo, sb


def embed_documents(vo, texts: list[str]) -> list[list[float]]:
    """Embed chunk texts in ONE API call. Decision #13: chunks are 'document'.

    (Questions will be embedded with input_type="query" in the search step.)
    """
    result = vo.embed(texts, model=EMBED_MODEL, input_type="document")
    vectors = result.embeddings
    # fail loudly if Voyage returned the wrong count or size: a silent mismatch
    # would attach a vector to the wrong chunk or break the database insert
    assert len(vectors) == len(texts), "one vector per chunk expected"
    assert all(len(v) == EMBED_DIM for v in vectors), f"vectors must be {EMBED_DIM} long"
    return vectors


# --- Piece 2: chunks -> rows -> database -----------------------------------------
def to_rows(doc_name: str, chunks: list[dict], vectors: list[list[float]]) -> list[dict]:
    """One database row per chunk: exact text + shelf mark + vector."""
    return [
        {
            "doc_name": doc_name,
            "method": c["method"],  # 'fixed' or 'sections'
            "chunk_index": c["index"],
            "section": c.get("section"),  # fixed chunks have none -> empty
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "page_breaks": c["page_breaks"],  # decision #27: exact page per quote
            "n_words": c["n_words"],
            "content": c["text"],
            "embedding": vector,
        }
        for c, vector in zip(chunks, vectors)
    ]


def replace_document(sb, doc_name: str, rows: list[dict]) -> None:
    """Delete this document's old rows, then insert the new ones.

    Why not upsert? If a re-chunk produces FEWER chunks (say 9 -> 8), upsert
    would overwrite rows 0-7 but leave the old row 8 behind: a stale chunk
    that still shows up in search. Delete-then-insert leaves no leftovers.
    """
    sb.table("chunks").delete().eq("doc_name", doc_name).execute()
    sb.table("chunks").insert(rows).execute()


# --- Piece 3: run + verify ---------------------------------------------------------
def store(path: str) -> None:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc_name = Path(path).stem  # 'swiggy_refund_policy'
    chunks = chunk_fixed(doc) + chunk_sections(doc)

    vo, sb = connect()
    vectors = embed_documents(vo, [c["text"] for c in chunks])
    replace_document(sb, doc_name, to_rows(doc_name, chunks, vectors))

    # Read back what the database now holds and compare it with what we sent.
    saved = (sb.table("chunks").select("method, chunk_index, content, page_breaks, embedding")
             .eq("doc_name", doc_name).execute().data)
    sent = {(c["method"], c["index"]): (c, v) for c, v in zip(chunks, vectors)}
    assert len(saved) == len(sent), f"sent {len(sent)} rows, database has {len(saved)}"
    for row in saved:
        chunk, vector = sent[(row["method"], row["chunk_index"])]
        stored = row["embedding"]
        stored = json.loads(stored) if isinstance(stored, str) else stored
        assert row["content"] == chunk["text"], "stored text differs from the chunk!"
        assert row["page_breaks"] == chunk["page_breaks"], "stored page breaks differ!"
        # float32 rounding inside pgvector: compare with a tolerance (as in smoke test)
        assert np.allclose(stored, vector, atol=1e-6), "stored vector differs!"

    by_method = {m: sum(r["method"] == m for r in saved) for m in ("fixed", "sections")}
    print(f"Stored {len(saved)} chunks for '{doc_name}': {by_method}")
    print("Read-back check: every row's text and page breaks match exactly, every vector within 1e-6")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: venv/bin/python src/store.py data/clean/<doc>.json")
    store(sys.argv[1])
