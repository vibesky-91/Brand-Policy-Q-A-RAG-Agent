"""
Evaluate retrieval: recall@k for the 'fixed' and 'sections' chunkers (decision #12),
scored against the golden set (decisions #23-#25).

A question is FOUND at k only if EVERY gold string sits inside the top-k chunks (#25).
Only questions with gold are scored; the rest have nothing to retrieve.

Cost: one Voyage call for all questions. No Sonnet, no Haiku.

Run from the project root:
    venv/bin/python src/evaluate.py
"""
import json
import sys

from dotenv import load_dotenv

from check_golden import GOLDEN_PATH, main as check_golden
from retrieve import load_vectors, search_numpy
from store import EMBED_MODEL, PROJECT_ROOT, connect
from verify import normalize_with_map

METHODS = ("fixed", "sections")
KS = (1, 3, 5)
RESULTS_PATH = PROJECT_ROOT / "data/eval/recall_results.json"


# --- Piece 1: embed every golden question in ONE Voyage call ----------------------------
def embed_questions(vo, questions: list[str]) -> list[list[float]]:
    """Batch of queries (decision #13: input_type='query'); stays inside the free tier (backlog #2)."""
    vectors = vo.embed(questions, model=EMBED_MODEL, input_type="query").embeddings
    assert len(vectors) == len(questions)
    return vectors


# --- Piece 2: at which rank does each gold string first appear? ----------------------------
def gold_ranks(gold: list[str], ranked_chunks: list[dict]) -> list[int | None]:
    """For each gold string: the 1-based rank of the first chunk that contains it whole,
    or None if no chunk does (it crosses a chunk border)."""
    texts = [normalize_with_map(c["content"])[0] for c in ranked_chunks]
    ranks = []
    for g in gold:
        g_norm = normalize_with_map(g)[0]
        ranks.append(next((i + 1 for i, t in enumerate(texts) if g_norm in t), None))
    return ranks


def found_at(ranks: list[int | None]) -> int | None:
    """Decision #25 ("all"): the question is found at the WORST rank among its gold strings."""
    return None if None in ranks else max(ranks)


# --- Piece 3: run it, print per question + summary, save for later comparison --------------
def main() -> None:
    if check_golden() != 0:  # never score against a broken answer key
        sys.exit("\nGolden set has errors: fix them first (venv/bin/python src/check_golden.py).")
    print()

    load_dotenv(PROJECT_ROOT / ".env")
    vo, sb = connect()
    items = [q for q in json.loads(GOLDEN_PATH.read_text()) if q["gold"]]
    qvecs = embed_questions(vo, [q["question"] for q in items])
    stores = {m: load_vectors(sb, m) for m in METHODS}  # one database read per method

    results = []
    for q, qv in zip(items, qvecs):
        row = {"id": q["id"], "expected": q["expected"], "n_gold": len(q["gold"])}
        for m, (rows, matrix) in stores.items():
            ranked = search_numpy(qv, rows, matrix, k=len(rows))  # rank ALL chunks once
            ranks = gold_ranks(q["gold"], ranked)
            row[m] = {"gold_ranks": ranks, "found_at": found_at(ranks),
                      "top3": [c["chunk_index"] for c in ranked[:3]]}
        results.append(row)

    fmt = lambda r: "-" if r is None else str(r)
    print(f"{'question':<17}{'gold':>4}  {'fixed: ranks -> found':<24}{'sections: ranks -> found':<26}")
    for r in results:
        cells = [f"{','.join(fmt(x) for x in r[m]['gold_ranks'])} -> {fmt(r[m]['found_at'])}" for m in METHODS]
        print(f"{r['id']:<17}{r['n_gold']:>4}  {cells[0]:<24}{cells[1]:<26}")

    n = len(results)
    print(f"\nrecall@k (all gold strings in top k), {n} questions with gold:")
    print(f"{'method':<10}{'chunks':>7}" + "".join(f"{'@' + str(k):>14}" for k in KS))
    summary = {}
    for m in METHODS:
        hits = {k: sum(1 for r in results if r[m]["found_at"] and r[m]["found_at"] <= k) for k in KS}
        summary[m] = {f"recall@{k}": hits[k] / n for k in KS}
        cells = "".join(f"{f'{hits[k]}/{n} ({100 * hits[k] / n:.0f}%)':>14}" for k in KS)
        print(f"{m:<10}{len(stores[m][0]):>7}{cells}")

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "questions": results}, indent=2))
    print(f"\nSaved per-question results to {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
