"""
Check the golden set before we score anything with it (decisions #23, #24).

A broken answer key silently scores good retrieval as a miss, so this runs first:
  1. shape:   every question has the fields and values the scorer expects
  2. gold:    every gold string exists word for word in the stored policy
  3. chunks:  every gold string sits whole inside at least one chunk, per chunker
              (if it crosses a chunk border, retrieval can never "find" it)

Run from the project root:
    venv/bin/python src/check_golden.py
"""
import json
import sys
from collections import Counter

from chunking import chunk_fixed, chunk_sections, join_pages
from store import PROJECT_ROOT
from verify import normalize_with_map

GOLDEN_PATH = PROJECT_ROOT / "data/eval/golden_set.json"
DOC_PATH = PROJECT_ROOT / "data/clean/swiggy_refund_policy.json"
EXPECTED = {"answered", "not_covered", "off_topic"}  # the statuses ask() can return on purpose


def norm(text: str) -> str:
    """Same normalization the quote verifier uses (whitespace, curly quotes, dashes)."""
    return normalize_with_map(text)[0]


# --- Piece 1: shape --------------------------------------------------------------------
def check_shape(items: list) -> list[str]:
    """Problems that would break or mislead the scorer, as readable messages."""
    problems = []
    for qid, n in Counter(q.get("id") for q in items).items():
        if n > 1:
            problems.append(f"{qid}: id used {n} times")
    for q in items:
        qid = q.get("id", "?")
        for field in ("id", "question", "expected", "gold"):
            if field not in q:
                problems.append(f"{qid}: missing field '{field}'")
        if q.get("expected") not in EXPECTED:
            problems.append(f"{qid}: expected={q.get('expected')!r}, must be one of {sorted(EXPECTED)}")
        if not isinstance(q.get("gold"), list):
            problems.append(f"{qid}: gold must be a list of strings")
        elif q.get("expected") == "answered" and not q["gold"]:
            problems.append(f"{qid}: answered but gold is empty (nothing to score retrieval against)")
        elif q.get("expected") == "off_topic" and q["gold"]:
            problems.append(f"{qid}: off_topic but has gold (an off-topic question has no clause)")
    return problems


# --- Piece 2: does each gold string exist in the policy? ---------------------------------
def where_it_breaks(gold_norm: str, doc_norm: str) -> str:
    """Longest matching prefix, so the owner sees exactly which words differ."""
    words = gold_norm.split(" ")
    for j in range(len(words) - 1, 0, -1):
        if " ".join(words[:j]) in doc_norm:
            return f'matches up to "...{" ".join(words[max(0, j - 6):j])}", breaks at "{" ".join(words[j:j + 5])}..."'
    return f'no match even for the first word: "{words[0]}"'


# --- Piece 3: does each gold string sit whole inside one chunk? ---------------------------
def chunks_containing(gold_norm: str, chunk_texts: list[str]) -> list[int]:
    return [i for i, text in enumerate(chunk_texts) if gold_norm in text]


def main() -> int:
    items = json.loads(GOLDEN_PATH.read_text())
    doc = json.loads(DOC_PATH.read_text())
    doc_norm = norm(join_pages(doc)[0])
    chunk_texts = {m: [norm(c["text"]) for c in fn(doc)]
                   for m, fn in (("sections", chunk_sections), ("fixed", chunk_fixed))}

    errors = check_shape(items)
    warnings = []
    for q in items:
        for i, g in enumerate(q.get("gold") or []):
            label = f'{q["id"]} gold[{i}]'
            g_norm = norm(g)
            if g_norm not in doc_norm:
                errors.append(f"{label}: NOT in the policy. {where_it_breaks(g_norm, doc_norm)}")
                continue
            for method, texts in chunk_texts.items():
                if not chunks_containing(g_norm, texts):
                    warnings.append(f"{label}: crosses a chunk border in '{method}', can never be retrieved whole")

    counts = Counter(q.get("expected") for q in items)
    print(f"{len(items)} questions: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"{sum(len(q.get('gold') or []) for q in items)} gold strings\n")
    for e in errors:
        print("ERROR  ", e)
    for w in warnings:
        print("WARN   ", w)
    print(f"\n{'PASS' if not errors else 'FAIL'}: {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
