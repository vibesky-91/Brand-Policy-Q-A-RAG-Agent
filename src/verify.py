"""
Verify: check that every quote really appears in the chunk it claims to come
from (decision #19: normalized match). No model involved: plain text search.

Run the built-in tests (no API calls) from the project root:
    venv/bin/python src/verify.py
"""
# --- Piece 1: normalize + check one quote --------------------------------------------
# Typography that never changes meaning in legal text -> one plain form.
TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
MIN_QUOTE_WORDS = 4  # "Buyer" alone would match almost anywhere: too short to be evidence


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize text, and remember where each kept character sat in the original.

    - any run of whitespace (spaces, line breaks) -> one space
    - curly quotes / dashes -> plain ones
    - everything else (letters, numbers, case, punctuation) untouched
    The position map lets us cut the matching span out of the ORIGINAL text,
    so the user sees the policy's own wording, not Sonnet's copy.
    """
    chars, positions = [], []
    for i, ch in enumerate(text):
        if ch.isspace():
            if chars and chars[-1] == " ":
                continue  # already have a space here: skip the rest of the run
            chars.append(" ")
        else:
            chars.append(ch.translate(TYPOGRAPHY))
        positions.append(i)
    return "".join(chars), positions


def verify_quote(quote: str, chunk: dict | None) -> dict:
    """Does `quote` appear in `chunk`? Returns {"ok": bool, "why" or "source_text": str}."""
    if chunk is None:
        return {"ok": False, "why": "cites a source number that doesn't exist"}
    q = normalize_with_map(quote)[0].strip()
    if len(q.split()) < MIN_QUOTE_WORDS:
        return {"ok": False, "why": f"too short to count as evidence (<{MIN_QUOTE_WORDS} words)"}

    text, positions = normalize_with_map(chunk["content"])
    at = text.find(q)
    if at == -1:
        return {"ok": False, "why": "not found in the cited source"}
    start, end = positions[at], positions[at + len(q) - 1] + 1  # back to original positions
    # start: where the quote sits inside the chunk, for its precise citation (decision #27)
    return {"ok": True, "source_text": chunk["content"][start:end], "start": start}


# --- Piece 2: judge a whole answer ---------------------------------------------------
def verify_answer(result: dict) -> dict:
    """Check every quote in a generate() result.

    status:
      "verified"  - can_answer, at least one quote, and EVERY quote found
      "failed"    - claimed an answer, but a quote is missing / wrong / absent
      "no_answer" - Sonnet itself said it can't answer (the abstain step decides the message)
    """
    if not result["can_answer"]:
        return {"status": "no_answer", "checks": []}
    if not result["quotes"]:
        return {"status": "failed", "checks": [], "why": "an answer with no evidence"}
    checks = [verify_quote(q["quote"], q["chunk"]) for q in result["quotes"]]
    status = "verified" if all(c["ok"] for c in checks) else "failed"
    return {"status": status, "checks": checks}


# --- Tests: honest quotes must pass, tampered ones must fail (no API calls) ------------
if __name__ == "__main__":
    import json
    from chunking import chunk_sections
    from store import PROJECT_ROOT

    doc = json.loads((PROJECT_ROOT / "data/clean/swiggy_refund_policy.json").read_text())
    # Same text as the rows stored in Supabase; shaped like a database row ("content").
    chunks = [{"content": c["text"]} for c in chunk_sections(doc)]

    def chunk_with(phrase: str) -> dict:  # find by content, not position: robust to re-chunking
        return next(c for c in chunks if phrase in c["content"])

    b_section = chunk_with("B. Non-Customer Cancellation")
    refunds_tat = chunk_with("All refund amounts shall be credited")

    cases = [  # (description, quote, chunk, should_pass)
        ("honest, exact copy",
         "Swiggy will contact the Buyer on the phone number provided to us", b_section, True),
        ("straight ' where source has curly ’",
         "All refund amounts shall be credited to Buyer's account", refunds_tat, True),
        ("crosses a mid-sentence line break",
         "in the unlikely event of an item in an Order being unavailable", b_section, True),
        ("number changed: upto 50%",
         "shall be entitled to a refund to an amount upto 50% of the Order value", b_section, False),
        ("wording changed: 'up to' for 'upto'",
         "shall be entitled to a refund to an amount up to 100% of the Order value", b_section, False),
        ("stitched: two places joined",
         "Swiggy will contact the Buyer and shall be entitled to a refund", b_section, False),
        ("real text, but from a different chunk",
         "All refund amounts shall be credited to Buyer's account", b_section, False),
        ("cites a source that doesn't exist",
         "Swiggy will contact the Buyer on the phone number", None, False),
        ("too short to be evidence", "the Buyer", b_section, False),
    ]
    failures = 0
    for desc, quote, chunk, should_pass in cases:
        r = verify_quote(quote, chunk)
        correct = r["ok"] == should_pass
        failures += not correct
        detail = repr(r["source_text"]) if r["ok"] else r["why"]
        print(f"{'OK ' if correct else 'BUG'} | {'pass' if r['ok'] else 'fail'} | {desc}\n      -> {detail}")
    print(f"\n{len(cases) - failures}/{len(cases)} cases behave as expected")
