"""
Day 0 smoke test: proves every external service works before we build on it.

  1. Claude    - send one short message       (generate)
  2. Voyage    - embed one sentence            (embed)
  3. Supabase  - write the vector to a table   (store)
  4. Supabase  - read it back and compare      (retrieve + verify)

Run from the project root:
    venv/bin/python scripts/smoke_test.py
"""
import json
import os
import sys

import anthropic
import numpy as np
import voyageai
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()  # copies the values in .env into environment variables

CLAUDE_MODEL = "claude-opus-5-5"
EMBED_MODEL = "voyage-4"
EMBED_DIM = 1024  # must match vector(1024) in the Supabase table
TABLE = "smoke_test"
TEST_SENTENCE = "Employees may work remotely up to two days per week."


# --- Check 1: Claude (generate) -----------------------------------------------
def check_claude() -> str:
    """Send one tiny message and return Claude's reply text."""
    client = anthropic.Anthropic()  # finds ANTHROPIC_API_KEY in the environment
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},  # a trivial task: don't think hard
        messages=[{"role": "user", "content": "Reply with exactly: smoke test OK"}],
    )
    # A reply is a list of blocks (thinking, text, ...). Keep only the text.
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise RuntimeError(f"Empty reply (stop_reason={response.stop_reason})")
    return text


# --- Check 2: Voyage (embed) --------------------------------------------------
def check_voyage() -> list[float]:
    """Turn the test sentence into a vector (a list of 1024 numbers)."""
    vo = voyageai.Client()  # finds VOYAGE_API_KEY in the environment
    result = vo.embed([TEST_SENTENCE], model=EMBED_MODEL, input_type="document")
    vector = result.embeddings[0]  # we sent one sentence, so take the first
    if len(vector) != EMBED_DIM:
        raise RuntimeError(f"Expected {EMBED_DIM} numbers, got {len(vector)}")
    return vector


# --- Check 3: Supabase (store) ------------------------------------------------
def check_write(db, vector: list[float]) -> int:
    """Insert one row and return the id Supabase gave it."""
    response = db.table(TABLE).insert(
        {"content": TEST_SENTENCE, "embedding": vector}
    ).execute()
    return response.data[0]["id"]


# --- Check 4: Supabase (retrieve + verify) ------------------------------------
def check_read_back(db, row_id: int, original: list[float]) -> float:
    """Read the row back and prove it matches what we wrote.

    Returns the largest difference found between any two numbers.
    """
    response = db.table(TABLE).select("content, embedding").eq("id", row_id).execute()
    if not response.data:
        raise RuntimeError(f"Row {row_id} not found after writing it")
    row = response.data[0]

    stored = row["embedding"]
    if isinstance(stored, str):  # pgvector comes back as text: "[0.01,-0.02,...]"
        stored = json.loads(stored)

    if row["content"] != TEST_SENTENCE:
        raise RuntimeError("Stored text does not match the original")

    sent, got = np.array(original), np.array(stored, dtype=float)
    if sent.shape != got.shape:
        raise RuntimeError(f"Shape changed: sent {sent.shape}, got {got.shape}")

    # pgvector stores numbers with ~7 significant digits, so tiny rounding is
    # expected. "Close enough" = every number within one millionth.
    max_diff = float(np.max(np.abs(sent - got)))
    if not np.allclose(sent, got, atol=1e-6):
        raise RuntimeError(f"Vector changed in storage (max difference {max_diff:.2e})")
    return max_diff


# --- Runner -------------------------------------------------------------------
def run(label: str, check, *args):
    """Run one check. Print PASS and return its result, or print FAIL and stop."""
    try:
        result = check(*args)
    except Exception as e:
        print(f"FAIL  {label}\n      {type(e).__name__}: {e}")
        sys.exit(1)  # later checks depend on this one, so stop here
    print(f"PASS  {label}")
    return result


def main():
    print("Day 0 smoke test\n")

    reply = run("1. Claude replied", check_claude)
    print(f'      "{reply}"')

    vector = run("2. Voyage embedded the sentence", check_voyage)
    print(f"      {len(vector)} numbers, first three: {[round(x, 4) for x in vector[:3]]}")

    db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    row_id = run("3. Supabase stored the vector", check_write, db, vector)
    print(f"      row id {row_id}")

    max_diff = run("4. Read back and verified", check_read_back, db, row_id, vector)
    print(f"      largest rounding difference: {max_diff:.1e}")

    db.table(TABLE).delete().eq("id", row_id).execute()  # tidy up the test row
    print("\nAll 4 checks passed. The pipeline's external services are working.")


if __name__ == "__main__":
    main()
