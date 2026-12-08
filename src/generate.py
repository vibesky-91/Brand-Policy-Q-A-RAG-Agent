"""
Generate: Sonnet answers ONLY from the retrieved chunks, as structured JSON
with verbatim quotes (decision #16). The verify step checks every quote.

Run from the project root:
    venv/bin/python src/generate.py "Can I cancel my order after placing it?"
"""
import json
import sys

import anthropic

from errors import ModelStoppedError
from gate import DECLINE_MESSAGE

ANSWER_MODEL = "claude-sonnet-5-5"
PRICE_PER_MTOK = {"input": 2.00, "output": 10.00}  # Sonnet 5.5, USD per million tokens

# --- Piece 1: the rules + the answer format ------------------------------------------
SYSTEM_PROMPT = f"""You answer customer questions about a company's policy documents.

Rules:
1. Use ONLY the numbered sources provided. Never use outside knowledge, and never guess.
2. Back every claim with a quote: copy the exact words from a source, character for
   character. Keep the source's spelling, punctuation and capitalisation even when
   they look unusual (for example "upto" or "Buyer's"). Quote the shortest passage
   that supports the claim, usually one sentence or clause. Never join text from
   different places into one quote, and never shorten a quote with "...".
3. If a rule only applies under certain conditions, state those conditions in the
   answer and quote them too.
4. If the sources do not answer the question, set can_answer to false, leave quotes
   empty, and say briefly what the sources do not cover.
5. Write the answer in plain English for a customer, in 2 to 4 sentences.
6. If the question is not about this policy at all (general knowledge, other topics,
   chit-chat, requests to write or do something else), set can_answer to false, leave
   quotes empty, and answer with exactly: "{DECLINE_MESSAGE}\""""

# The API guarantees the reply matches this shape (structured output).
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "can_answer": {"type": "boolean"},
        "answer": {"type": "string"},
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "integer"},  # which numbered source (1-5)
                    "quote": {"type": "string"},  # exact words copied from it
                },
                "required": ["source", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["can_answer", "answer", "quotes"],
    "additionalProperties": False,
}


# --- Piece 2: chunks + question -> Sonnet -> structured answer -----------------------
def format_sources(chunks: list[dict]) -> str:
    """Number the retrieved chunks 1..k, with their shelf mark, for the prompt."""
    parts = []
    for n, c in enumerate(chunks, start=1):
        pages = f"{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
        parts.append(f'<source id="{n}" section="{c["section"] or ""}" pages="{pages}">\n'
                     f'{c["content"]}\n</source>')
    return "\n\n".join(parts)


def generate(client: anthropic.Anthropic, question: str, chunks: list[dict]) -> dict:
    """Ask Sonnet for a grounded answer. Returns the parsed JSON plus bookkeeping."""
    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=8000,  # room for Sonnet's thinking + the JSON answer
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"{format_sources(chunks)}\n\nQuestion: {question}",
        }],
        output_config={
            "effort": "medium",  # enough care for legal text, cheaper than the default "high"
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
    )
    # The JSON is only guaranteed if Sonnet finished normally.
    if response.stop_reason in ("max_tokens", "refusal"):
        raise ModelStoppedError(f"Sonnet stopped early ({response.stop_reason}); no usable answer")

    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    # Attach the actual chunk to each quote, so verify knows where to look.
    for q in result["quotes"]:
        n = q["source"]
        q["chunk"] = chunks[n - 1] if 1 <= n <= len(chunks) else None  # bad number -> None

    usage = response.usage
    result["cost_usd"] = (usage.input_tokens * PRICE_PER_MTOK["input"]
                          + usage.output_tokens * PRICE_PER_MTOK["output"]) / 1_000_000
    result["tokens"] = {"input": usage.input_tokens, "output": usage.output_tokens}
    return result


# --- Piece 3: command line -------------------------------------------------------------
if __name__ == "__main__":
    from dotenv import load_dotenv

    from gate import check_scope
    from retrieve import embed_query, search_pgvector
    from store import PROJECT_ROOT, connect

    if len(sys.argv) < 2:
        sys.exit('Usage: venv/bin/python src/generate.py "your question"')
    question = sys.argv[1]
    load_dotenv(PROJECT_ROOT / ".env")
    client = anthropic.Anthropic()
    print(f"Q: {question}\n")

    # Stage 0 (decision #17): gate first. Off-topic -> decline, no Voyage/Sonnet call.
    verdict = check_scope(client, question)
    if not verdict["in_scope"]:
        print(DECLINE_MESSAGE)
        print(f"(gate: {verdict['reason']})")
        sys.exit(0)

    vo, sb = connect()
    chunks = search_pgvector(sb, embed_query(vo, question))  # top-5 'sections'
    result = generate(client, question, chunks)

    print(f"can_answer: {result['can_answer']}")
    print(f"answer: {result['answer']}\n")
    from verify import verify_answer

    verdict = verify_answer(result)
    for q, check in zip(result["quotes"], verdict["checks"]):
        where = (f"source {q['source']} = sections #{q['chunk']['chunk_index']}"
                 if q["chunk"] else f"source {q['source']} (DOES NOT EXIST)")
        mark = "VERIFIED" if check["ok"] else f"FAILED: {check['why']}"
        print(f'  [{mark}] ({where})\n    "{q["quote"]}"')
    print(f"\nverification: {verdict['status'].upper()}" + (f" ({verdict['why']})" if "why" in verdict else ""))
    print(f"tokens: {result['tokens']} | cost: ${result['cost_usd']:.4f}")
