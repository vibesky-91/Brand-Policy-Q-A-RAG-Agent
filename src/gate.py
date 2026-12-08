"""
Gate: decide whether a question is about our document BEFORE any retrieval
(decision #17). Off-topic questions get a polite decline and cost no Voyage
or Sonnet call.

Run from the project root to test a few questions:
    venv/bin/python src/gate.py "Can I get a refund?" "Write me a poem"
"""
import json
import sys

import anthropic

from errors import classify

GATE_MODEL = "claude-haiku-5-5"  # cheap + fast: right size for a yes/no judgement

# v0 = one document. In v1 (multi-document) this becomes a description per document.
DOC_TITLE = "Swiggy's Refund & Cancellation Policy"
DOC_COVERS = (
    "cancelling Swiggy orders (by the customer, or by Swiggy / the restaurant / the "
    "store), cancellation fees and penalties, unavailable items, refunds and how long "
    "they take per payment method, wrong, missing, damaged or tampered orders, Genie "
    "pick-up and drop orders, and alcohol orders"
)
DECLINE_MESSAGE = (
    f"Sorry, I can't help with that. I can only answer questions about {DOC_TITLE}."
)

GATE_PROMPT = f"""You are the front desk of an assistant that ONLY answers questions about
one document: {DOC_TITLE}. It covers {DOC_COVERS}.

Decide whether the user's question is something this document could plausibly answer.
Questions in everyday words count: "my food came cold, can I get my money back?" is a
refund question. When in doubt, mark it in scope: a real policy question that gets
turned away is worse than an off-topic one that gets through (the answering step
declines those too). Mark it out of scope only when it is clearly about something
else: general knowledge, other topics or companies, coding, jokes, chit-chat."""

GATE_SCHEMA = {
    "type": "object",
    "properties": {
        "in_scope": {"type": "boolean"},
        "reason": {"type": "string"},  # one line, for debugging wrong decisions
    },
    "required": ["in_scope", "reason"],
    "additionalProperties": False,
}


def check_scope(client: anthropic.Anthropic, question: str) -> dict:
    """Return {"in_scope": bool, "reason": str}. Fails OPEN: if Haiku can't decide, let it through."""
    try:
        response = client.messages.create(
            model=GATE_MODEL,
            max_tokens=500,
            system=GATE_PROMPT,
            messages=[{"role": "user", "content": question}],
            thinking={"type": "disabled"},  # a quick judgement: no need to think at length
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": GATE_SCHEMA},
            },
        )
        cost = (response.usage.input_tokens * 0.10 + response.usage.output_tokens * 0.50) / 1_000_000
        if response.stop_reason != "end_turn":
            return {"in_scope": True, "reason": f"gate unsure ({response.stop_reason}); let through",
                    "cost_usd": cost}
        text = next(b.text for b in response.content if b.type == "text")
        return {**json.loads(text), "cost_usd": cost}  # Haiku 5.5: $0.10 in / $0.50 out per MTok
    except anthropic.APIError as e:  # network/API trouble: don't block real users...
        return {"in_scope": True, "reason": f"gate error ({type(e).__name__}); let through",
                "cost_usd": 0.0,
                "error": classify(e, "gate")}  # ...but don't hide it either (decision #28)


if __name__ == "__main__":
    from store import PROJECT_ROOT
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    client = anthropic.Anthropic()
    for q in sys.argv[1:]:
        verdict = check_scope(client, q)
        mark = "IN " if verdict["in_scope"] else "OUT"
        print(f"[{mark}] {q}\n      reason: {verdict['reason']}")
