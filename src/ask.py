"""
Ask: the whole pipeline in one call. gate > retrieve > generate > verify > respond.
The Streamlit UI (Session 4) will call ask() directly.

Run from the project root:
    venv/bin/python src/ask.py "How long does a refund to my UPI take?"
"""
import re
import sys
import time
from functools import lru_cache

import anthropic
from dotenv import load_dotenv

from chunking import CLAUSE_START
from errors import classify
from events import check_alert, log_event
from gate import DECLINE_MESSAGE, DOC_TITLE, check_scope
from generate import generate
from retrieve import embed_query, search_pgvector
from store import PROJECT_ROOT, connect
from verify import verify_answer

CUSTOMER_CARE = "please contact Swiggy Customer Care through the Swiggy app or website"
NOT_COVERED_MESSAGE = (  # decision #18: on-topic, but the policy is silent -> human
    f"{DOC_TITLE} doesn't cover this. For help with your situation, {CUSTOMER_CARE}."
)
UNVERIFIED_MESSAGE = (  # decision #22: hide everything, escalate
    "I found related parts of the policy but couldn't verify an answer word for word, "
    f"so I won't guess. For a reliable answer, {CUSTOMER_CARE}."
)
ERROR_MESSAGE = "Sorry, something went wrong on my side. Please try again in a minute."
# Decision #28: one message per error kind, so users know whether retrying will help.
BUSY_MESSAGE = "I'm getting a lot of questions right now. Please try again in a minute."
UNAVAILABLE_MESSAGE = ("I'm unavailable right now. Please try again later, or "
                       f"{CUSTOMER_CARE.removeprefix('please ')}.")
STOPPED_MESSAGE = ("I couldn't put together a reliable answer to this one, so I won't guess. "
                   f"For help, {CUSTOMER_CARE}.")
ERROR_MESSAGES = {
    "rate_limited": BUSY_MESSAGE, "busy": BUSY_MESSAGE, "database": BUSY_MESSAGE,
    "auth": UNAVAILABLE_MESSAGE, "quota": UNAVAILABLE_MESSAGE,
    "model_stopped": STOPPED_MESSAGE, "unknown": ERROR_MESSAGE,
}


# --- Piece 0: where exactly does a quote come from? (decision #27, pure logic) ----------
def short_label(line: str, max_chars: int = 60) -> str:
    """A clause's first line, cut at a word boundary: '5. All refund amounts shall be credited…'."""
    line = " ".join(line.split())
    if len(line) <= max_chars:
        return line
    return line[:max_chars].rsplit(" ", 1)[0] + "…"


def cite(chunk: dict, start: int) -> dict:
    """Citation for a quote that begins at offset `start` inside chunk["content"].

    section: the nearest clause line (A. / 5. / 2a. ...) at or above the quote, inside
             the chunk; if there is none, the chunk's own section.
    pages:   the quote's own page = page_start + page breaks before the quote.
    """
    content = chunk["content"]
    heading = chunk.get("section") or ""
    for line in re.finditer(r"[^\n]+", content):
        if line.start() > start:
            break  # below the quote: stop looking
        if CLAUSE_START.match(content, line.start()):
            heading = line.group()  # keep the LAST clause line above the quote
    page = chunk["page_start"] + sum(1 for b in chunk.get("page_breaks") or [] if b <= start)
    return {"section": short_label(heading), "pages": f"p{page}"}


# --- Piece 1: which message does the user see? (pure logic: no API calls) -------------
def respond(result: dict, verdict: dict) -> dict:
    """Turn a generate() result + its verification into what the user sees.

    Only "answered" shows an answer, and then only with the policy's own words
    (source_text from verify), never Sonnet's retyped copy.
    """
    if verdict["status"] == "no_answer":  # Sonnet said it can't answer: which kind of "no"?
        if result["answer"].strip() == DECLINE_MESSAGE:  # prompt rule 6 (gate let it through)
            return {"status": "off_topic", "message": DECLINE_MESSAGE, "quotes": []}
        return {"status": "not_covered", "message": NOT_COVERED_MESSAGE, "quotes": []}

    if verdict["status"] != "verified":  # any failed quote, or no evidence at all
        return {"status": "unverified", "message": UNVERIFIED_MESSAGE, "quotes": []}

    quotes = [{"text": check["source_text"], **cite(q["chunk"], check["start"])}  # #27: precise
              for q, check in zip(result["quotes"], verdict["checks"])]
    return {"status": "answered", "message": result["answer"], "quotes": quotes}


# --- Piece 2: the whole pipeline ------------------------------------------------------
@lru_cache(maxsize=1)
def clients():
    """Create the three API clients once and reuse them (the UI will call ask() often)."""
    load_dotenv(PROJECT_ROOT / ".env")
    vo, sb = connect()
    return anthropic.Anthropic(), vo, sb


def ask(question: str, session_id: str | None = None) -> dict:
    """Question in, user-facing response out. Never raises: errors become a polite message.

    Every question, answered or not, is logged as one row in `events` (decisions #28, #29).
    The "debug" field is for logs and evaluation; it is never shown to the user.
    """
    started, stage = time.monotonic(), "gate"
    cost, debug, err, retrieved, sb = 0.0, {}, None, None, None
    try:
        claude, vo, sb = clients()
        gate = check_scope(claude, question)  # stage: gate, before any retrieval (#17)
        cost += gate["cost_usd"]
        debug["gate"] = gate["reason"]
        if gate.get("error"):  # the gate failed open: the user is fine, but WE need to know
            debug["gate_error"] = gate["error"]
        if not gate["in_scope"]:
            response = {"status": "off_topic", "message": DECLINE_MESSAGE, "quotes": []}
        else:
            stage = "embed"
            query_vector = embed_query(vo, question)
            stage = "search"
            chunks = search_pgvector(sb, query_vector)  # top-5 'sections'
            retrieved = [c["chunk_index"] for c in chunks]
            stage = "generate"  # generate + verify + respond
            result = generate(claude, question, chunks)
            cost += result["cost_usd"]
            verdict = verify_answer(result)
            debug.update(sonnet_answer=result["answer"], checks=[c.get("why", "ok") for c in verdict["checks"]])
            response = respond(result, verdict)
    except Exception as e:  # anything at any stage: classify it, never crash the page
        err = classify(e, stage)
        debug["error"] = err["detail"]
        response = {"status": "error", "message": ERROR_MESSAGES[err["kind"]], "quotes": [],
                    "error_kind": err["kind"]}

    response.update(cost_usd=cost, debug=debug)
    record(sb, question, session_id, response, err, retrieved, started)
    return response


def record(sb, question, session_id, response, err, retrieved, started) -> None:
    """One `events` row per question; then alert if this error (or a swallowed gate error) needs it.

    status = what the user saw; error_* = what went wrong. They can differ: a gate that
    failed open still gave the user a normal reply, but its error must be COUNTED, or
    the alert rule (which counts error_kind rows) would never see it.
    """
    row_err = err or response["debug"].get("gate_error")
    log_event(sb, {
        "session_id": session_id,
        "question": question,
        "status": response["status"],
        "error_kind": row_err and row_err["kind"],
        "error_stage": row_err and row_err["stage"],
        "error_detail": row_err and row_err["detail"],
        "cost_usd": round(response["cost_usd"], 6),
        "latency_ms": round((time.monotonic() - started) * 1000),
        "retrieved": retrieved,
        "debug": response["debug"],
    })
    for e in (err, response["debug"].get("gate_error")):
        if e:
            check_alert(sb, e)


# --- Command line + offline tests --------------------------------------------------------
def show(r: dict) -> None:
    print(f"[{r['status'].upper()}] {r['message']}")
    for q in r["quotes"]:
        print(f'   📄 {q["section"]} ({q["pages"]}):\n      "{" ".join(q["text"].split())}"')
    print(f"   cost: ${r.get('cost_usd', 0):.4f} | debug: {r.get('debug', {})}")


def offline_tests() -> None:
    """Every branch of respond(), with fake inputs: no API calls, no cost."""
    chunk = {"section": "B. Non-Customer Cancellation", "page_start": 1, "page_end": 2,
             "page_breaks": [], "content": "B. Non-Customer Cancellation\n\nSwiggy will contact the Buyer"}
    quote = {"source": 1, "quote": "Swiggy will contact the Buyer", "chunk": chunk}
    ok = {"ok": True, "source_text": "Swiggy will contact the Buyer", "start": 30}
    cases = {
        "off_topic":   ({"answer": DECLINE_MESSAGE, "quotes": []}, {"status": "no_answer", "checks": []}),
        "not_covered": ({"answer": "The sources don't cover cold food.", "quotes": []},
                        {"status": "no_answer", "checks": []}),
        "unverified":  ({"answer": "You get a full refund.", "quotes": [quote, quote]},
                        {"status": "failed", "checks": [ok, {"ok": False, "why": "not found"}]}),
        "answered":    ({"answer": "Swiggy will call you.", "quotes": [quote]},
                        {"status": "verified", "checks": [ok]}),
    }
    for expected, (result, verdict) in cases.items():
        r = respond(result, verdict)
        leaked = expected == "unverified" and ("full refund" in r["message"] or r["quotes"])
        mark = "OK " if r["status"] == expected and not leaked else "BUG"
        print(f"{mark} {expected:<12} -> {r['message'][:75]}... | quotes shown: {len(r['quotes'])}")


def citation_tests() -> None:
    """cite() on the real section chunks (same text as Supabase): no API calls."""
    import json
    from chunking import chunk_sections
    from verify import verify_quote

    doc = json.loads((PROJECT_ROOT / "data/clean/swiggy_refund_policy.json").read_text())
    chunks = [{**c, "content": c["text"]} for c in chunk_sections(doc)]
    cases = [  # (quote, expected heading starts with, expected page)
        ("Payment Method: UPI; Refund Source: Source; TAT: 5-7 Business Days", "5. All refund", "p3"),  # the #11 bug
        ("Our decision on refunds shall be final and binding.", "3. Our decision", "p2"),
        ("Items missing from Buyer’s Order at the time of delivery.", "5. All refund", "p4"),  # page 4, no own heading
        ("Swiggy will contact the Buyer on the phone number", "B. Non-Customer", "p2"),  # chunk p1-2, quote on p2
        ("If the Order could not be delivered within 2 hours", "F. Specific Terms", "p5"),  # no clause line: fallback
        ("Buyer may be entitled to a refund upto 100% of the Order value if PDP fails", "2. Buyer may", "p2"),
    ]
    for quote, want_heading, want_page in cases:
        chunk = next(c for c in chunks if verify_quote(quote, c)["ok"])
        got = cite(chunk, verify_quote(quote, chunk)["start"])
        mark = "OK " if got["section"].startswith(want_heading) and got["pages"] == want_page else "BUG"
        print(f"{mark} chunk #{chunk['index']} (p{chunk['page_start']}-{chunk['page_end']}) -> "
              f"{got['section']} ({got['pages']})  | {quote[:40]}...")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: venv/bin/python src/ask.py "your question"   (or --test for offline tests)')
    if sys.argv[1] == "--test":
        offline_tests()
        print()
        citation_tests()
    else:
        print(f"Q: {sys.argv[1]}\n")
        show(ask(sys.argv[1]))
