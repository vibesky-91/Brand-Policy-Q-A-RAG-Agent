"""
Policy Q&A Agent: the chat screen (decision #26).

The UI adds no RAG logic: it shows what ask() returns. v0 is single-turn underneath,
so each question is answered on its own (memory is backlog #14).

Run from the project root:
    venv/bin/streamlit run app.py
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))  # our pipeline modules live in src/
from ask import ask  # noqa: E402
from errors import KINDS  # noqa: E402
from gate import DOC_TITLE  # noqa: E402

QUESTION_LIMIT = 15  # per browser session (build plan): protects API spend once public


# --- Piece 1a: how each status looks --------------------------------------------------
def safe_md(text: str) -> str:
    """Stop Streamlit reading policy text as formatting ($ starts maths, * makes italics)."""
    for ch in ("\\", "$", "*", "_", "`", "#"):
        text = text.replace(ch, "\\" + ch)
    return text


def show_response(r: dict) -> None:
    """Draw one ask() result. Only 'answered' shows an answer, and always with its quotes."""
    if r["status"] == "answered":
        st.markdown(safe_md(r["message"]))
        for q in r["quotes"]:
            quote = " ".join(q["text"].split())  # source line breaks -> one readable line
            st.markdown(f"> {safe_md(quote)}\n>\n> — *{safe_md(q['section'])}*, {q['pages']}")
    elif r["status"] == "off_topic":
        st.warning(r["message"])
    elif r["status"] in ("not_covered", "unverified"):
        st.info(r["message"])
    elif KINDS.get(r.get("error_kind"), {}).get("temporary"):  # busy: retrying will help
        st.warning(r["message"])
    else:  # other errors: a polite message, never the error itself (decision #28)
        st.error(r["message"])


# --- Piece 1b: the page -----------------------------------------------------------------
st.set_page_config(page_title="Policy Q&A", page_icon="📄")
st.title("📄 Policy Q&A")
st.caption(
    f"Answers come only from **{DOC_TITLE}**, quoted word for word. "
    "Each question is answered on its own, so include the details (e.g. how you paid). "
    "Questions are stored for 30 days to improve answers."  # decision #29
)

if "history" not in st.session_state:  # survives reruns; resets when the page is refreshed
    st.session_state.history = []
    st.session_state.session_id = str(uuid.uuid4())  # groups this visit's events (#28)

for turn in st.session_state.history:  # Streamlit reruns top to bottom: redraw the chat
    with st.chat_message("user"):
        st.markdown(safe_md(turn["question"]))
    with st.chat_message("assistant"):
        show_response(turn["response"])

asked = len(st.session_state.history)
limit_reached = asked >= QUESTION_LIMIT
question = st.chat_input(
    "You've reached the question limit for this session." if limit_reached
    else "Ask about cancellations or refunds…",
    disabled=limit_reached,
)

if question:
    with st.chat_message("user"):
        st.markdown(safe_md(question))
    with st.chat_message("assistant"):
        with st.spinner("Checking the policy…"):
            response = ask(question, st.session_state.session_id)
        show_response(response)
    st.session_state.history.append({"question": question, "response": response})
    # Owner-only echo in the terminal; the permanent record is the `events` table (#28).
    print(f"[{response['status']}] ${response.get('cost_usd', 0):.4f} | {question!r} | {response.get('debug')}")
    if len(st.session_state.history) >= QUESTION_LIMIT:
        st.rerun()  # redraw so the input box shows the limit message

used = len(st.session_state.history)  # counted after this run's question was added
if used:
    st.caption(f"{used} of {QUESTION_LIMIT} questions used this session.")
