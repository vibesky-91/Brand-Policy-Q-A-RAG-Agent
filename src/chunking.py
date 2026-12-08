"""
Chunk: split a cleaned document (from src/ingest.py) into retrievable pieces.

Two chunkers, compared side by side in Session 1:
  - chunk_fixed:    every ~400 tokens, 50 overlap, blind to meaning
  - chunk_sections: cut at headings / numbered clauses; merge tiny sections,
                    split huge ones at paragraph breaks (decision #9)

Every chunk's text is an EXACT slice of the document text, so Session 3's
quote check and Session 4's recall@5 string match can rely on it.

Preview + side-by-side from the project root (the clause argument is optional;
"..." stands for everything between the clause's first and last words):
    venv/bin/python src/chunking.py data/clean/swiggy_refund_policy.json \
        "However, in the unlikely event...upto 100% of the Order"
"""
import json
import re
import sys
from pathlib import Path

# Decision #8: measure size in words, converted from tokens.
# 1.29 tokens per word was measured with Voyage's tokenizer on the Swiggy refund policy.
TOKENS_PER_WORD = 1.29
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50
CHUNK_WORDS = round(CHUNK_TOKENS / TOKENS_PER_WORD)  # 310
OVERLAP_WORDS = round(OVERLAP_TOKENS / TOKENS_PER_WORD)  # 39

PAGE_SEP = "\n\n"  # what we put between pages when gluing them together


# --- Piece 1: pages -> one text, with a map of where each page starts ------------
def join_pages(doc: dict) -> tuple[str, list[tuple[int, int]]]:
    """Glue all pages into one text.

    Returns the text plus a page map: [(start_character, page_number), ...].
    The map lets us say which page(s) any slice of the text came from.
    """
    text, page_map = "", []
    for page in doc["pages"]:
        if text:
            text += PAGE_SEP
        page_map.append((len(text), page["page"]))
        text += page["text"]
    return text, page_map


def page_at(char_pos: int, page_map: list[tuple[int, int]]) -> int:
    """Which page does the character at char_pos belong to?"""
    page = page_map[0][1]
    for start, number in page_map:
        if start > char_pos:
            break
        page = number
    return page


def page_breaks_in(start: int, end: int, page_map: list[tuple[int, int]]) -> list[int]:
    """Where new pages begin INSIDE the slice text[start:end], as offsets into that slice.

    Decision #27: inside a stored chunk a page break looks like any paragraph break,
    so we keep the positions. A quote at offset x in the chunk is on page
    page_start + (number of breaks <= x).
    """
    return [p - start for p, _ in page_map if start < p < end]


# --- Piece 2: fixed-size chunker -------------------------------------------------
WORD = re.compile(r"\S+")  # a word = a run of non-space characters


def word_windows(
    text: str, start: int = 0, end: int | None = None,
    chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS,
) -> list[tuple[int, int, int]]:
    """Fixed-size windows over the words in text[start:end].

    Returns [(start_char, end_char, n_words), ...]. Used for the whole document
    by chunk_fixed, and for a single oversized paragraph by chunk_sections.
    """
    end = len(text) if end is None else end
    words = [(m.start(), m.end()) for m in WORD.finditer(text, start, end)]
    step = chunk_words - overlap_words  # 310 - 39 = move forward 271 words each time

    windows = []
    for first in range(0, len(words), step):
        last = min(first + chunk_words, len(words)) - 1
        windows.append((words[first][0], words[last][1], last - first + 1))
        if last == len(words) - 1:  # reached the end: stop, no leftover sliver
            break
    return windows


def chunk_fixed(
    doc: dict, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS
) -> list[dict]:
    """Cut the document every `chunk_words` words, repeating `overlap_words`.

    Cuts only BETWEEN words, and slices the original text by character
    position, so line breaks and spacing inside a chunk stay exactly as-is.
    """
    text, page_map = join_pages(doc)
    chunks = []
    for start, end, n_words in word_windows(text, 0, None, chunk_words, overlap_words):
        chunks.append({
            "method": "fixed",
            "index": len(chunks),
            "text": text[start:end],  # an exact slice: nothing re-typed
            "page_start": page_at(start, page_map),
            "page_end": page_at(end - 1, page_map),
            "page_breaks": page_breaks_in(start, end, page_map),  # decision #27
            "n_words": n_words,
        })
    return chunks


# --- Piece 3: section-aware chunker (decision #9: hybrid) -------------------------
MIN_SECTION_WORDS = 40  # smaller sections get merged into the next one
# Decision #11: a single paragraph stays whole up to 1.5x the chunk size;
# above that, the backup (fixed window + overlap) cuts it.
MAX_PARA_WORDS = round(1.5 * CHUNK_WORDS)  # 465

# A clause marker at the very START of a paragraph (re.M: ^ = start of any line):
#   "A. Customer..."   letter + dot + space
#   "5. All refund..."  "2.1. Access..."  "3.Amendments"   number(s) + dot
#   "9b. Swiggy..."    number + letter + dot
#   "9(e) Swiggy..."   number + (letter)
# The lookahead (?=...) requires a space or capital letter right after, so
# "5.5% fee" or "5-7 Business Days" are NOT mistaken for clause starts.
CLAUSE_START = re.compile(
    r"^(?:[A-Z]\.(?=\s)"
    r"|(?:\d+(?:\.\d+)*\.|\d+[a-z]\.|\d+\([a-z]\))(?=\s|[A-Z]))",
    re.M,
)


def split_paragraphs(text: str) -> list[tuple[int, int, int]]:
    """Every paragraph as (start_char, end_char, n_words).

    Ingest put each paragraph on one line, so a paragraph = a non-empty line.
    """
    return [
        (m.start(), m.end(), len(m.group().split()))
        for m in re.finditer(r"[^\n]+", text)
    ]


def group_sections(text: str, paras: list[tuple[int, int, int]]) -> list[list[int]]:
    """Group paragraph numbers into sections: a new section starts at each clause marker.

    Anything before the first marker (title, intro) becomes its own first section.
    """
    sections: list[list[int]] = []
    for i, (start, _, _) in enumerate(paras):
        if not sections or CLAUSE_START.match(text, start):
            sections.append([])
        sections[-1].append(i)
    return sections


def merge_small(sections: list[list[int]], paras, min_words: int = MIN_SECTION_WORDS) -> list[list[int]]:
    """Fold any section under `min_words` into the section that follows it.

    "D. Refunds" (2 words) alone is a vector that matches "refund" strongly
    but holds no answer; joined to "1. Buyer may be entitled to a refund..."
    it becomes the heading of a useful chunk.
    """
    merged, carry = [], []
    for sec in sections:
        sec = carry + sec
        if sum(paras[i][2] for i in sec) < min_words:
            carry = sec  # too small: carry it forward into the next section
            continue
        merged.append(sec)
        carry = []
    if carry:  # a tiny section at the very end: attach it to the one before
        if merged:
            merged[-1] += carry
        else:
            merged.append(carry)
    return merged


def split_large(sec: list[int], paras, max_words: int = CHUNK_WORDS) -> list[list[int]]:
    """Cut a long section into pieces of up to `max_words`, only BETWEEN paragraphs.

    A single paragraph longer than `max_words` becomes a piece on its own:
    up to MAX_PARA_WORDS it stays whole, above that chunk_sections cuts it.
    """
    pieces, current, size = [], [], 0
    for i in sec:
        if current and size + paras[i][2] > max_words:
            pieces.append(current)
            current, size = [], 0
        current.append(i)
        size += paras[i][2]
    pieces.append(current)
    # don't leave a tiny leftover piece at the end: give it back to the previous
    # one, unless that one is an oversized paragraph about to be cut by the backup
    if (len(pieces) > 1
            and sum(paras[i][2] for i in pieces[-1]) < MIN_SECTION_WORDS
            and not is_oversized(pieces[-2], paras)):
        leftover = pieces.pop()  # pop FIRST: "pieces[-2] += pieces.pop()" indexes after the pop
        pieces[-1] += leftover
    return pieces


def is_oversized(piece: list[int], paras) -> bool:
    """True if this piece is one paragraph too big to keep whole (decision #11)."""
    return len(piece) == 1 and paras[piece[0]][2] > MAX_PARA_WORDS


def chunk_sections(doc: dict) -> list[dict]:
    """One chunk per heading / numbered clause, with option B's size limits."""
    text, page_map = join_pages(doc)
    paras = split_paragraphs(text)
    chunks = []
    for sec in merge_small(group_sections(text, paras), paras):
        heading = text[paras[sec[0]][0]:paras[sec[0]][1]][:80]  # first line of the section
        for piece in split_large(sec, paras):
            start, end = paras[piece[0]][0], paras[piece[-1]][1]
            if is_oversized(piece, paras):
                spans = word_windows(text, start, end)  # backup: fixed window + overlap
            else:
                spans = [(start, end, sum(paras[i][2] for i in piece))]
            for s, e, n_words in spans:
                chunks.append({
                    "method": "sections",
                    "index": len(chunks),
                    "text": text[s:e],  # still an exact slice
                    "section": heading,  # metadata: which clause this piece belongs to
                    "page_start": page_at(s, page_map),
                    "page_end": page_at(e - 1, page_map),
                    "page_breaks": page_breaks_in(s, e, page_map),  # decision #27
                    "n_words": n_words,
                })
    return chunks


# --- Piece 4: preview ------------------------------------------------------------
def voyage_token_counter():
    """Return a function that counts real Voyage tokens (local, no API cost).

    Used only to show how close decision #8's word estimate gets.
    """
    import os
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")  # hide a harmless download notice
    import voyageai
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    vo = voyageai.Client()
    return lambda text: vo.count_tokens([text], model="voyage-4-lite")


def preview(chunks: list[dict], full_text: str) -> None:
    """Print each chunk's size, pages, and its first and last words."""
    count_tokens = voyage_token_counter()
    for c in chunks:
        assert c["text"] in full_text, "chunk is not an exact slice of the source!"
        pages = f"p{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
        estimate = round(c["n_words"] * TOKENS_PER_WORD)
        flat = " ".join(c["text"].split())  # flattened only for display
        print(f"[{c['method']} #{c['index']}] {pages} | {c['n_words']} words | "
              f"~{estimate} tokens estimated, {count_tokens(c['text'])} real")
        if "section" in c:
            print(f"   section: {c['section']!r}")
        print(f"   starts: {flat[:90]!r}")
        print(f"   ends:   {flat[-90:]!r}\n")


def find_clause(spec: str, full_text: str) -> str | None:
    """Turn "first words...last words" into the exact clause text from the document."""
    first, _, last = spec.partition("...")
    m = re.search(re.escape(first) + r".*?" + re.escape(last), full_text, re.S)
    return m.group() if m else None


def compare(results: dict[str, list[dict]], clause: str | None) -> None:
    """Print both chunkers side by side, and whether `clause` lands whole."""
    print(f"{'':<22}" + "".join(f"{name:>12}" for name in results))
    rows = {
        "chunks": lambda cs: len(cs),
        "smallest (words)": lambda cs: min(c["n_words"] for c in cs),
        "median (words)": lambda cs: sorted(c["n_words"] for c in cs)[len(cs) // 2],
        "largest (words)": lambda cs: max(c["n_words"] for c in cs),
        "total words stored": lambda cs: sum(c["n_words"] for c in cs),
    }
    for label, fn in rows.items():
        print(f"{label:<22}" + "".join(f"{fn(cs):>12}" for cs in results.values()))
    if clause:
        cells = []
        for cs in results.values():
            hits = [f"#{c['index']}" for c in cs if clause in c["text"]]
            cells.append(",".join(hits) if hits else "SPLIT")
        print(f"{'clause whole in':<22}" + "".join(f"{x:>12}" for x in cells))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: venv/bin/python src/chunking.py data/clean/<doc>.json '
                 '["first words...last words"]')
    doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    full_text, _ = join_pages(doc)
    results = {"fixed": chunk_fixed(doc), "sections": chunk_sections(doc)}

    clause = None
    if len(sys.argv) > 2:
        clause = find_clause(sys.argv[2], full_text)
        if clause is None:
            sys.exit(f"Clause not found in the document: {sys.argv[2]!r}")

    print(f"{sys.argv[1]}: {len(results['sections'])} section-aware chunks\n")
    preview(results["sections"], full_text)
    print("=== side by side ===")
    compare(results, clause)
