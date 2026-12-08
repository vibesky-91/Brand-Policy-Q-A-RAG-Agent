"""
Ingest: turn a PDF or a web page into clean text, split by page.

Output (decision #6): data/clean/<name>.json
    {"source": "...", "type": "pdf" | "url",
     "pages": [{"page": 1, "text": "..."}, ...]}

Run from the project root:
    venv/bin/python src/ingest.py data/raw/swiggy_refund_policy.pdf
    venv/bin/python src/ingest.py https://instamart.in/instamart-cancellation-refund-policy
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf
import trafilatura

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"


# --- Piece 1: cleaning ----------------------------------------------------------
def clean_text(text: str) -> str:
    """Tidy whitespace and odd characters, but KEEP line breaks.

    Line breaks matter: the section-aware chunker (next step) uses them to
    find headings and numbered clauses.
    """
    text = unicodedata.normalize("NFKC", text)  # e.g. the PDF ligature "ﬁ" -> "fi"
    text = text.replace(" ", " ")  # non-breaking spaces -> normal spaces
    text = re.sub(r"[ \t]+", " ", text)  # runs of spaces/tabs -> one space
    text = re.sub(r" *\n *", "\n", text)  # no spaces hugging a line break
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line in a row
    return text.strip()


# --- Piece 2: PDF loader ----------------------------------------------------------
# Decision #7: browser-printed PDFs put a header (title, date) and a footer
# (URL, "Page X of Y") in the page margins. Drop any text block that sits
# entirely inside these margins. Measured on the Swiggy PDF: header ends at 3%
# of the page height, footer starts at 94%, content spans 5%-91%.
TOP_MARGIN = 0.04
BOTTOM_MARGIN = 0.07


def join_lines(block_text: str) -> str:
    """Join the visual lines of one paragraph back into a single line.

    PDFs break lines wherever the column ends ("will contact" / "the Buyer"),
    so the source would contain a line break where Claude's quote has a space.
    """
    joined = ""
    for line in block_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not joined:
            joined = line
        elif joined.endswith("-"):  # "non-" + "cancellable" -> "non-cancellable"
            joined += line
        else:
            joined += " " + line
    return joined


def merge_continuations(paragraphs: list[str]) -> list[str]:
    """Re-join a sentence that the PDF split across two blocks.

    Example: "...are non-cancellable and non-" + "refundable except if..."
    A block that ends in "-", or a next block that starts lowercase, means the
    sentence carries on. Real new paragraphs almost never start lowercase.
    """
    merged: list[str] = []
    for para in paragraphs:
        if not para:
            continue
        if merged and merged[-1].endswith("-"):
            merged[-1] += para  # "non-" + "refundable"
        elif merged and para[0].islower():
            merged[-1] += " " + para  # "...in an" + "item that..."
        else:
            merged.append(para)
    return merged


# --- Piece 2b: tables (decision #21) ------------------------------------------------
# A PDF stores words at coordinates, not tables. Browser-printed tables have no
# grid lines, so PyMuPDF's detectors miss them; we rebuild them from alignment.
WIDE_GAP = 12  # points between two words: a normal space is ~3, a column gap 20+
COL_TOLERANCE = 5  # a wrapped cell line must start within this of a known column
MAX_WRAP_WORDS = 3  # wrapped cell lines are short ("Days", "(Wallet)"); paragraphs aren't
MIN_FULL_ROWS = 2  # need 2+ lines filling 3+ columns before we call it a table


def split_cells(words: list) -> list[dict]:
    """Split one visual line (words sorted left to right) into cells at wide gaps."""
    cells: list[dict] = []
    for x0, _, x1, _, text, *_ in words:
        if cells and x0 - cells[-1]["x1"] <= WIDE_GAP:  # normal space: same cell
            cells[-1]["text"] += " " + text
            cells[-1]["x1"] = x1
        else:  # wide gap: a new cell starts here
            cells.append({"x0": x0, "x1": x1, "text": text})
    return cells


def page_lines(page, number: int) -> list[dict]:
    """Every visual line on a page (outside the margins), with its cells and position."""
    top = page.rect.height * TOP_MARGIN
    bottom = page.rect.height * (1 - BOTTOM_MARGIN)
    words = [w for w in page.get_text("words") if not (w[3] <= top or w[1] >= bottom)]
    words.sort(key=lambda w: (w[1], w[0]))

    rows: list[list] = []
    for w in words:  # words whose tops are within 2pt of each other share a line
        if rows and abs(w[1] - rows[-1][0][1]) <= 2:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [
        {"page": number, "y0": min(w[1] for w in r), "y1": max(w[3] for w in r),
         "words": [(w[0], w[4]) for w in sorted(r, key=lambda w: w[0])],  # (x0, text)
         "cells": split_cells(sorted(r, key=lambda w: w[0]))}
        for r in rows
    ]


def find_tables(lines: list[dict]) -> list[list[dict]]:
    """Group consecutive lines (across pages too) into table regions.

    A region starts at a multi-cell line and keeps going while lines are either
    multi-cell, or short wrapped lines starting under a known column ("Days").
    A long single-cell line (a normal paragraph) ends it.
    """
    tables, i = [], 0
    while i < len(lines):
        if len(lines[i]["cells"]) < 2:
            i += 1
            continue
        region, columns = [lines[i]], [c["x0"] for c in lines[i]["cells"]]
        j = i + 1
        while j < len(lines):
            cells = lines[j]["cells"]
            wrapped = (len(cells) == 1 and len(cells[0]["text"].split()) <= MAX_WRAP_WORDS
                       and any(abs(cells[0]["x0"] - x) <= COL_TOLERANCE for x in columns))
            if len(cells) < 2 and not wrapped:
                break
            region.append(lines[j])
            columns += [c["x0"] for c in cells]
            j += 1
        if sum(len(ln["cells"]) >= 3 for ln in region) >= MIN_FULL_ROWS:
            tables.append(region)
        i = j
    return tables


def rebuild_table(region: list[dict]) -> list[str]:
    """Turn a table region into self-describing rows: 'Header: value; Header: value'."""
    full = [ln for ln in region if len(ln["cells"]) >= 3]  # lines that start a row
    columns: list[float] = []  # column start positions, merged within 10pt
    for x in sorted(c["x0"] for ln in full for c in ln["cells"]):
        if not columns or x - columns[-1] > 10:
            columns.append(x)

    def col(x: float) -> int:
        """The column a word sits under: the rightmost column starting at or before it.

        (Word by word, not by gaps: "Debit/Credit" ends only ~5pt before "Source",
        too close for the gap rule, but each word's own position is unambiguous.)
        """
        return max([k for k, start in enumerate(columns) if start <= x + COL_TOLERANCE] or [0])

    header, rows = [""] * len(columns), []
    for ln in region:
        n_cols = len({col(x) for x, _ in ln["words"]})  # how many columns this line touches
        if not rows and n_cols < 3:  # lines before the first row = header
            target = header
        else:
            if n_cols >= 3:  # a line touching 3+ columns starts a new row
                rows.append([""] * len(columns))
            target = rows[-1]  # otherwise: a wrapped line continues the current row
        for x, text in ln["words"]:
            k = col(x)
            target[k] = (target[k] + " " + text).strip()

    # A cell filled only in the first row spans the whole table in the PDF:
    # repeat it on every row so each row stays complete on its own.
    for k in range(len(columns)):
        if len(rows) >= 3 and rows[0][k] and not any(r[k] for r in rows[1:]):
            for r in rows[1:]:
                r[k] = rows[0][k]
    return ["; ".join(f"{h}: {v}" if h else v for h, v in zip(header, r) if v) for r in rows]


def load_pdf(path: str) -> list[dict]:
    """Read a PDF page by page. Returns [{"page": 1, "text": "..."}, ...].

    Reads text as blocks (paragraphs) with positions, not as raw lines:
    this keeps word spacing intact and lets us spot headers/footers by position.
    """
    pages = []
    with pymupdf.open(path) as doc:
        # Decision #21: find tables first, across all pages (a row can cross a page break).
        lines = [ln for n, p in enumerate(doc, start=1) for ln in page_lines(p, n)]
        table_spans: dict[int, list[tuple[float, float]]] = {}  # page -> table line y-ranges
        table_text: dict[int, list[tuple[float, str]]] = {}  # page -> (y, rebuilt rows)
        for region in find_tables(lines):
            for ln in region:
                table_spans.setdefault(ln["page"], []).append((ln["y0"], ln["y1"]))
            first = region[0]  # rebuilt rows go where the table starts
            table_text.setdefault(first["page"], []).append(
                (first["y0"], "\n".join(rebuild_table(region))))

        def in_table(block, number: int) -> bool:
            """Does this block overlap a table line? Then it's a scrap: drop it."""
            return any(block[1] < y1 - 1 and block[3] > y0 + 1
                       for y0, y1 in table_spans.get(number, []))

        for number, page in enumerate(doc, start=1):  # humans count pages from 1
            top = page.rect.height * TOP_MARGIN
            bottom = page.rect.height * (1 - BOTTOM_MARGIN)

            # Each block: (x0, y0, x1, y1, text, block_no, type); type 0 = text
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            items = [  # (y, x, text) for every normal paragraph on the page
                (b[1], b[0], join_lines(b[4]))
                for b in blocks
                if not (b[3] <= top or b[1] >= bottom)  # skip blocks fully in a margin
                and not in_table(b, number)  # skip table scraps: replaced below
            ]
            items += [(y, 0, rows) for y, rows in table_text.get(number, [])]
            items.sort(key=lambda it: (round(it[0]), it[1]))  # top-to-bottom, then left-to-right
            paragraphs = [text for _, _, text in items]
            text = clean_text("\n\n".join(merge_continuations(paragraphs)))
            if text:  # skip blank pages, but keep the real page numbers
                pages.append({"page": number, "text": text})
    if not pages:
        raise ValueError(
            f"No text found in {path}. If it's a scanned image, it needs OCR, "
            "which this loader doesn't do."
        )
    return pages


# --- Piece 3: URL loader ----------------------------------------------------------
def load_url(url: str) -> list[dict]:
    """Download a web page and keep only its main text, saved as page 1."""
    html = trafilatura.fetch_url(url)
    if html is None:
        raise ValueError(f"Could not download {url}")
    text = trafilatura.extract(
        html,
        favor_recall=True,  # when unsure, keep text rather than drop it
        include_tables=True,  # policies often put fees/timelines in tables
        include_comments=False,
    )
    if not text:
        raise ValueError(
            f"No readable text at {url}. The page probably loads its text with "
            "JavaScript. Open it in a browser, Print > Save as PDF, and load the PDF."
        )
    return [{"page": 1, "text": clean_text(text)}]  # web pages have no pages


# --- Piece 4: save + command line ---------------------------------------------------
def ingest(source: str, name: str | None = None) -> Path:
    """Load a PDF path or URL, save it as data/clean/<name>.json, return that path."""
    is_url = source.startswith(("http://", "https://"))
    pages = load_url(source) if is_url else load_pdf(source)

    if name is None:  # default name: the PDF's file name, or the URL's last part
        name = source.rstrip("/").split("/")[-1] if is_url else Path(source).stem

    doc = {"source": source, "type": "url" if is_url else "pdf", "pages": pages}
    out = CLEAN_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: venv/bin/python src/ingest.py <pdf-path-or-url> [name]")

    path = ingest(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    doc = json.loads(path.read_text(encoding="utf-8"))
    total = sum(len(p["text"]) for p in doc["pages"])

    print(f"Saved {path.relative_to(PROJECT_ROOT)}")
    print(f"{len(doc['pages'])} page(s), {total:,} characters\n")
    for p in doc["pages"][:2]:  # preview the first two pages
        print(f"--- page {p['page']} (first 300 chars) ---\n{p['text'][:300]}\n")
