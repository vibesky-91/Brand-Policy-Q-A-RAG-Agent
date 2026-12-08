# Brand Policy Q&A RAG Agent

A question-answering assistant for brand policy documents such as refund, cancellation, privacy, and terms & conditions policies. Customers ask questions in plain language. The assistant answers **only from the policy itself**, and **every answer quotes the exact policy text, which code checks word for word** before anyone sees it.

> Why this matters: policy questions have legal and financial consequences. A fluent answer that invents a refund rule is worse than no answer. This project treats **"provably grounded or not shown at all"** as the core product requirement.

---

## What it does

- **Answers policy questions in everyday language.** For example, "I ordered by mistake, can I cancel?" or "my refund hasn't reached my bank". Hinglish and Hindi questions work too.
- **Quotes the source, verbatim, with a precise citation:** the clause heading the quote sits under, and its page number.
- **Knows when *not* to answer**, and says which kind of "no" it is:

  | Situation | What the user gets |
  |---|---|
  | Off-topic ("write me a poem") | A polite decline, before any search runs |
  | On-topic, but the policy doesn't cover it ("my food was cold") | A pointer to a human (customer care) instead of a guess |
  | An answer was drafted, but its quotes couldn't be verified | Nothing from the draft is shown. The user is escalated to a human |
  | A service is busy or down | A clear "try again in a minute" or "unavailable" message. The owner is alerted |

- **Measures itself.** A hand-written golden set scores retrieval (recall@k), so design choices are made on numbers, not impressions.

The design is **brand- and document-agnostic**. Nothing in the pipeline is specific to one company: a new policy is ingested, chunked, embedded and stored the same way. Multi-document and multi-brand support (routing a question to the right policy) is the next stage. See [Roadmap](#roadmap).

---

## How it works

```
 INGEST ──► CHUNK ──► EMBED ──► STORE ─────────────────────────┐   (once per document)
                                                               ▼
 question ──► GATE ──► EMBED ──► RETRIEVE ──► GENERATE ──► VERIFY ──► RESPOND   (every question)
             (in scope?)  (query)   (top-k)     (JSON +      (quotes    (answer + cited
                                                 quotes)     exist?)     quotes, or a
                                                                         safe "no")
```

| Stage | What happens |
|---|---|
| **Ingest** | PDFs and web pages become clean text, kept **page by page** so every quote can be traced to a page. Headers and footers are removed by position. Tables are rebuilt into self-describing rows (`Payment Method: UPI; TAT: 5-7 Business Days`) so they stay meaningful once split from the table |
| **Chunk** | Text is split into retrievable pieces **at the document's own structure**: section headings and numbered clauses (see principles below) |
| **Embed** | Each chunk becomes a 1,024-number vector capturing its meaning |
| **Store** | The chunk text, its vector, its section and its pages are saved together in Postgres |
| **Gate** | A small, fast model decides whether the question is about the policy at all. Off-topic questions are declined before any search or large-model cost |
| **Retrieve** | The question is embedded and compared with every chunk. The top *k* closest chunks are returned |
| **Generate** | A large model answers **only** from those chunks, as structured JSON: `can_answer`, `answer`, and the exact `quotes` it relied on |
| **Verify** | Plain code (no AI) checks that every quote appears in its cited chunk. Any failure means the answer is not shown |
| **Respond** | The user sees the answer plus the policy's own wording for each quote, labelled with its clause heading and page |

---

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Language | **Python 3.12** | The whole pipeline |
| Ingest | **PyMuPDF** | PDF text with word positions (page-aware extraction, table rebuilding) |
| Ingest | **Trafilatura** | Main-text extraction from policy web pages |
| Embeddings | **Voyage AI** (`voyage-4-lite`, 1,024 dims) | Turning chunks and questions into vectors |
| Vector store | **Supabase** (Postgres + **pgvector**) | Storing chunks and vectors; cosine search inside the database via a SQL function |
| Numerical check | **NumPy** | A hand-written cosine search that cross-checks the database's results |
| Scope gate | **Claude Haiku** (Anthropic API) | A cheap, fast in-scope / out-of-scope decision |
| Answering | **Claude Sonnet** (Anthropic API) | Grounded answers as schema-enforced JSON (structured outputs) |
| UI | **Streamlit** | Chat interface |
| Observability | Supabase `events` table + **pg_cron** | One row per question (status, error kind, cost, latency), plus automatic 30-day retention |

The core RAG components (**chunking, cosine search, quote verification, evaluation**) are written by hand rather than imported from a RAG framework, so every behaviour is visible, testable, and explainable.

---

## Principles and techniques

### Retrieval
- **Section-aware (structural) chunking.** Policies are written in clauses, so chunks are cut at headings and numbered clauses rather than every *N* words. Tiny sections (under 40 words) are merged forward, and long ones are split at paragraph breaks, never mid-sentence. A **fixed-size window with overlap** is kept only as a fallback for text with no structure. Why it matters: a fixed cutter can split a clause's *condition* from its *outcome*, so retrieval returns "you get a refund" without "only if…".
- **Asymmetric embeddings.** Chunks are embedded as *documents* and questions as *queries*, the mode the embedding model provides for question-to-passage search.
- **Cosine similarity (proximity).** Relevance is the angle between the question's vector and each chunk's vector: same direction means same meaning, whatever the wording. Search is exact (no approximate index), which is right at this scale.
- **Top-k retrieval.** The closest *k* chunks (k = 5) go to the answering model. That's the trade-off between missing evidence (k too small) and diluting the context (k too large).

### Generation
- **Grounding.** The model is instructed to use only the supplied sources and to abstain when they don't answer the question.
- **Structured outputs.** Answers follow a strict JSON schema, so every response has the same fixed places to inspect when something goes wrong.
- **Defence in depth.** Off-topic questions are stopped by the gate *and* by the answering prompt. The gate **fails open** (if unsure, it lets the question through), because turning away a real customer is worse than spending one extra call.

### Verification
- **Verbatim quote verification.** Every quote must appear in its cited chunk. Matching is *normalized* only for typography that never changes meaning (whitespace, curly vs straight quotes, dash styles), and quotes under 4 words don't count as evidence.
- **Show the source, not the model's copy.** The user sees the policy's own text for the matched span, never the model's retyped version.
- **All-or-nothing display.** If any quote fails, the whole answer is withheld and the user is escalated, because a partly verified answer can still mislead.
- **Precise citations.** Each quote is labelled with the nearest clause heading above it and its own page, using page-break positions stored with each chunk.

### Evaluation
- **Golden set.** Hand-written customer-voice questions, each with an expected outcome (`answered` / `not_covered` / `off_topic`), the exact policy sentences that answer it (for scoring retrieval), and a reference reply (for scoring answers). A validator checks every gold sentence exists word for word in the document before any scoring runs.
- **recall@k with an "all evidence" rule.** A question only counts as found if *every* required passage is in the top *k*, so retrieving the outcome without its condition counts as a miss.

  First result, on one refund policy (14 scored questions):

  | Chunker | recall@1 | recall@3 | recall@5 |
  |---|---|---|---|
  | Fixed-size + overlap | 43% | 71% | 79% |
  | **Section-aware** | **50%** | 71% | **93%** |

  Fixed-size chunking cut three answers across chunk borders. No value of *k* can recover those, so they're structural misses. Section-aware chunking's only miss was a ranking miss (the evidence was at rank 6), which retrieval improvements can fix.

### Reliability and observability
- **Error classification.** Every failure is classified by **kind** (rate limited, busy, database, auth, quota, model stopped, unknown) and **stage** (gate, embed, search, generate). Temporary errors get "try again in a minute". Permanent ones get "unavailable".
- **Alerting.** Alerts fire on the **first** permanent error (a bad key means the app is down for everyone) and on **spikes** of temporary errors, at most once per kind per 10 minutes.
- **Event log.** Every question is logged with its outcome, cost and latency for analytics and debugging. Real failed questions become future golden-set cases. Questions are kept for 30 days.

---

## Project structure

```
app.py                  Streamlit chat UI
src/
  ingest.py             PDF / URL → clean, page-aware text (tables rebuilt as rows)
  chunking.py           section-aware + fixed-size chunkers (hand-written)
  store.py              embed chunks, replace a document's rows, read-back check
  retrieve.py           pgvector search + hand-written NumPy cosine search
  gate.py               in-scope check before retrieval
  generate.py           grounded answer as structured JSON
  verify.py             verbatim quote verification
  ask.py                the full pipeline: gate → retrieve → generate → verify → respond
  errors.py             error classification (kind × stage)
  events.py             event logging + alert rules
  check_golden.py       golden-set validator
  evaluate.py           recall@k for both chunkers
sql/                    database setup, run in order (001 → 004)
DECISIONS.md            every design decision, with the alternative rejected and why
BACKLOG.md              deliberately parked work, with when to revisit it
```

---

## Running it locally

**Requirements:** Python 3.12, a Supabase project, and API keys for Anthropic and Voyage AI.

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

Create a `.env` file in the project root. It is git-ignored, so never commit it:

```
ANTHROPIC_API_KEY=...
VOYAGE_API_KEY=...
SUPABASE_URL=...
SUPABASE_KEY=...          # the secret (server-side) key
ALERT_WEBHOOK_URL=...     # optional: Slack-style webhook for alerts
```

Set up the database: in the Supabase SQL Editor, run `sql/001_chunks.sql` through `sql/004_events.sql` in order.

Then ingest and store a policy, and start the app:

```bash
venv/bin/python src/ingest.py path/to/policy.pdf          # or a URL → data/clean/<name>.json
venv/bin/python src/store.py data/clean/<name>.json       # chunk + embed + store
venv/bin/streamlit run app.py                             # chat UI at localhost:8501
```

Useful checks, none of which call an API:

```bash
venv/bin/python src/verify.py        # quote verification cases
venv/bin/python src/ask.py --test    # response + citation logic
venv/bin/python src/errors.py        # error classification
venv/bin/python src/events.py        # alert rules
```

Policy documents, the golden set and evaluation results live in `data/`, which is deliberately not part of this repository.

---

## Roadmap

- **Multiple documents and brands.** Route each question to the right policy, with per-document scope descriptions.
- **Hybrid search.** Add hand-written **BM25** keyword search, fused with vector search via Reciprocal Rank Fusion, for exact terms like payment-method names and fees.
- **Neighbour-chunk fetch.** Pull adjacent chunks of the same section when a clause's condition and outcome land in different chunks.
- **Conversation memory, clarifying questions and suggested follow-ups.**
- **Answer-faithfulness grading.** Check the answer's wording against its own quotes (e.g. "full refund" vs "up to 100%").
- **Server-side usage limits.** Per-visitor and global daily caps.

The reasoning behind every design choice so far is recorded in [DECISIONS.md](DECISIONS.md).

---

*This is an independent learning project, not affiliated with or endorsed by any brand whose public policy documents it is tested on. Answers are informational. The policy document itself, and the brand's customer care, are the authority.*
