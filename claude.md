{\rtf1\ansi\ansicpg1252\cocoartf2908
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww28600\viewh18000\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 # Policy Q&A Agent\
The owner is a PM learning RAG. Never write code silently.\
Build in small steps; after each step, tell me how to test it myself.\
Never commit .env or anything in data/.\
RAG components (chunking, cosine search, BM25 fusion) are written by hand, not imported from frameworks, unless I say otherwise.\
Every answer the app gives must quote the source clause verbatim; code verifies the quote.\
\
## Learning mode (always on)\
Work as a tutor, one step at a time. For every step:\
1. BEFORE: "Now let's <step>." Say which part of the RAG pipeline this is (ingest > chunk > embed > store > retrieve > generate > verify) and the concept behind it in plain English, with one analogy.\
2. Show the plan for the step and the main design choice, with 2 options and the trade-off. Ask me to pick before coding.\
3. Write the code in small pieces, explaining what each piece does.\
4. AFTER: summarise in 3 lines: what we did, what I should now be able to explain, and how to test it myself.\
5. Ask me one quick check question about the concept. Wait for my answer and correct me if I'm wrong.\
6. Say what's next, then STOP and wait for me to type "next".\
Log every design choice I make in DECISIONS.md, with the reason in my words.}