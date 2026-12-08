-- Session 2 · store: one row per chunk, from BOTH chunkers (decision #12).
-- Run once in Supabase: Dashboard > SQL Editor > New query > paste > Run.

create table if not exists chunks (
  id          bigint generated always as identity primary key,
  doc_name    text not null,                    -- e.g. 'swiggy_refund_policy'
  method      text not null
              check (method in ('fixed', 'sections')),  -- which chunker made it
  chunk_index int  not null,                    -- order within the document
  section     text,                             -- heading; empty for 'fixed'
  page_start  int  not null,
  page_end    int  not null,
  n_words     int  not null,
  content     text not null,                    -- the EXACT text: what gets quoted
  embedding   vector(1024) not null,            -- voyage-4-lite (decision #4)
  created_at  timestamptz not null default now(),

  -- the same chunk can't be stored twice: re-running the loader is safe
  unique (doc_name, method, chunk_index)
);

-- Same security as smoke_test (decision #5): locked to the public,
-- readable and writable only with the secret key.
alter table chunks enable row level security;
grant select, insert, update, delete on chunks to service_role;
