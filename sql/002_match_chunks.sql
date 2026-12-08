-- Session 2 · retrieve: top-k nearest chunks by cosine distance (decision #14).
-- Run once in Supabase: Dashboard > SQL Editor > New query > paste > Run.
-- Python calls it with: sb.rpc("match_chunks", {...})

create or replace function match_chunks(
  query_embedding vector(1024),          -- the question, embedded as "query"
  match_method    text default 'sections', -- which chunker's rows to search
  match_count     int  default 5           -- top-k
)
returns table (
  id          bigint,
  doc_name    text,
  method      text,
  chunk_index int,
  section     text,
  page_start  int,
  page_end    int,
  content     text,
  similarity  double precision           -- 1.0 = same direction, higher = closer
)
language sql stable
as $$
  select c.id, c.doc_name, c.method, c.chunk_index, c.section,
         c.page_start, c.page_end, c.content,
         1 - (c.embedding <=> query_embedding) as similarity
  from chunks c
  where c.method = match_method          -- never mix fixed + sections (decision #12)
  order by c.embedding <=> query_embedding  -- <=> = cosine distance, smallest first
  limit match_count;
$$;

-- Supabase lets anyone with the public key call functions by default.
-- Lock this one to the secret key, like the table itself (decision #5).
revoke execute on function match_chunks from public, anon, authenticated;
grant execute on function match_chunks to service_role;
