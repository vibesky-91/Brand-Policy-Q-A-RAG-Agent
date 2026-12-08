-- Session 4 · precise citations (decision #27): where pages break INSIDE each chunk.
-- Run once in Supabase: Dashboard > SQL Editor > New query > paste > Run.
-- Then re-run store.py so every row gets its page_breaks (downstream re-run rule).

-- 1. New column: offsets into `content` where a new page begins. '{}' = the chunk sits on one page.
alter table chunks add column if not exists page_breaks int[] not null default '{}';

-- 2. match_chunks must also return it. Postgres can't change a function's output
--    columns in place, so drop and recreate (same body as 002, plus page_breaks).
drop function if exists match_chunks(vector, text, int);

create function match_chunks(
  query_embedding vector(1024),
  match_method    text default 'sections',
  match_count     int  default 5
)
returns table (
  id          bigint,
  doc_name    text,
  method      text,
  chunk_index int,
  section     text,
  page_start  int,
  page_end    int,
  page_breaks int[],
  content     text,
  similarity  double precision
)
language sql stable
as $$
  select c.id, c.doc_name, c.method, c.chunk_index, c.section,
         c.page_start, c.page_end, c.page_breaks, c.content,
         1 - (c.embedding <=> query_embedding) as similarity
  from chunks c
  where c.method = match_method
  order by c.embedding <=> query_embedding
  limit match_count;
$$;

-- 3. A recreated function gets default permissions again: lock it to the secret key (decision #5).
revoke execute on function match_chunks from public, anon, authenticated;
grant execute on function match_chunks to service_role;
