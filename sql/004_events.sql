-- Session 4 · error handling + analytics (decisions #28, #29): one row per question asked.
-- Run once in Supabase: Dashboard > SQL Editor > New query > paste > Run.

create table if not exists events (
  id           bigint generated always as identity primary key,
  created_at   timestamptz not null default now(),
  session_id   text,                 -- one browser session (later: per-visitor usage limits)
  question     text not null,        -- decision #29: stored for 30 days, then deleted
  status       text not null check (status in
                 ('answered', 'not_covered', 'off_topic', 'unverified', 'error')),
  error_kind   text check (error_kind in
                 ('rate_limited', 'busy', 'database', 'model_stopped', 'auth', 'quota', 'unknown')),
  error_stage  text check (error_stage in ('gate', 'embed', 'search', 'generate')),
  error_detail text,                 -- exception type + message, for debugging
  cost_usd     numeric(10, 6) not null default 0,
  latency_ms   int,
  retrieved    int[],                -- chunk_index of the chunks Sonnet saw
  debug        jsonb                 -- gate reason, quote checks, Sonnet's raw answer...
);

-- Spike checks and analytics always filter by time (and often by error kind).
create index if not exists events_created_at on events (created_at desc);
create index if not exists events_error_kind on events (error_kind, created_at desc) where error_kind is not null;

-- Same lockdown as the chunks table (decision #5): only the secret key can read or write.
alter table events enable row level security;
grant select, insert, delete on events to service_role;

-- Retention (decision #29): every night at 03:00 UTC, delete events older than 30 days.
-- pg_cron is Supabase's built-in scheduler; this line switches it on if it isn't already.
create extension if not exists pg_cron;
select cron.schedule(
  'purge-old-events',
  '0 3 * * *',
  $$delete from events where created_at < now() - interval '30 days'$$
);
