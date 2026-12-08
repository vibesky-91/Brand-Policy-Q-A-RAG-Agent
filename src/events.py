"""
Events: one row per question in Supabase's `events` table, plus alerts
(decisions #28, #29). Logging must never break an answer: if Supabase is down,
the event is printed instead.

Alert rules (from errors.KINDS):
  "first" kinds (auth, quota, unknown): alert on the FIRST one, since the app is down for everyone
  "spike" kinds (rate_limited, busy, ...): alert when SPIKE_THRESHOLD happen within SPIKE_WINDOW_MIN
Either way, at most one alert per kind per window: a dead key must not send one alert per user.
"""
import json
import os
import time
from datetime import datetime, timedelta, timezone

import httpx

SPIKE_WINDOW_MIN = 10
SPIKE_THRESHOLD = 5
_last_alert: dict[str, float] = {}  # kind -> when we last alerted (this server process)


# --- Piece 3a: write one event ---------------------------------------------------------------
def log_event(sb, event: dict) -> bool:
    """Insert one row. Never raises: on failure, print the event so it isn't lost entirely."""
    try:
        if sb is None:
            raise RuntimeError("no database client")
        sb.table("events").insert(event).execute()
        return True
    except Exception as e:
        print(f"[events] not logged to Supabase ({type(e).__name__}); event: {json.dumps(event, default=str)[:1500]}")
        return False


# --- Piece 3b: decide whether to alert (pure rule + a database count) ----------------------------
def should_alert(rule: str, recent: int, seconds_since_last_alert: float | None) -> bool:
    """Pure decision. `recent` = errors of this kind in the window, including this one."""
    if seconds_since_last_alert is not None and seconds_since_last_alert < SPIKE_WINDOW_MIN * 60:
        return False  # already alerted about this kind recently
    return recent >= (1 if rule == "first" else SPIKE_THRESHOLD)


def recent_count(sb, kind: str) -> int | None:
    """How many events of this error kind in the window? None if the database can't say."""
    since = (datetime.now(timezone.utc) - timedelta(minutes=SPIKE_WINDOW_MIN)).isoformat()
    try:
        r = (sb.table("events").select("id", count="exact")
             .eq("error_kind", kind).gte("created_at", since).execute())
        return r.count or 0
    except Exception:
        return None


def check_alert(sb, err: dict) -> None:
    """Called after an error event was logged. `err` comes from errors.classify()."""
    kind = err["kind"]
    recent = recent_count(sb, kind) if sb is not None else None
    if recent is None:  # can't count (database down?): treat this as the first one
        recent = SPIKE_THRESHOLD
    last = _last_alert.get(kind)
    if should_alert(err["alert"], recent, None if last is None else time.time() - last):
        _last_alert[kind] = time.time()
        send_alert(f"Policy Q&A: {kind} error at stage '{err['stage']}' "
                   f"({recent} in the last {SPIKE_WINDOW_MIN} min). {err['detail'][:200]}")


def send_alert(text: str) -> None:
    """Print always; also post to a webhook (Slack-style {"text": ...}) if one is configured."""
    print(f"🚨 ALERT: {text}")
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if url:
        try:
            httpx.post(url, json={"text": text}, timeout=5)
        except httpx.HTTPError as e:
            print(f"[alert] webhook failed: {type(e).__name__}")


# --- Tests for the pure rule (no database, no network) ------------------------------------------
if __name__ == "__main__":
    cases = [  # (rule, recent, seconds since last alert, expected)
        ("first", 1, None, True),    # first auth error: alert now
        ("first", 2, 30, False),     # second one 30s later: already alerted
        ("first", 3, 700, True),     # still broken 11+ minutes later: remind
        ("spike", 4, None, False),   # 4 rate limits: below threshold
        ("spike", 5, None, True),    # 5th in the window: spike
        ("spike", 9, 120, False),    # still spiking, alerted 2 min ago: stay quiet
    ]
    for rule, recent, since, want in cases:
        got = should_alert(rule, recent, since)
        print(f"{'OK ' if got == want else 'BUG'} rule={rule:<5} recent={recent} last_alert={since!s:<5}s ago -> alert={got}")
