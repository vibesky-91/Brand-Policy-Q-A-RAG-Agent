"""
Errors: turn any failure in the pipeline into a KIND we can count, explain and act on
(decision #28). Pure logic: no API calls, so every rule is testable offline.

Run the built-in tests from the project root:
    venv/bin/python src/errors.py
"""
import anthropic
import httpx
import voyageai.error as voyage
from postgrest.exceptions import APIError as SupabaseError


class ModelStoppedError(RuntimeError):
    """Sonnet stopped before finishing (max_tokens / refusal): no usable answer."""


# kind -> is it temporary (worth "try again in a minute")? and when do we alert?
KINDS = {
    "rate_limited":  {"temporary": True,  "alert": "spike"},  # too many requests per minute
    "busy":          {"temporary": True,  "alert": "spike"},  # overloaded, timeouts, network
    "database":      {"temporary": True,  "alert": "spike"},  # Supabase unreachable / erroring
    "model_stopped": {"temporary": False, "alert": "spike"},  # per question; a spike = prompt problem
    "auth":          {"temporary": False, "alert": "first"},  # bad key: the app is down for EVERYONE
    "quota":         {"temporary": False, "alert": "first"},  # spend limit / no credit: same
    "unknown":       {"temporary": False, "alert": "first"},  # a bug we didn't foresee
}


def classify(error: Exception, stage: str) -> dict:
    """{"kind", "stage", "temporary", "alert", "detail"} for an exception raised at `stage`
    (gate / embed / search / generate)."""
    kind = _kind(error, stage)
    return {"kind": kind, "stage": stage, **KINDS[kind], "detail": f"{type(error).__name__}: {error}"[:300]}


def _kind(e: Exception, stage: str) -> str:
    # ORDER MATTERS. Anthropic's spend-limit errors are subclasses of RateLimitError
    # (both HTTP 429): checked after rate limits, a permanent "out of budget" would look
    # like a temporary "try again in a minute", forever.
    if isinstance(e, (anthropic.EnforcedSpendLimitReachedError, anthropic.ContractSpendLimitReachedError,
                      anthropic.PaymentRequiredError, anthropic.OrganizationOnHoldError)):
        return "quota"
    if isinstance(e, anthropic.BadRequestError) and "credit balance" in str(e).lower():
        return "quota"  # "Your credit balance is too low" arrives as a plain 400
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                      voyage.AuthenticationError)):
        return "auth"
    if isinstance(e, (anthropic.RateLimitError, voyage.RateLimitError)):
        return "rate_limited"
    if isinstance(e, ModelStoppedError):
        return "model_stopped"
    if isinstance(e, SupabaseError) or (stage == "search" and isinstance(e, httpx.HTTPError)):
        return "database"  # a network error while searching = Supabase unreachable
    if isinstance(e, (anthropic.InternalServerError, anthropic.APIConnectionError,  # 5xx incl. 529, timeouts
                      voyage.ServerError, voyage.ServiceUnavailableError, voyage.APIConnectionError,
                      httpx.HTTPError)):
        return "busy"
    return "unknown"


# --- Tests: one fake error per rule (no API calls) ----------------------------------------
if __name__ == "__main__":
    req = httpx.Request("POST", "https://api.example.com")

    def http(cls, status: int, msg: str = "x"):  # how the Anthropic SDK builds its errors
        return cls(msg, response=httpx.Response(status, request=req), body=None)

    cases = [
        (http(anthropic.EnforcedSpendLimitReachedError, 429), "generate", "quota"),  # the subclass trap
        (http(anthropic.BadRequestError, 400, "Your credit balance is too low"), "gate", "quota"),
        (http(anthropic.BadRequestError, 400, "max_tokens too large"), "generate", "unknown"),
        (http(anthropic.AuthenticationError, 401), "generate", "auth"),
        (voyage.AuthenticationError("bad key"), "embed", "auth"),
        (http(anthropic.RateLimitError, 429), "generate", "rate_limited"),
        (voyage.RateLimitError("3 RPM"), "embed", "rate_limited"),
        (http(anthropic.OverloadedError, 529), "generate", "busy"),
        (anthropic.APITimeoutError(request=req), "generate", "busy"),
        (voyage.ServiceUnavailableError("down"), "embed", "busy"),
        (SupabaseError({"message": "relation does not exist"}), "search", "database"),
        (httpx.ConnectError("no route"), "search", "database"),
        (httpx.ConnectError("no route"), "embed", "busy"),  # same error, different stage
        (ModelStoppedError("max_tokens"), "generate", "model_stopped"),
        (KeyError("content"), "generate", "unknown"),
    ]
    bad = 0
    for err, stage, want in cases:
        got = classify(err, stage)
        bad += got["kind"] != want
        print(f"{'OK ' if got['kind'] == want else 'BUG'} {stage:<8} {type(err).__name__:<32} -> "
              f"{got['kind']:<13} temporary={got['temporary']!s:<5} alert={got['alert']}")
    print(f"\n{len(cases) - bad}/{len(cases)} classified as expected")
