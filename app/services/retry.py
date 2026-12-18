"""Error classification and retry-with-backoff for external AI provider calls."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)
T = TypeVar("T")


class ProviderError(Exception):
    """An error from an external provider.

    retryable   -> temporary (rate limit, 5xx, timeout); may succeed later
    retry_after -> server-suggested wait in seconds, if any
    quota       -> daily/plan quota exhausted (try another model, or defer the job)
    """

    def __init__(self, message: str, *, retryable: bool, status: int | None = None,
                 retry_after: float | None = None, quota: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        self.quota = quota


class DeferJobError(Exception):
    """Raised to put the job back in the queue and resume after `delay` seconds."""

    def __init__(self, message: str, delay: float):
        super().__init__(message)
        self.delay = delay


class PermanentJobError(Exception):
    """Raised for errors retrying cannot fix (bad input, missing configuration)."""


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            dt = parsedate_to_datetime(value)
            return max(0.0, dt.timestamp() - time.time())
        except (TypeError, ValueError):
            return None


def error_from_response(provider: str, response: httpx.Response) -> ProviderError:
    status = response.status_code
    try:
        body_text = response.text[:500]
    except Exception:  # pragma: no cover
        body_text = ""
    retry_after = parse_retry_after(response.headers.get("retry-after"))
    compact = body_text.lower().replace(" ", "").replace("_", "")
    # Per-day quota exhaustion (e.g. Gemini quotaId "...PerDay...") won't clear by waiting a minute.
    quota = status == 429 and ("perday" in compact or "daily" in compact)
    if status in (408, 409, 425, 429) or status >= 500:
        return ProviderError(f"{provider} temporary error {status}: {body_text}", retryable=True, status=status,
                             retry_after=retry_after, quota=quota)
    if status in (401, 403):
        return ProviderError(f"{provider} rejected the API key ({status}). Check the server configuration.",
                             retryable=False, status=status)
    return ProviderError(f"{provider} error {status}: {body_text}", retryable=False, status=status)


def call_with_retries(fn: Callable[[], T], *, what: str, max_attempts: int = 4, base_delay: float = 2.0,
                      max_inline_wait: float = 90.0, sleep: Callable[[float], None] = time.sleep) -> T:
    """Run `fn`, retrying temporary failures with exponential backoff and jitter.

    If the provider asks us to wait longer than `max_inline_wait`, a DeferJobError is raised so the
    worker can release the job and resume it later instead of blocking a thread.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except httpx.TimeoutException as exc:
            err = ProviderError(f"{what}: request timed out", retryable=True)
            err.__cause__ = exc
        except httpx.TransportError as exc:
            err = ProviderError(f"{what}: network error ({exc.__class__.__name__})", retryable=True)
            err.__cause__ = exc
        except ProviderError as exc:
            err = exc
        if not err.retryable or err.quota:
            raise err
        if attempt >= max_attempts:
            if err.retry_after:
                raise DeferJobError(str(err), delay=err.retry_after) from err
            raise err
        delay = err.retry_after if err.retry_after is not None else base_delay * (2 ** (attempt - 1))
        delay += random.uniform(0, 1)
        if delay > max_inline_wait:
            raise DeferJobError(f"{what}: rate limited, resuming in {int(delay)}s", delay=delay) from err
        logger.warning("%s failed (attempt %d/%d): %s - retrying in %.1fs", what, attempt, max_attempts, err, delay)
        sleep(delay)
