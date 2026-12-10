from __future__ import annotations

import time
from typing import Callable, TypeVar

import httpx

import ollama

from .logging import ollama_logger

T = TypeVar("T")

# Ollama's HTTP endpoint signals "busy, try again" with these on
# both the generate/chat API and the show endpoint. Anything else
# (a 404 for an unknown model, a 400 for malformed input) would
# fail identically on retry and is left to surface immediately.
_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset(
    {429, 500, 502, 503, 504}
)


def is_transient_failure(exc: Exception) -> bool:
    """True when a failure is worth retrying.

    Connection resets, request timeouts, and Ollama's
    "overloaded" HTTP responses (429, 5xx) can all succeed on a
    retry — Ollama queues poorly-serialized requests when its
    single inference engine is busy, and connection drops happen
    when the server is mid-load. Application errors (unknown
    model, malformed prompt, context overflow) are not.

    The check follows the exception's `__cause__` chain: adapters
    that re-wrap SDK errors (e.g. `OllamaModel.load` raising a
    RuntimeError over an httpx timeout) keep the original error as
    the cause, and must not be classified as permanent just
    because of the wrapper.
    """

    seen: set[int] = set()

    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))

        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True

        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
            return True

        if isinstance(exc, ollama.ResponseError):
            if (
                getattr(exc, "status_code", None)
                in _TRANSIENT_HTTP_STATUSES
            ):
                return True

        exc = exc.__cause__

    return False


def retry(
    fn: Callable[[], T],
    *,
    max_attempts: int,
    base_delay: float,
    description: str,
) -> T:
    """Run `fn` immediately, retrying only transient failures.

    Waits `base_delay * 2 ** (attempt - 1)` seconds between
    attempts. A non-transient exception (or the last attempt
    failing) propagates unchanged.

    Called with the request *as a callable* so each attempt
    builds a fresh request rather than replaying a closeable body.
    """

    assert max_attempts >= 1, "max_attempts must be at least 1"

    attempt = 1

    while True:

        try:
            return fn()

        except Exception as exc:

            if attempt >= max_attempts or not is_transient_failure(exc):
                raise

            delay = base_delay * (2 ** (attempt - 1))

            ollama_logger.warning(
                "Transient Ollama failure (%s), attempt %d/%d; "
                "retrying in %.1fs.",
                description,
                attempt,
                max_attempts,
                delay,
                extra={
                    "event": "ollama_retry",
                    "description": description,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "delay": delay,
                    "error": str(exc),
                },
            )

            time.sleep(delay)

            attempt += 1