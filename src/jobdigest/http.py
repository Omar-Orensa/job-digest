"""Shared HTTP client with retries for job sources."""
from __future__ import annotations

import os
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from jobdigest import __version__

_RETRY_STATUS = {429, 500, 502, 503, 504}


def user_agent() -> str:
    contact = os.environ.get("CONTACT_EMAIL", "").strip()
    suffix = f"; contact: {contact}" if contact else ""
    return f"jobdigest/{__version__} (personal daily job digest{suffix})"


def make_client(timeout: float = 20, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        headers={"User-Agent": user_agent()},
        follow_redirects=True,
        transport=transport,
    )


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRY_STATUS
    return isinstance(exc, httpx.TransportError)


def _wait(retry_state) -> float:
    """Honor Retry-After (capped at 30s) on 429/503, else exponential backoff."""
    exc = retry_state.outcome.exception()
    if isinstance(exc, httpx.HTTPStatusError):
        retry_after = exc.response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return min(float(retry_after), 30.0)
    return wait_exponential(multiplier=2, min=2, max=20)(retry_state)


def _get(client: httpx.Client, url: str, params: dict[str, Any] | None, attempts: int, accept: str) -> httpx.Response:
    @retry(retry=retry_if_exception(_retryable), wait=_wait, stop=stop_after_attempt(attempts), reraise=True)
    def _attempt() -> httpx.Response:
        response = client.get(url, params=params, headers={"Accept": accept})
        response.raise_for_status()
        return response

    return _attempt()


def get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None, attempts: int = 3) -> Any:
    return _get(client, url, params, attempts, "application/json").json()


def get_text(client: httpx.Client, url: str, attempts: int = 3) -> str:
    return _get(client, url, None, attempts, "application/rss+xml, application/xml, text/xml").text
