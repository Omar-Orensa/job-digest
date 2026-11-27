"""Live check of apply links (M7).

ok          the page answers (2xx, or a redirect that keeps the job's id)
dead        404 or 410, or an applicant-tracking site redirecting away from the job's id (closed posting)
unverified  timeouts, connection errors, 403/429/5xx or a spent time budget: kept, never dropped

Each link has a short timeout and the whole check has a time budget, so a slow site cannot block the run.
"""
from __future__ import annotations

import logging
import re
import time
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)

_ATS_HOSTS = ("greenhouse.io", "ashbyhq.com", "lever.co", "workable.com", "smartrecruiters.com")
# Hosts whose job pages are never requested (Workable: only its public API is used). A job from these boards was
# listed in the board's API response this run, so its link counts as live without a check.
NO_FETCH_HOSTS = ("workable.com",)


def never_fetch(url: str) -> bool:
    host = urlsplit(url).netloc.lower()
    return any(host == h or host.endswith("." + h) for h in NO_FETCH_HOSTS)
_ID_SEGMENT = re.compile(r"\d{3,}|[0-9a-f]{8}-[0-9a-f]{4}-", re.IGNORECASE)


def _job_id_segment(url: str) -> str | None:
    """The path segment that identifies the job (digits or a uuid), if any."""
    for segment in reversed([s for s in urlsplit(url).path.split("/") if s]):
        if _ID_SEGMENT.search(segment):
            return segment
    return None


def classify(url: str, status: int, final_url: str) -> tuple[str, str]:
    if status in (404, 410):
        return "dead", f"HTTP {status}"
    if status in (403, 429) or status >= 500 or status in (400, 405):
        return "unverified", f"HTTP {status}"
    host = urlsplit(final_url).netloc.lower()
    job_segment = _job_id_segment(url)
    if any(h in host for h in _ATS_HOSTS) and job_segment and job_segment not in final_url:
        return "dead", "redirected away from the job (closed)"
    return "ok", f"HTTP {status}"


def check(client: httpx.Client, url: str, timeout: float) -> tuple[str, str]:
    """HEAD first (cheap); fall back to a streamed GET that reads no body when HEAD is not allowed."""
    try:
        response = client.head(url, follow_redirects=True, timeout=timeout)
        if response.status_code in (400, 403, 405, 501):
            with client.stream("GET", url, follow_redirects=True, timeout=timeout) as streamed:
                return classify(url, streamed.status_code, str(streamed.url))
        return classify(url, response.status_code, str(response.url))
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        return "unverified", type(exc).__name__


def check_many(client: httpx.Client, urls: list[str], timeout: float, budget: float,
               clock=time.monotonic) -> dict[str, tuple[str, str]]:
    """Check each url once, stopping (as "unverified") when the time budget is spent."""
    results: dict[str, tuple[str, str]] = {}
    deadline = clock() + budget
    for url in urls:
        if url in results:
            continue
        remaining = deadline - clock()
        if remaining <= 0:
            results[url] = ("unverified", "time budget spent")
            continue
        results[url] = check(client, url, min(timeout, remaining))
        log.info("link %s: %s (%s)", url, *results[url])
    return results
