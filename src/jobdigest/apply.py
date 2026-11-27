"""Direct employer apply links for aggregator jobs (no login, no sign-up, no paywall workarounds).

Every job keeps two URLs: listing_url (the board page, for attribution) and apply_url. apply_url counts as
resolved when it is on the employer's own site or a known applicant tracking system (ATS).

1. from_fields(): free, for every job. Uses the source's API apply field (already in apply_url when the
   parser found one), then links in the posting text: ATS links, "To apply: <url>" lines, careers pages.
2. Resolver.resolve(): network, for picked jobs only. Reads the public listing page (robots.txt checked,
   one request at a time per host with a pause) and takes an outbound employer or ATS link, or follows
   the board's own apply redirect one hop when it points off the board. A blocked page (403), a sign-up
   page, or no outbound link leaves the job unresolved; nothing is retried with other headers or tools.
Results are cached in state/apply_links.jsonl so a listing page is read at most once a week.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
from selectolax.lexbor import LexborHTMLParser

from jobdigest.models import Job

log = logging.getLogger(__name__)

ATS_HOSTS = (
    "greenhouse.io", "ashbyhq.com", "lever.co", "workable.com", "smartrecruiters.com", "breezy.hr",
    "recruitee.com", "personio.de", "personio.com", "teamtailor.com", "bamboohr.com", "join.com", "jobvite.com",
    "myworkdayjobs.com", "icims.com", "pinpointhq.com", "comeet.com", "applytojob.com", "freshteam.com",
    "homerun.co", "jobs.gem.com", "ats.rippling.com", "dover.com", "recruitcrm.io", "zohorecruit.com",
)
# Job boards, social sites and app stores: never an employer apply link.
NOT_EMPLOYER_HOSTS = (
    "weworkremotely.com", "himalayas.app", "jobicy.com", "jobi.cy", "remoteok.com", "remoteok.io", "remotive.com",
    "workingnomads.com", "arbeitnow.com", "arbeitnow.ch", "arbeitnow.co.uk", "arbeitnow.fr", "linkedin.com",
    "indeed.com", "glassdoor.com", "glassdoor.de", "wellfound.com", "angel.co", "facebook.com", "twitter.com",
    "x.com", "instagram.com", "youtube.com", "tiktok.com", "apps.apple.com", "play.google.com",
    "chromewebstore.google.com", "addons.mozilla.org", "microsoftedge.microsoft.com", "apps.microsoft.com",
    "producthunt.com", "toptal.com", "trustpilot.com", "paypal.me", "g.page", "medium.com", "github.com",
    "bit.ly", "t.co",
)
# A link into any of these is a login, sign-up or paid-plan page.
_GATED = re.compile(r"(?i)(?:^|[/?&=.])(?:log-?in|sign-?in|sign-?up|register|registration|auth|accounts?|premium|pricing|"
                    r"subscribe|subscription|unlock|checkout|upgrade)(?:$|[/?&=#.])")
_APPLY_TEXT = re.compile(r"(?i)\bapply\b|application|company portal|employer'?s? (site|website)")
_APPLY_LINE = re.compile(r"(?i)(?:to apply|apply (?:here|at|via|on|online|now)|application link)\s*[:\-]?\s*(https?://\S+)")
# A careers landing page (".../careers", ".../jobs"), not a sub-page such as benefits or a privacy notice.
_CAREERS_PATH = re.compile(r"(?i)/(careers?|jobs|join-us|open-positions|vacancies|openings)/?$")
_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"')\]]+")


def host(url: str) -> str:
    return urlsplit(url).netloc.lower().split(":")[0].removeprefix("www.")


def _host_in(h: str, hosts: tuple[str, ...]) -> bool:
    return any(h == d or h.endswith("." + d) for d in hosts)


def is_ats(url: str) -> bool:
    """A company's board on a known ATS (jobs.lever.co/acme, acme.breezy.hr), not the ATS vendor's own site."""
    h, path = host(url), urlsplit(url).path
    domain = next((d for d in ATS_HOSTS if h == d or h.endswith("." + d)), None)
    if domain is None or path.lower().endswith(".pdf"):
        return False
    if h == "join.com":
        return path.startswith("/companies/")
    if h == domain:   # the vendor's own site, except hosts that are themselves job boards (jobs.gem.com)
        return domain.count(".") >= 2 and bool(path.strip("/"))
    return True


def is_employer_link(url: str, board_url: str = "") -> bool:
    """An http(s) link off the board, not a known board/social host, and not a login or paid-plan page."""
    h = host(url)
    if not url.lower().startswith(("http://", "https://")) or not h:
        return False
    if board_url and h == host(board_url):
        return False
    parts = urlsplit(url)
    return not _host_in(h, NOT_EMPLOYER_HOSTS) and not _GATED.search(f"{parts.path}?{parts.query}")


def _clean(url: str) -> str:
    return url.rstrip(".,;:!)>]}'\"")


def from_fields(job: Job) -> Job:
    """Resolve apply_url from data the source already gave us (no network). Returns the same job."""
    if job.direct_apply:
        job.apply_resolved = True
        return job
    if is_employer_link(job.apply_url, job.listing_url):   # the source's API apply field
        job.apply_resolved = True
        return job
    text = job.description_text
    candidates = [_clean(m.group(1)) for m in _APPLY_LINE.finditer(text)]
    links = [_clean(u) for u in job.description_links + _URL_IN_TEXT.findall(text)]
    candidates += [u for u in links if is_ats(u)]
    candidates += [u for u in links if _CAREERS_PATH.search(urlsplit(u).path)]
    for url in candidates:
        if is_employer_link(url, job.listing_url):
            job.apply_url, job.apply_resolved, job.apply_detail = url, True, "from the posting text"
            return job
    return job


@dataclass
class Resolver:
    """Reads public listing pages for picked jobs. One instance per run."""
    client: httpx.Client
    delay_seconds: float = 2.0
    budget_seconds: float = 40.0
    cache: dict[str, dict[str, Any]] = field(default_factory=dict)   # job id -> cached row
    today: str = ""
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    new_rows: list[dict[str, Any]] = field(default_factory=list)
    _robots: dict[str, urllib.robotparser.RobotFileParser | None] = field(default_factory=dict)
    _last_request: dict[str, float] = field(default_factory=dict)
    _blocked_hosts: set[str] = field(default_factory=set)
    _deadline: float | None = None

    def _get(self, url: str) -> httpx.Response:
        h = host(url)
        if h in self._last_request:
            wait = self.delay_seconds - (self.clock() - self._last_request[h])
            if wait > 0:
                self.sleep(wait)
        try:
            return self.client.get(url, follow_redirects=False)
        finally:
            self._last_request[h] = self.clock()

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            parser: urllib.robotparser.RobotFileParser | None = urllib.robotparser.RobotFileParser()
            try:
                resp = self._get(base + "/robots.txt")
                if resp.status_code in (401, 403):
                    parser.disallow_all = True
                elif resp.status_code >= 400:
                    parser.allow_all = True
                else:
                    parser.parse(resp.text.splitlines())
            except httpx.HTTPError:
                parser = None   # robots.txt unreachable: do not read the site this run
            self._robots[base] = parser
        parser = self._robots[base]
        agent = str(self.client.headers.get("User-Agent", "*"))
        return parser is not None and parser.can_fetch(agent, url)

    def resolve(self, job: Job) -> Job:
        """Try once per job (cached for a week when unresolved). Sets apply_url when an employer link is found."""
        job.resolve_tried = True
        if job.apply_resolved:
            return job
        cached = self.cache.get(job.id)
        if cached:
            if cached["resolved"]:
                job.apply_url, job.apply_resolved = cached["apply_url"], True
            job.apply_detail = cached["detail"]
            return job
        url, detail = self._from_listing(job)
        if url:
            job.apply_url, job.apply_resolved = url, True
        job.apply_detail = detail
        if detail not in ("time budget spent",):
            row = {"id": job.id, "apply_url": url, "resolved": bool(url), "detail": detail, "checked_on": self.today}
            self.cache[job.id] = row
            self.new_rows.append(row)
        log.info("apply link for %s at %s: %s", job.title, job.company, detail)
        return job

    def _from_listing(self, job: Job) -> tuple[str, str]:
        if self._deadline is None:
            self._deadline = self.clock() + self.budget_seconds
        if self.clock() > self._deadline:
            return "", "time budget spent"
        listing = job.listing_url
        if host(listing) in self._blocked_hosts:
            return "", "listing page blocked earlier this run"
        try:
            if not self._allowed(listing):
                return "", "robots.txt does not allow reading the listing page"
            resp = self._get(listing)
            if resp.is_redirect:   # e.g. a board "go" link that points straight to the employer
                target = urljoin(listing, resp.headers.get("location", ""))
                if is_employer_link(target, listing):
                    return target, "board redirect to the employer"
                return "", "board redirect stays on the board or leads to a sign-up page"
            if resp.status_code != 200:
                if resp.status_code in (401, 403, 429):
                    self._blocked_hosts.add(host(listing))
                return "", f"listing page not readable (HTTP {resp.status_code})"
            return self._from_page(listing, resp.text)
        except httpx.HTTPError as exc:
            return "", f"listing page failed ({type(exc).__name__})"

    def _from_page(self, listing: str, html: str) -> tuple[str, str]:
        anchors = [(urljoin(listing, a.attributes.get("href") or ""), (a.text() or "").strip())
                   for a in LexborHTMLParser(html).css("a[href]")]
        for url, text in anchors:   # an outbound Apply link, or any ATS link
            if is_employer_link(url, listing) and (_APPLY_TEXT.search(text) or is_ats(url)):
                return url, "employer link on the listing page"
        for url, text in anchors:   # the board's own apply redirect, followed one hop without logging in
            if host(url) == host(listing) and (_APPLY_TEXT.search(text) or url.rstrip("/").endswith("/apply")) \
                    and not _GATED.search(urlsplit(url).path) and url.split("#")[0] != listing.split("#")[0]:
                if not self._allowed(url):
                    continue
                resp = self._get(url)
                target = urljoin(url, resp.headers.get("location", "")) if resp.is_redirect else ""
                if target and is_employer_link(target, listing):
                    return target, "board apply redirect to the employer"
        return "", "no employer link on the public listing page"


def load_cache(rows: list[dict[str, Any]], today: date, unresolved_days: int = 7) -> dict[str, dict[str, Any]]:
    """Latest row per job; unresolved results expire after a week so the page is read again."""
    cache: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row.get("resolved") and date.fromisoformat(row["checked_on"]) < today - timedelta(days=unresolved_days):
            continue
        cache[row["id"]] = row
    return cache
