"""Duplicate handling: across sources within a run, and against jobs already sent or applied to."""
from __future__ import annotations

from collections import Counter
from typing import Any
from urllib.parse import urlsplit

from jobdigest import normalize
from jobdigest.models import Job


def _host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def preference(job: Job) -> tuple:
    """Higher is better: the employer's own ATS listing or another direct apply link, then richer data."""
    direct = job.direct_apply or job.apply_resolved or _host(job.apply_url) != _host(job.listing_url)
    return (direct, bool(job.salary_text), bool(job.location_raw), len(job.description_text))


def merge(jobs: list[Job]) -> tuple[list[Job], list[tuple[Job, Job]]]:
    """Collapse jobs sharing a url_key or content_key. Returns (kept, [(duplicate, kept_job)])."""
    kept: list[Job] = []
    by_key: dict[str, Job] = {}
    duplicates: list[tuple[Job, Job]] = []
    for job in sorted(jobs, key=preference, reverse=True):
        winner = by_key.get(job.url_key) or by_key.get(job.content_key)
        if winner is not None:
            duplicates.append((job, winner))
            continue
        kept.append(job)
        by_key[job.url_key] = by_key[job.content_key] = job
    return kept, duplicates


# Core titles made only of these words are generic ("software engineer", "full stack developer"): two such
# listings at one company may be different roles, so they only count as the same job if the text matches.
_GENERIC_ROLE_WORDS = {
    "software", "backend", "back", "end", "frontend", "front", "full", "stack", "fullstack", "web", "application",
    "applications", "systems", "engineer", "engineering", "developer", "development", "programmer",
    "junior", "jr", "senior", "sr", "staff", "principal", "lead", "i", "ii", "iii", "iv",
}
SAME_TEXT_THRESHOLD = 0.5   # share of 5-word phrases two descriptions must have in common


def is_generic_core(core: str) -> bool:
    return set(core.split()) <= _GENERIC_ROLE_WORDS


def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = normalize.norm_title(text).split()   # lowercased words, punctuation removed
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


BOILERPLATE_SHARE = 0.3          # a phrase in at least this share of a company's distinct roles is boilerplate
BOILERPLATE_MIN_ROLES = 3


def company_boilerplate(jobs: list[Job]) -> dict[str, frozenset]:
    """Per company, the 5-word phrases shared by many of its distinct roles (intro, benefits, legal text).

    Roles are counted once per core title, and a company with its own board is learned from the board only,
    so copies of one job on aggregators (or one role posted per country) do not turn that role's own text
    into "boilerplate".
    """
    with_board = {normalize.company_key(j.company) for j in jobs if j.direct_apply}
    roles: dict[str, dict[str, set]] = {}
    for job in jobs:
        company = normalize.company_key(job.company)
        if company in with_board and not job.direct_apply:
            continue
        per_core = roles.setdefault(company, {})
        per_core.setdefault(normalize.core_title(job.title), set()).update(_shingles(job.description_text))
    boilerplate: dict[str, frozenset] = {}
    for company, per_core in roles.items():
        if len(per_core) < BOILERPLATE_MIN_ROLES:
            boilerplate[company] = frozenset()
            continue
        counts = Counter(phrase for phrases in per_core.values() for phrase in phrases)
        cutoff = max(2, BOILERPLATE_SHARE * len(per_core))
        boilerplate[company] = frozenset(p for p, n in counts.items() if n >= cutoff)
    return boilerplate


def same_description(a: Job, b: Job, ignore: frozenset = frozenset()) -> bool:
    """True if the role-specific text matches: company boilerplate (`ignore`) is left out of the comparison."""
    sa, sb = _shingles(a.description_text) - ignore, _shingles(b.description_text) - ignore
    return bool(sa and sb) and len(sa & sb) / len(sa | sb) >= SAME_TEXT_THRESHOLD


def sibling_listings(jobs: list[Job], boilerplate: dict[str, frozenset] | None = None) -> dict[int, list[tuple[str, str]]]:
    """For each job (by id()), the (source, location) of other copies of the same job at the same company.

    Copies share the company and the core title, and either the core title is specific (not just generic
    role words) or the descriptions are clearly the same job. Used to merge location evidence across
    boards; includes exact duplicates that merge() dropped.
    """
    groups: dict[tuple[str, str], list[Job]] = {}
    for job in jobs:
        groups.setdefault((normalize.company_key(job.company), normalize.core_title(job.title)), []).append(job)
    siblings: dict[int, list[tuple[str, str]]] = {}
    boilerplate = boilerplate if boilerplate is not None else company_boilerplate(jobs)
    for (company, core), group in groups.items():
        generic, ignore = is_generic_core(core), boilerplate.get(company, frozenset())
        for job in group:
            siblings[id(job)] = [
                (other.source, other.location_raw) for other in group
                if other is not job and other.location_raw.strip() != job.location_raw.strip()
                and (not generic or same_description(job, other, ignore))
            ]
    return siblings


def on_company_board(job: Job, board_jobs: list[Job], ignore: frozenset = frozenset()) -> bool:
    """True if an aggregator listing matches one of the company's own board jobs (item 4).

    Match by core title (generic titles also need the same description), or by description alone.
    """
    core = normalize.core_title(job.title)
    for board_job in board_jobs:
        same_core = normalize.core_title(board_job.title) == core
        same_text = same_description(job, board_job, ignore)
        if (same_core and (not is_generic_core(core) or same_text)) or same_text:
            return True
    return False


def history_index(sent_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map url_key and content_key of every sent or applied job to its latest row."""
    index: dict[str, dict[str, Any]] = {}
    for row in sent_rows:
        for key in (row.get("url_key"), row.get("content_key")):
            if key:
                index[key] = row
    return index


def seen_before(job: Job, index: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    return index.get(job.url_key) or index.get(job.content_key)
