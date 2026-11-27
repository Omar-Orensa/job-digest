"""Curated company boards on applicant tracking systems (M10): one source per board.

Greenhouse: GET boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true (public, no auth).
Ashby:      GET api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true (public, no auth).
Lever:      GET api.lever.co/v0/postings/{board}?mode=json (public, no auth; robots.txt allows all).
Workable:   GET www.workable.com/api/accounts/{board}?details=true, the public endpoint in Workable's help center
            (it redirects once to apply.workable.com/api/v1/widget/...; robots.txt allows /api/ on both hosts).
            One request per board per run. Job pages (/j/) and the cross-company search are never fetched.
A job listed here is open now, so these jobs skip the 30-day freshness cut (see pipeline.py); the PDF
still shows the real first-published date.
"""
from __future__ import annotations

import html
import re
from typing import Any

from jobdigest import filters, normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource

_ASHBY_TYPES = {"FullTime": "Full Time", "PartTime": "Part Time", "Intern": "Intern", "Contract": "Contract",
                "Temporary": "Temporary"}
_WORKPLACE = {"Remote": "remote", "Hybrid": "hybrid", "OnSite": "onsite"}
_LEVER_WORKPLACE = {"remote": "remote", "hybrid": "hybrid", "onsite": "onsite"}   # "unspecified" stays unknown
_HYBRID = re.compile(r"\bhybrid\b", re.IGNORECASE)
_ONSITE = re.compile(r"\b(on[\s-]?site|in[\s-]office|office[\s-]based|work(ing)? from (the|our) office)\b", re.IGNORECASE)
_REMOTE = re.compile(r"\bremote\b", re.IGNORECASE)


def workplace_from_text(location: str, description: str = "") -> str:
    """Workplace for boards without a structured field: words in the location field first. The description is
    read only when the location is in Egypt, so remote boards elsewhere behave as before (an on-site or hybrid
    job outside Egypt is rejected by the rules)."""
    for text in (location, description if filters.egypt_city(location) else ""):
        if _HYBRID.search(text):
            return "hybrid"
        if _ONSITE.search(text):
            return "onsite"
        if _REMOTE.search(text):
            return "remote"
    return ""


def _join_unique(parts: list[str]) -> str:
    seen: list[str] = []
    for part in (p.strip() for p in parts if p and p.strip()):
        if part.lower() not in {s.lower() for s in seen}:
            seen.append(part)
    return "; ".join(seen)


class BoardSource(BaseSource):
    """One company board. `board` is the ATS token, `company` the display name."""

    ats = ""
    _requests_per_ats: dict[str, int] = {}   # polite pacing is per ATS host, shared by all its boards

    def __init__(self, *args: Any, board: str, company: str, local: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.board, self.company = board, company
        self.local = local   # listed only under settings.yaml `local.boards` (its jobs get the local age cap)
        self.name = f"{self.ats.lower()}:{board}"
        self.label = f"{company} ({self.ats})"

    def board_json(self, params: dict[str, str]) -> Any:
        if BoardSource._requests_per_ats.get(self.ats):
            self.sleep(self.settings.delay_seconds)
        BoardSource._requests_per_ats[self.ats] = BoardSource._requests_per_ats.get(self.ats, 0) + 1
        self._requests = 0   # pacing is handled above, so the base class must not sleep again
        return self.get_json(self.settings.base_url.format(board=self.board), params)


class GreenhouseSource(BoardSource):
    ats = "Greenhouse"

    def parse_job(self, raw: dict[str, Any]) -> Job:
        offices = [o.get("name", "") for o in raw.get("offices") or []]
        location = _join_unique([(raw.get("location") or {}).get("name", ""), *offices])
        description = normalize.html_to_text(html.unescape(raw.get("content") or ""))
        return Job(
            source=self.label,
            source_job_id=str(raw["id"]),
            title=raw["title"].strip(),
            company=self.company,
            listing_url=raw["absolute_url"],
            apply_url=raw["absolute_url"],
            posted_at=normalize.parse_datetime(raw.get("first_published") or raw["updated_at"]),
            location_raw=location,
            tags=[d.get("name", "") for d in raw.get("departments") or [] if d.get("name")],
            description_text=description,
            direct_apply=True,
            workplace=workplace_from_text(location, description),
        )

    def fetch(self) -> list[Job]:
        data = self.board_json({"content": "true"})
        return self.parse_many(data.get("jobs") or [], self.parse_job)


class AshbySource(BoardSource):
    ats = "Ashby"

    def parse_job(self, raw: dict[str, Any]) -> Job | None:
        if raw.get("isListed") is False:
            return None
        country = ((raw.get("address") or {}).get("postalAddress") or {}).get("addressCountry", "")
        secondary = [s.get("location", "") for s in raw.get("secondaryLocations") or []]
        workplace = _WORKPLACE.get(raw.get("workplaceType") or "", "remote" if raw.get("isRemote") else "")
        compensation = (raw.get("compensation") or {}).get("compensationTierSummary") or ""
        return Job(
            source=self.label,
            source_job_id=str(raw["id"]),
            title=raw["title"].strip(),
            company=self.company,
            listing_url=raw["jobUrl"],
            apply_url=raw.get("applyUrl") or raw["jobUrl"],
            posted_at=normalize.parse_datetime(raw["publishedAt"]),
            location_raw=_join_unique([raw.get("location", ""), *secondary, country]),
            employment_type_raw=_ASHBY_TYPES.get(raw.get("employmentType") or "", raw.get("employmentType") or ""),
            salary_text=compensation,
            tags=[t for t in (raw.get("department"), raw.get("team")) if t],
            description_text=raw.get("descriptionPlain") or normalize.html_to_text(raw.get("descriptionHtml")),
            direct_apply=True,
            workplace=workplace,
        )

    def fetch(self) -> list[Job]:
        data = self.board_json({"includeCompensation": "true"})
        return self.parse_many(data.get("jobs") or [], self.parse_job)


class LeverSource(BoardSource):
    ats = "Lever"

    def parse_job(self, raw: dict[str, Any]) -> Job:
        cats = raw.get("categories") or {}
        location = _join_unique([cats.get("location", ""), *(cats.get("allLocations") or []), raw.get("country") or ""])
        lists = [f"{item.get('text', '')}\n{normalize.html_to_text(item.get('content', ''))}" for item in raw.get("lists") or []]
        description = "\n".join(p for p in (raw.get("descriptionPlain", ""), *lists, raw.get("additionalPlain", "")) if p)
        salary = raw.get("salaryRange") or {}
        period = (salary.get("interval") or "").replace("-salary", "").replace("-", " ")
        workplace = _LEVER_WORKPLACE.get(raw.get("workplaceType") or "") or workplace_from_text(location, description)
        return Job(
            source=self.label,
            source_job_id=str(raw["id"]),
            title=raw["text"].strip(),
            company=self.company,
            listing_url=raw["hostedUrl"],
            apply_url=raw.get("applyUrl") or raw["hostedUrl"],
            posted_at=normalize.parse_datetime(int(raw["createdAt"]) // 1000),   # milliseconds
            location_raw=location,
            employment_type_raw=cats.get("commitment", ""),
            salary_text=normalize.format_salary(salary.get("min"), salary.get("max"), salary.get("currency"), period),
            tags=[t for t in (cats.get("department"), cats.get("team")) if t],
            description_text=description,
            direct_apply=True,
            workplace=workplace,
        )

    def fetch(self) -> list[Job]:
        data = self.board_json({"mode": "json"})
        return self.parse_many(data if isinstance(data, list) else [], self.parse_job)


class WorkableSource(BoardSource):
    ats = "Workable"

    def parse_job(self, raw: dict[str, Any]) -> Job:
        places = [", ".join(p for p in (loc.get("city", ""), loc.get("country", "")) if p) for loc in raw.get("locations") or []]
        location = _join_unique([", ".join(p for p in (raw.get("city", ""), raw.get("country", "")) if p), *places])
        description = "\n".join(normalize.html_to_text(raw.get(k) or "") for k in ("description", "requirements", "benefits"))
        # Workable's only workplace signal is `telecommuting`: true for remote jobs. Otherwise the job is at an
        # office: hybrid when the title or posting says so, else on-site.
        if raw.get("telecommuting"):
            workplace = "remote"
        else:
            workplace = "hybrid" if _HYBRID.search(f"{raw['title']}\n{description}") else "onsite"
        return Job(
            source=self.label,
            source_job_id=str(raw["shortcode"]),
            title=raw["title"].strip(),
            company=self.company,
            listing_url=raw["url"],
            apply_url=raw.get("application_url") or raw["url"],
            posted_at=normalize.parse_datetime(raw.get("published_on") or raw["created_at"]),
            location_raw=location,
            employment_type_raw=raw.get("employment_type") or "",
            seniority_raw=raw.get("experience") or "",
            tags=[t for t in (raw.get("department"), raw.get("function")) if t],
            description_text=description,
            direct_apply=True,
            workplace=workplace,
        )

    def fetch(self) -> list[Job]:
        data = self.board_json({"details": "true"})
        return self.parse_many(data.get("jobs") or [], self.parse_job)
