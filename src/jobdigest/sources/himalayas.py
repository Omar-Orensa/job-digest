"""Himalayas public search API (https://himalayas.app/api).

Terms: link back to the Himalayas URL and mention Himalayas as the source.
Max 20 jobs per request; the search endpoint pages with `page` (1-based).
"""
from __future__ import annotations

import logging
from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource

log = logging.getLogger(__name__)


def _timezones(offsets: list[float]) -> str:
    if not offsets:
        return ""
    lo, hi = min(offsets), max(offsets)
    if lo <= -11 and hi >= 14:
        return "any timezone"
    return f"UTC{lo:+g} to UTC{hi:+g}" if lo != hi else f"UTC{lo:+g}"


def parse_job(raw: dict[str, Any]) -> Job:
    restrictions = raw.get("locationRestrictions") or []
    url = raw.get("applicationLink") or raw["guid"]
    return Job(
        source="Himalayas",
        source_job_id=raw["guid"],
        title=raw["title"].strip(),
        company=(raw.get("companyName") or "").strip(),
        listing_url=raw["guid"],
        apply_url=url,
        posted_at=normalize.from_unix(raw["pubDate"]),
        location_raw=", ".join(restrictions) if restrictions else "Worldwide (no country restriction listed)",
        timezone_raw=_timezones(raw.get("timezoneRestrictions") or []),
        employment_type_raw=raw.get("employmentType") or "",
        seniority_raw=", ".join(raw.get("seniority") or []),
        salary_text=normalize.format_salary(
            raw.get("minSalary"), raw.get("maxSalary"), raw.get("currency"), raw.get("salaryPeriod")
        ),
        tags=list(raw.get("categories") or []),
        description_text=normalize.html_to_text(raw.get("description")),
        description_links=normalize.html_links(raw.get("description")),
    )


class HimalayasSource(BaseSource):
    name = "himalayas"
    label = "Himalayas"

    def fetch(self) -> list[Job]:
        by_guid: dict[str, Job] = {}
        for query in self.settings.queries:
            for page in range(1, self.settings.max_pages + 1):
                data = self.get_json(self.settings.base_url, {**query, "page": page})
                raw_jobs = data.get("jobs") or []
                fresh = [j for j in self.parse_many(raw_jobs, parse_job) if j.posted_at >= self.cutoff]
                for job in fresh:
                    by_guid.setdefault(job.source_job_id, job)
                # Results are roughly newest-first: stop once a whole page is stale or short.
                if len(raw_jobs) < int(data.get("limit") or 20) or not fresh:
                    break
            log.info("himalayas: query %s done, %d unique jobs so far", query, len(by_guid))
        return list(by_guid.values())
