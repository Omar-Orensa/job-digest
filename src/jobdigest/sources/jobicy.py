"""Jobicy public API v2 (https://jobicy.com/jobs-rss-feed).

Terms: keep Jobicy as the source and the canonical Jobicy URL. Poll at most once per hour.
"""
from __future__ import annotations

from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def _join(value: Any) -> str:
    return ", ".join(value) if isinstance(value, list) else (value or "")


def parse_job(raw: dict[str, Any]) -> Job:
    return Job(
        source="Jobicy",
        source_job_id=str(raw["id"]),
        title=raw["jobTitle"].strip(),
        company=(raw.get("companyName") or "").strip(),
        listing_url=raw["url"],
        apply_url=raw["url"],
        posted_at=normalize.parse_datetime(raw["pubDate"]),
        location_raw=_join(raw.get("jobGeo")).strip(),
        employment_type_raw=_join(raw.get("jobType")),
        seniority_raw=_join(raw.get("jobLevel")),
        salary_text=normalize.format_salary(
            raw.get("salaryMin"), raw.get("salaryMax"), raw.get("salaryCurrency"), raw.get("salaryPeriod")
        ),
        tags=list(raw.get("jobIndustry") or []),
        description_text=normalize.html_to_text(raw.get("jobDescription")),
        description_links=normalize.html_links(raw.get("jobDescription")),
    )


class JobicySource(BaseSource):
    name = "jobicy"
    label = "Jobicy"

    def fetch(self) -> list[Job]:
        raws: list[dict] = []
        for query in self.settings.queries:
            raws.extend(self.get_json(self.settings.base_url, query).get("jobs") or [])
        return self.parse_many(raws, parse_job)
