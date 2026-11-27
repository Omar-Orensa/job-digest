"""Arbeitnow job board API (https://www.arbeitnow.com/blog/job-board-api). On trial.

Terms (from the response): free public API, do not abuse, link back to the site.
The `remote=true` query parameter is not honored, so non-remote jobs are dropped here.
"""
from __future__ import annotations

from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def parse_job(raw: dict[str, Any]) -> Job | None:
    if raw.get("remote") is not True:
        return None
    return Job(
        source="Arbeitnow",
        source_job_id=raw["slug"],
        title=raw["title"].strip(),
        company=(raw.get("company_name") or "").strip(),
        listing_url=raw["url"],
        apply_url=raw["url"],
        posted_at=normalize.parse_datetime(raw["created_at"]),
        location_raw=(raw.get("location") or "").strip(),
        employment_type_raw=", ".join(raw.get("job_types") or []),
        tags=list(raw.get("tags") or []),
        description_text=normalize.html_to_text(raw.get("description")),
        description_links=normalize.html_links(raw.get("description")),
    )


class ArbeitnowSource(BaseSource):
    name = "arbeitnow"
    label = "Arbeitnow"

    def fetch(self) -> list[Job]:
        raws: list[dict] = []
        for query in self.settings.queries:
            raws.extend(self.get_json(self.settings.base_url, query).get("data") or [])
        return self.parse_many(raws, parse_job)
