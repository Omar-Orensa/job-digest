"""Working Nomads JSON feed (https://www.workingnomads.com/api/exposed_jobs/).

Undocumented public endpoint with no stated terms; robots.txt allows all. Polled once per run,
listings link back to Working Nomads.
"""
from __future__ import annotations

from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def parse_job(raw: dict[str, Any]) -> Job:
    tags = [t.strip() for t in (raw.get("tags") or "").split(",") if t.strip()]
    if raw.get("category_name"):
        tags.append(raw["category_name"])
    return Job(
        source="Working Nomads",
        source_job_id=raw["url"],
        title=raw["title"].strip(),
        company=(raw.get("company_name") or "").strip(),
        listing_url=raw["url"],
        apply_url=raw["url"],
        posted_at=normalize.parse_datetime(raw["pub_date"]),
        location_raw=(raw.get("location") or "").strip(),
        tags=tags,
        description_text=normalize.html_to_text(raw.get("description")),
        description_links=normalize.html_links(raw.get("description")),
    )


class WorkingNomadsSource(BaseSource):
    name = "workingnomads"
    label = "Working Nomads"

    def fetch(self) -> list[Job]:
        return self.parse_many(self.get_json(self.settings.base_url), parse_job)
