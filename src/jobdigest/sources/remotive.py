"""Remotive public API (https://github.com/remotive-com/remote-jobs-api).

Terms: link back to the Remotive URL and mention Remotive as the source. Max ~4 calls/day,
more than 2 per minute is blocked. Listings appear with a 24h delay.
"""
from __future__ import annotations

from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def parse_job(raw: dict[str, Any]) -> Job:
    return Job(
        source="Remotive",
        source_job_id=str(raw["id"]),
        title=raw["title"].strip(),
        company=(raw.get("company_name") or "").strip(),
        listing_url=raw["url"],
        apply_url=raw["url"],
        posted_at=normalize.parse_datetime(raw["publication_date"]),
        location_raw=(raw.get("candidate_required_location") or "").strip(),
        employment_type_raw=(raw.get("job_type") or "").replace("_", " "),
        salary_text=(raw.get("salary") or "").strip(),
        tags=list(raw.get("tags") or []),
        description_text=normalize.html_to_text(raw.get("description")),
        description_links=normalize.html_links(raw.get("description")),
    )


class RemotiveSource(BaseSource):
    name = "remotive"
    label = "Remotive"

    def fetch(self) -> list[Job]:
        raws: list[dict] = []
        for query in self.settings.queries:
            raws.extend(self.get_json(self.settings.base_url, query).get("jobs") or [])
        return self.parse_many(raws, parse_job)
