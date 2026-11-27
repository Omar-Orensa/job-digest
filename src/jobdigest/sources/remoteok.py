"""Remote OK public API (https://remoteok.com/api).

Terms (first array element): link back to the Remote OK URL and mention Remote OK as a source.
"""
from __future__ import annotations

from typing import Any

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def parse_job(raw: dict[str, Any]) -> Job | None:
    if "position" not in raw:  # the legal notice element
        return None
    return Job(
        source="RemoteOK",
        source_job_id=str(raw["id"]),
        title=raw["position"].strip(),
        company=(raw.get("company") or "").strip(),
        listing_url=raw["url"],
        apply_url=raw.get("apply_url") or raw["url"],
        posted_at=normalize.parse_datetime(raw.get("epoch") or raw["date"]),
        location_raw=(raw.get("location") or "").strip(),
        salary_text=normalize.format_salary(raw.get("salary_min"), raw.get("salary_max"), "USD", "year"),
        tags=list(raw.get("tags") or []),
        description_text=normalize.html_to_text(raw.get("description")),
        description_links=normalize.html_links(raw.get("description")),
    )


class RemoteOKSource(BaseSource):
    name = "remoteok"
    label = "RemoteOK"

    def fetch(self) -> list[Job]:
        return self.parse_many(self.get_json(self.settings.base_url), parse_job)
