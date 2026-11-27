"""We Work Remotely public RSS feeds (https://weworkremotely.com/remote-job-rss-feed).

Terms: anyone can use the feed; attribute the links back to We Work Remotely.
Item titles are "Company: Title". `country` (when present) is the real allowed-country list;
`region` alone is often "Anywhere in the World" even for restricted roles.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from jobdigest import normalize
from jobdigest.models import Job
from jobdigest.sources.base import BaseSource


def _text(item: ET.Element, tag: str) -> str:
    return (item.findtext(tag) or "").strip()


def parse_item(item: ET.Element) -> Job:
    company, _, title = _text(item, "title").partition(": ")
    if not title:  # no "Company: " prefix
        company, title = "", company
    link = _text(item, "link") or _text(item, "guid")
    country = normalize.strip_flags(_text(item, "country"))
    country = re.sub(r"\s*,?\s*\band\s+", ", ", country)  # "A, B, and C" -> "A, B, C"
    skills = _text(item, "skills")
    return Job(
        source="We Work Remotely",
        source_job_id=_text(item, "guid") or link,
        title=title.strip(),
        company=company.strip(),
        listing_url=link,
        apply_url=link,
        posted_at=normalize.parse_datetime(_text(item, "pubDate")),
        location_raw=country or _text(item, "region"),
        employment_type_raw=_text(item, "type"),
        tags=[s.strip() for s in re.split(r",|\band\b", skills) if s.strip()] + [_text(item, "category")],
        description_text=normalize.html_to_text(_text(item, "description")),
        description_links=normalize.html_links(_text(item, "description")),
    )


class WeWorkRemotelySource(BaseSource):
    name = "weworkremotely"
    label = "We Work Remotely"

    def fetch(self) -> list[Job]:
        items: list[ET.Element] = []
        for url in self.settings.urls:
            items.extend(ET.fromstring(self.get_text(url)).iter("item"))
        return self.parse_many(items, parse_item)
