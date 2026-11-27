"""Render the digest PDF from a Jinja2 HTML template with WeasyPrint."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from jinja2 import Environment, PackageLoader, select_autoescape

from jobdigest import normalize
from jobdigest.filters import ATS_LONG_OPEN_DAYS
from jobdigest.models import Candidate
from jobdigest.select import LOCAL

_BUCKET_LABELS = {"ai": "AI / ML", "backend": "Backend"}
_WORKPLACE = {"onsite": "on-site", "hybrid": "hybrid"}   # shown in the Type row (remote jobs show none)
LOCAL_SECTION = "In Egypt"
_ELIGIBILITY = {
    "egypt_explicit": "Open to Egypt",
    "region_includes_egypt": "Open to a region that includes Egypt",
    "worldwide": "Open worldwide",
    "timezone_only_compatible": "Timezone overlap only, residency unclear",
    "unclear": "Eligibility unclear",
}


# A quote naming a region must not sit next to an "Open worldwide" label (item 3).
_REGION_WORDS = re.compile(
    r"\b(emea|europe(an)?|middle east|africa|apac|asia|americas|latam|north america|south america|mena|"
    r"us|usa|uk|eu|united states|united kingdom|canada|india|egypt)\b", re.IGNORECASE)


def _calendar_days(posted_at: datetime, digest_date: date, tz: str) -> int:
    return max((digest_date - posted_at.astimezone(ZoneInfo(tz)).date()).days, 0)


def posted_age(posted_at: datetime, digest_date: date, tz: str) -> str:
    """Calendar-day age in the digest's timezone: "today", "yesterday" or "N days ago"."""
    days = _calendar_days(posted_at, digest_date, tz)
    return "today" if days == 0 else "yesterday" if days == 1 else f"{days} days ago"


def short_location(location: str, keep: int = 3) -> str:
    """At most `keep` places from a long "A; B; C; D" list, then "and N more"."""
    parts = [x.strip() for x in location.split(";") if x.strip()]
    if len(parts) <= keep:
        return location
    return "; ".join(parts[:keep]) + f" and {len(parts) - keep} more"


def render_html(
    picked: dict[str, list[Candidate]], quotas: dict[str, int], digest_date: date, now: datetime,
    tz: str = "Africa/Cairo",
) -> str:
    """Sections follow each job's real category; a job filling the other category's slot says so in its label.
    With the local section on (picked has a "local" key), an "In Egypt" section comes first."""
    env = Environment(loader=PackageLoader("jobdigest", "templates"), autoescape=select_autoescape(["html", "j2"]))
    env.filters["no_em_dash"] = normalize.no_em_dash   # model-written text only; titles and quotes stay verbatim
    all_picks = [c for bucket in quotas for c in picked.get(bucket, [])]
    local_on = LOCAL in picked
    groups = [(LOCAL_SECTION, picked[LOCAL], "No new roles in Egypt today.")] if local_on else []
    if local_on and not all_picks:
        groups.append(("Remote", [], "No remote picks today."))
    else:
        for category in quotas:
            # Jobs in their own category's slots first, then those filling the other category's slots (L5).
            items = sorted((c for c in all_picks if c.category == category), key=lambda c: c.relax_level == 5)
            label = _BUCKET_LABELS.get(category, category)
            lent = not items and bool(picked.get(category))   # its slots went to the other category
            empty = f"No matching {label} jobs today." + (
                " Its slots went to jobs from the other category, labeled below." if lent else "")
            groups.append((label, items, empty))
    sections, number = [], 0
    for label, items, empty in groups:
        sections.append({
            "label": label,
            "count": len(items),
            "empty": empty,
            "items": [{
                "n": (number := number + 1), "cand": c, "job": c.job,
                "age": posted_age(c.job.posted_at, digest_date, tz), "location": short_location(c.job.location_raw),
                "watch_out": c.assessment.red_flags[:2] if c.assessment else [],
                # informational only, never a relaxation:
                "long_open": c.job.direct_apply and _calendar_days(c.job.posted_at, digest_date, tz) > ATS_LONG_OPEN_DAYS,
                "show_eligibility": not (c.eligibility == "worldwide" and _REGION_WORDS.search(c.eligibility_quote)),
                # Local picks: "Cairo, Egypt (on-site)" in the Location row, "(In Egypt, Backend)" in the contents.
                "local": label == LOCAL_SECTION,
                "marker": f"{label}, {_BUCKET_LABELS.get(c.category, c.category)}" if label == LOCAL_SECTION else label,
            } for c in items],
        })
    css = (Path(__file__).parent / "templates" / "digest.css").read_text(encoding="utf-8")
    return env.get_template("digest.html.j2").render(
        sections=sections,
        total=len(all_picks) + len(picked.get(LOCAL, [])),
        local_on=local_on,
        workplace=_WORKPLACE,
        target=sum(quotas.values()),
        digest_date=digest_date.isoformat(),
        eligibility=_ELIGIBILITY,
        css=css,
    )


def write_pdf(html: str, path: Path) -> Path:
    from weasyprint import HTML  # imported lazily: needs Pango system libraries

    path.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html).write_pdf(path)
    return path
