"""Deterministic rule stage (free, runs before any LLM call).

Category and seniority rules read only the title and the tags, after removing the company name
from both, so a company called "Acme AI" or "Lead Bank" never decides a bucket.
Description text is used only for years of experience, unpaid roles and location red flags.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from jobdigest import normalize
from jobdigest.config import CompanyCooldown
from jobdigest.models import Candidate, Job

REJECT_MIN_YEARS = 3    # asks for 3+ years: never shown
STRETCH_MIN_YEARS = 2   # asks for 2 years: shown, labeled as a stretch


_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten".split())}
_YEARS = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:\+|plus)?\s*"
    r"(?:(?:-|\u2013|to)\s*(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s*)?\+?\s*"
    r"(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXPERIENCE_CONTEXT = re.compile(r"experience|\bexp\b|professional|industry|hands[\s-]on|track record", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n")


class Rules:
    def __init__(self, keywords: dict[str, Any], high_salary_usd: int | None = None):
        def compile_all(items: list[str]) -> list[re.Pattern[str]]:
            return [re.compile(p, re.IGNORECASE) for p in items]

        def one(pattern: str | None) -> re.Pattern[str]:
            return re.compile(pattern or r"(?!)", re.IGNORECASE)

        self.exclude_title = compile_all(keywords.get("exclude_title", []))
        self.senior_title = compile_all(keywords.get("senior_title", []))
        self.stretch_title = compile_all(keywords.get("stretch_title", []))
        self.junior_title = compile_all(keywords.get("junior_title", []))
        self.ai_title_strong = compile_all(keywords.get("ai_title_strong", []))
        self.ai_title_weak = one(keywords.get("ai_title_weak"))
        self.role_word = one(keywords.get("role_word"))
        self.backend_title = compile_all(keywords.get("backend_title", []))
        self.generic_swe_title = compile_all(keywords.get("generic_swe_title", []))
        self.research_title = compile_all(keywords.get("research_title", []))
        self.language_title = compile_all(keywords.get("language_title", []))
        self.data_scientist = one(keywords.get("data_scientist_title"))
        self.ai_ml_marker = one(keywords.get("ai_ml_marker"))
        self.timezone_restriction = compile_all(keywords.get("timezone_restriction", []))
        self.blocked_companies = {normalize.norm_company(c) for c in keywords.get("blocked_companies", [])}
        self.high_salary_usd = high_salary_usd
        self.exclude_employment = {e.lower() for e in keywords.get("exclude_employment", [])}
        self.senior_levels = {e.lower() for e in keywords.get("senior_levels", [])}
        self.mid_levels = {e.lower() for e in keywords.get("mid_levels", [])}
        self.unpaid = one(keywords.get("unpaid_description"))
        location = keywords.get("location", {})
        self.loc_worldwide = compile_all(location.get("worldwide", []))
        self.loc_egypt = compile_all(location.get("includes_egypt", []))
        self.loc_unknown = one(location.get("unknown"))
        self.title_region = compile_all(location.get("title_region", []))
        self.restricting_words = one(location.get("restricting_words"))
        self.loc_red_flags = compile_all(keywords.get("location_red_flags", []))
        self.skills = [
            (s, re.compile(rf"(?<![\w-]){re.escape(s)}(?![\w-])", re.IGNORECASE)) for s in keywords.get("skills", [])
        ]


def _any(patterns: list[re.Pattern[str]], text: str) -> re.Match[str] | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match
    return None


def strip_company(text: str, company: str) -> str:
    """Remove the company name (as written, and without legal suffixes) from text."""
    for name in {company.strip(), normalize.norm_company(company)}:
        if len(name) >= 2:
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _is_ai(rules: Rules, text: str) -> bool:
    return bool(_any(rules.ai_title_strong, text) or (rules.ai_title_weak.search(text) and rules.role_word.search(text)))


def title_category(rules: Rules, title: str, tags: list[str], data_scientist_ai: bool = False) -> tuple[str | None, str]:
    """Return (bucket, reason) from the company-stripped title and tags. Bucket is "ai", "backend" or None.

    A None bucket with a reason ending "(bucket from LLM)" means the LLM decides, under the daily cap.
    """
    if data_scientist_ai:
        return None, "data scientist title with AI/ML (bucket from LLM)"
    if _any(rules.research_title, title):
        return None, "research title (bucket from LLM)"
    if _is_ai(rules, title):
        return "ai", "AI title"
    if _any(rules.backend_title, title):
        return "backend", "backend title"
    if _any(rules.language_title, title):
        return None, "language title (bucket from LLM)"
    if _any(rules.generic_swe_title, title):
        ai_tags = [t for t in tags if _is_ai(rules, t)]
        backend_tags = [t for t in tags if _any(rules.backend_title, t)]
        if ai_tags and not backend_tags:
            return "ai", f"generic SWE title, AI tag '{ai_tags[0]}'"
        if backend_tags and not ai_tags:
            return "backend", f"generic SWE title, backend tag '{backend_tags[0]}'"
        if ai_tags and backend_tags:
            return None, "generic SWE title, both AI and backend tags (bucket from LLM)"
        return None, "generic SWE title, no AI/backend tag (bucket from LLM)"
    return None, "title is not an AI or backend role"


_REQUIREMENT_BEFORE = re.compile(r"(at least|minimum(?: of)?|min\.?|no less than)\s*$", re.IGNORECASE)
_SKILL_AFTER = re.compile(r"\s*(of|in|with|as|building|developing|doing|working|writing|using|designing|shipping)\b",
                          re.IGNORECASE)
# "N years" that describes the company or a benefit, not the candidate: "founded 10 years ago",
# "10 years of history", "a sabbatical after four years of service".
_HISTORY_AFTER = re.compile(
    r"^\s*(ago|old|of (history|growth|operations?|operating|existence|innovation|success|serving|trust|"
    r"service|tenure|employment|vesting)|in business|anniversary|vesting|cliff)\b", re.IGNORECASE)
_HISTORY_BEFORE = re.compile(r"\b(founded|for over|for the (past|last)|over the (past|last)|since|we('ve| have)|"
                             r"celebrat\w*|after|every|vest\w*(\s+over)?)\s*$", re.IGNORECASE)


def years_required(description: str) -> int | None:
    return years_required_with_phrase(description)[0]


def years_required_with_phrase(description: str) -> tuple[int | None, str]:
    """(years, the phrase that set it). Largest lower bound of 'N years' that states a requirement, or None.

    A mention counts when its sentence is about experience, or when the phrasing itself is a requirement:
    "N+ years", a range such as "2-4 years", "at least N years", or "N years of/in/with <skill>".
    Company history ("founded 10 years ago", "over 10 years of history") never counts.
    The largest (not the smallest) is used so "5+ years of Python, 1 year of AWS" counts as 5.
    """
    found: list[tuple[int, str]] = []
    for sentence in _SENTENCE_SPLIT.split(description):
        about_experience = bool(_EXPERIENCE_CONTEXT.search(sentence))
        for match in _YEARS.finditer(sentence):
            before, after, text = sentence[max(match.start() - 30, 0):match.start()], sentence[match.end():], match.group(0)
            if _HISTORY_AFTER.search(after) or _HISTORY_BEFORE.search(before):
                continue
            explicit = ("+" in text or "plus" in text.lower() or re.search(r"\d\s*(-|\u2013|to)\s*\d", text)
                        or _REQUIREMENT_BEFORE.search(before) or _SKILL_AFTER.match(after))
            if not (about_experience or explicit):
                continue
            raw = match.group(1).lower()
            value = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
            if value <= 15:
                phrase = " ".join((text + sentence[match.end():match.end() + 60]).split()[:8])
                found.append((value, phrase))
    return max(found, key=lambda f: f[0]) if found else (None, "")


def _snippet(text: str, match: re.Match[str], width: int = 60) -> str:
    start, end = max(match.start() - width, 0), min(match.end() + width, len(text))
    return " ".join(text[start:end].split())


_CAIRO_OFFSETS = (2, 3)   # UTC+2, and UTC+3 in summer
_SIGN = r"([+\-\u2212\u2013])"
_TZ_RANGE = re.compile(
    rf"\b(?:utc|gmt)\s*{_SIGN}\s*(\d{{1,2}})(?::\d\d)?\s*(?:to|-|\u2013|\u2212|until|through|and)\s*"
    rf"(?:utc|gmt)?\s*{_SIGN}\s*(\d{{1,2}})", re.IGNORECASE)
_TZ_SINGLE = re.compile(rf"\b(?:utc|gmt)\s*{_SIGN}\s*(\d{{1,2}})", re.IGNORECASE)
_CET_PLUS_MINUS = re.compile(r"\bcet\b\s*\(?\s*(?:\+/-|\+-|\u00b1)\s*(\d)", re.IGNORECASE)


def _offset(sign: str, value: str) -> int:
    return -int(value) if sign in "-\u2212\u2013" else int(value)


def timezone_check(rules: Rules, text: str, strict: bool = False) -> tuple[str, str] | None:
    """("fits" | "excludes", evidence) when the text restricts timezones, else None.

    Ranges such as "UTC-1 to UTC+3" or "CET +/- 3 hours" are checked against Cairo. European timezone
    phrases fit. A single offset far from Cairo only excludes when `strict` (the location field itself).
    """
    m = _any(rules.timezone_restriction, text)
    if not m:
        return None
    for r in _TZ_RANGE.finditer(text):
        lo, hi = sorted((_offset(r.group(1), r.group(2)), _offset(r.group(3), r.group(4))))
        verdict = "fits" if any(lo <= c <= hi for c in _CAIRO_OFFSETS) else "excludes"
        return verdict, r.group(0)
    if c := _CET_PLUS_MINUS.search(text):
        return ("fits" if 1 + int(c.group(1)) + 1 >= 3 else "excludes"), c.group(0)   # CET is UTC+1, +2 in summer
    singles = [(_offset(x.group(1), x.group(2)), x.group(0)) for x in _TZ_SINGLE.finditer(text)]
    if singles and not re.search(r"europe|\b(cet|cest|eet|eest)\b", text, re.IGNORECASE):
        near = [ev for off, ev in singles if 1 <= off <= 4]
        if near:
            return "fits", near[0]
        return ("excludes", singles[0][1]) if strict else None
    return "fits", m.group(0)


# Places in Egypt, with the city shown in the "Local" label. Districts and satellite cities map to their
# governorate. "EG" (Lever's country code) counts only in capitals; a bare "Alexandria" (also a US city) counts
# only next to "Egypt" or "EG", which match on their own anyway.
_EGYPT_CITIES = {
    "cairo": "Cairo", "new cairo": "Cairo", "maadi": "Cairo", "nasr city": "Cairo", "heliopolis": "Cairo",
    "zamalek": "Cairo", "kattameya": "Cairo", "katameya": "Cairo", "fifth settlement": "Cairo",
    "5th settlement": "Cairo", "el nozha": "Cairo", "obour": "Cairo", "new administrative capital": "Cairo",
    "giza": "Giza", "dokki": "Giza", "mohandeseen": "Giza", "mohandessin": "Giza", "sheikh zayed": "Giza",
    "6th of october": "Giza", "sixth of october": "Giza", "smart village": "Giza",
}
_EGYPT_TOKEN = r"(?:egypt\b|(?-i:EG\b))"
EGYPT_PLACES = re.compile(
    r"\b(?:egypt|" + "|".join(sorted(map(re.escape, _EGYPT_CITIES), key=len, reverse=True)) + r")\b"
    rf"|\balexandria\b(?=[\s,;]*{_EGYPT_TOKEN})|(?-i:\bEG\b)", re.IGNORECASE)
_CITY = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _EGYPT_CITIES), key=len, reverse=True)) + r")\b"
    rf"|\b(alexandria)\b(?=[\s,;]*{_EGYPT_TOKEN})", re.IGNORECASE)


def egypt_city(text: str) -> str | None:
    """"Cairo", "Giza" or "Alexandria" for a location in Egypt ("Egypt" when no city is named), else None."""
    if not EGYPT_PLACES.search(text):
        return None
    m = _CITY.search(text)
    if not m:
        return "Egypt"
    return "Alexandria" if m.group(2) else _EGYPT_CITIES[m.group(1).lower()]


def is_local(job: Job) -> bool:
    """On-site or hybrid in Egypt: the "In Egypt" section (when enabled). Remote jobs are never local."""
    return job.workplace in ("onsite", "hybrid") and egypt_city(job.location_raw) is not None


def classify_location_text(rules: Rules, text: str) -> tuple[str, str]:
    """Class of a location string alone: worldwide | includes_egypt | timezone | unknown | excludes_egypt."""
    text = text.strip()
    if m := _any(rules.loc_worldwide, text):
        return "worldwide", m.group(0)
    if m := (_any(rules.loc_egypt, text) or EGYPT_PLACES.search(text)):
        return "includes_egypt", m.group(0)
    if rules.loc_unknown.fullmatch(text):
        return "unknown", text or "no location given"
    if _any(rules.timezone_restriction, text):
        return "timezone", text
    return "excludes_egypt", text


TITLE_REGION = "title names "   # evidence prefix of a location class taken from the title (select.py)


def classify_location(rules: Rules, job: Job) -> tuple[str, str]:
    """Return (location_class, evidence): worldwide | includes_egypt | timezone_fit | unknown | excludes_egypt.

    A region in the title (EMEA, MENA, Middle East, Africa) makes it includes_egypt when the location field is
    only places, bare "Remote" or a timezone; restricting words in the field ("France only"), a timezone that
    misses Cairo or a red flag in the description still exclude."""
    location_class, evidence = classify_location_text(rules, job.location_raw)
    if location_class == "includes_egypt":
        return location_class, evidence
    region = None
    if location_class != "worldwide" and not rules.restricting_words.search(job.location_raw):
        region = _any(rules.title_region, strip_company(job.title, job.company))
    if location_class == "excludes_egypt" and not region:
        return location_class, evidence          # an explicit place list wins over description text
    tz = timezone_check(rules, job.location_raw, strict=True) if location_class == "timezone" else None
    tz = tz or timezone_check(rules, f"{job.title}\n{job.description_text}")
    if tz and tz[0] == "excludes":
        return "excludes_egypt", f"timezone {tz[1]} does not cover Cairo"
    if region:
        location_class, evidence = "includes_egypt", f"{TITLE_REGION}{region.group(0)}"
    elif tz:
        location_class, evidence = "timezone_fit", tz[1]
    elif location_class == "timezone":
        location_class = "unknown"
    if m := _any(rules.loc_red_flags, job.description_text):
        return "excludes_egypt", _snippet(job.description_text, m)
    return location_class, evidence


ATS_OPEN_DAYS = 90         # a job still on the employer's own board is "fresh" for this long, then mildly penalized
ATS_LONG_OPEN_DAYS = 365   # beyond this: informational "Long-open posting" tag and a small extra penalty


def freshness_points(job: Job, now: datetime) -> int:
    days = (now - job.posted_at).days
    if job.direct_apply:
        return 3 if days <= ATS_OPEN_DAYS else 2 if days <= ATS_LONG_OPEN_DAYS else 1
    return 3 if days <= 3 else 2 if days <= 7 else 1 if days <= 14 else 0


def cooldown_until(cooldowns: list[CompanyCooldown], company: str, today: date) -> date | None:
    """The end date of the company's active cooldown, or None. A cooldown is active through its `until` date
    and matches by company key: equal, or starting with the cooldown name as whole words, so "Canonical"
    also catches "Canonical Ltd" and "Canonical Ubuntu" (not "Canonicalize")."""
    key = normalize.company_key(company)
    for c in cooldowns:
        name = normalize.company_key(c.company)
        if name and today <= c.until and (key == name or key.startswith(name + " ")):
            return c.until
    return None


def _reject(cand: Candidate, reason: str) -> Candidate:
    cand.rejected = True
    cand.reasons.append(reason)
    return cand


def evaluate(rules: Rules, job: Job, now: datetime, other_listings: list[tuple[str, str]] = ()) -> Candidate:
    """`other_listings`: (source, location) of other copies of the same job (same company, same core title)."""
    cand = Candidate(job=job)
    title = strip_company(job.title, job.company)
    tags = [strip_company(t.replace("-", " "), job.company) for t in job.tags]
    data_scientist_ai = bool(rules.data_scientist.search(title)) and bool(
        rules.ai_ml_marker.search(title) or any(rules.ai_ml_marker.search(t) for t in tags))

    if normalize.norm_company(job.company) in rules.blocked_companies:
        return _reject(cand, f"blocked company '{job.company}'")
    exclusion_text = rules.data_scientist.sub(" ", title) if data_scientist_ai else title
    if match := _any(rules.exclude_title, exclusion_text):
        return _reject(cand, f"excluded title word '{match.group(0)}'")
    if match := _any(rules.senior_title, title):
        return _reject(cand, f"senior title word '{match.group(0)}'")
    levels = [lv.strip().lower() for lv in job.seniority_raw.split(",") if lv.strip() and lv.strip().lower() != "any"]
    # The board's seniority field is a weak signal (item 9: wrong or unsupported for 5 of 13 Jobicy rows
    # checked on 2026-10-09). It no longer rejects; it lowers the rule score and the LLM judges seniority.
    senior_field = bool(levels) and all(lv in rules.senior_levels for lv in levels)
    types = [re.sub(r"[\s_-]", "", t.lower()) for t in job.employment_type_raw.split(",") if t.strip()]
    if types and all(t in rules.exclude_employment for t in types):
        return _reject(cand, f"employment type '{job.employment_type_raw}'")

    category, why = title_category(rules, title, tags, data_scientist_ai)
    cand.reasons.append(why)
    if category is None and not why.endswith("(bucket from LLM)"):
        cand.rejected = True
        return cand
    cand.category = category
    cand.generic_swe = category is None   # generic SWE or research title: still checked below, the LLM picks the bucket
    salary = normalize.annual_usd_min(job.salary_text)
    if rules.high_salary_usd and salary and salary > rules.high_salary_usd:
        return _reject(cand, f"senior (salary): pays at least USD {salary:,.0f} a year")

    if match := rules.unpaid.search(job.description_text):
        return _reject(cand, f"unpaid: '{_snippet(job.description_text, match, 40)}'")
    cand.min_years, years_phrase = years_required_with_phrase(job.description_text)
    if cand.min_years is not None and cand.min_years >= REJECT_MIN_YEARS:
        return _reject(cand, f"asks for {cand.min_years}+ years of experience: '{years_phrase}'")
    cand.location_class, cand.location_evidence = classify_location(rules, job)
    if cand.location_class == "excludes_egypt":
        return _reject(cand, f"location excludes Egypt: '{cand.location_evidence}'")
    for source, location in other_listings:   # an explicit country list on any copy of the job wins
        if location.strip() and classify_location_text(rules, location)[0] == "excludes_egypt":
            return _reject(cand, f"another listing of this job ({source}) restricts location: '{location.strip()}'")
    in_egypt = egypt_city(job.location_raw) is not None
    if job.workplace in ("onsite", "hybrid") and not in_egypt:
        return _reject(cand, f"{job.workplace} role outside Egypt: '{job.location_raw}'")
    cand.local = is_local(job)   # used only when the local section is enabled (settings.yaml `local`)

    cand.junior_marker = bool(_any(rules.junior_title, title))
    cand.stretch_title = bool(_any(rules.stretch_title, title)) or bool(   # a mid-level field, not a senior one
        levels and all(lv in rules.senior_levels | rules.mid_levels for lv in levels)
        and any(lv in rules.mid_levels for lv in levels))
    cand.stretch = cand.stretch_title or cand.min_years == STRETCH_MIN_YEARS

    text = f"{job.title}\n{job.description_text}"
    cand.matched_skills = [name for name, pattern in rules.skills if pattern.search(text)]
    if senior_field:
        cand.reasons.append(f"seniority field '{job.seniority_raw}' (weak signal, LLM decides)")
    cand.rule_score = (
        2 * cand.junior_marker
        - 2 * senior_field
        + freshness_points(job, now)
        + min(len(cand.matched_skills), 5)
        + 2 * (cand.location_class in ("worldwide", "includes_egypt"))
        - 2 * cand.stretch
    )
    return cand
