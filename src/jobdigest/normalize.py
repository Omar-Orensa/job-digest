"""Text, URL and key normalization shared by all sources."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from selectolax.lexbor import LexborHTMLParser

_TRACKING_PARAMS = {"ref", "source", "src", "gh_src", "lever-source", "lever-origin", "fbclid", "gclid"}
_LEGAL_SUFFIXES = r"\b(inc|llc|ltd|limited|gmbh|corp|corporation|co|plc|sa|bv|ab|srl|pty)\b\.?"
_LOCATION_SUFFIX = r"\s*[-|,]\s*(remote|worldwide|anywhere|emea|europe|usa?|us only|global)\b.*$"


_BLOCK_END = re.compile(r"</(p|div|li|h[1-6]|tr|ul|ol|section|article)\s*>|<br\s*/?>", re.IGNORECASE)


def no_em_dash(text: str) -> str:
    """Replace em dashes in model-written text with a comma: "systems\u2014your CV" -> "systems, your CV"."""
    return re.sub(r"\s*\u2014\s*", ", ", text)


def html_to_text(html: str | None) -> str:
    """Plain text with one line per block element; inline tags (<b>, <a>) stay on their line."""
    if not html:
        return ""
    tree = LexborHTMLParser(_BLOCK_END.sub(lambda m: m.group(0) + "\n", html))
    text = tree.body.text(separator="") if tree.body else tree.text(separator="")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def html_links(html: str | None) -> list[str]:
    """Absolute http(s) hrefs in an HTML fragment, in order, without duplicates."""
    if not html:
        return []
    hrefs = (a.attributes.get("href") or "" for a in LexborHTMLParser(html).css("a[href]"))
    return list(dict.fromkeys(h.strip() for h in hrefs if h.strip().lower().startswith(("http://", "https://"))))


def url_key(url: str) -> str:
    """Lowercase host without www, drop tracking params, fragment and trailing slash."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    path = parts.path.rstrip("/")
    return urlunsplit(("", host, path, urlencode(sorted(query)), "")).lstrip("/")


def _clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_company(company: str) -> str:
    return _clean(re.sub(_LEGAL_SUFFIXES, " ", company.lower()))


_WORK_MODE = re.compile(r"\b(remote|hybrid|on[\s-]?site|onsite|worldwide|global|anywhere|home[\s-]based|"
                        r"all genders?)\b|\b[mwfdhx]/[mwfdhx](/[mwfdhx])?\b", re.IGNORECASE)
_REGION_TOKENS = {"emea", "apac", "amer", "americas", "latam", "europe", "eu", "us", "usa", "uk", "mena", "na",
                  "north", "south", "america", "canada", "only", "and", "or", "timezones", "time", "zones", "tz"}


def _location_bracket(match: re.Match[str]) -> str:
    """Drop a bracket only if it is location-style: "(Remote)", "(EMEA)", "(m/w/d)", "(Remote - US)"."""
    inner = match.group(0)[1:-1]
    tokens = [t for t in re.split(r"[\s,/&|+\-]+", inner.lower()) if t]
    if _WORK_MODE.search(inner) or (tokens and all(t in _REGION_TOKENS for t in tokens)):
        return " "
    return match.group(0)   # keep meaningful qualifiers such as "(Back-End Leaning)"


def norm_title(title: str) -> str:
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", _location_bracket, title)
    title = re.sub(_LOCATION_SUFFIX, "", title, flags=re.IGNORECASE)
    return _clean(title)


# Extra company-name endings ignored when deciding whether two picks are "the same company".
_COMPANY_SUFFIXES = r"(\s+(talents?|group|holdings?|technologies|technology|labs?|hq))+$"


def company_key(company: str) -> str:
    """Company identity for the one-job-per-company rule: "Growe Talents" == "Growe", "Acme, Inc." == "Acme".

    Only trailing words are dropped, so "Talent Journey" stays "talent journey".
    """
    name = norm_company(company)
    return re.sub(_COMPANY_SUFFIXES, "", name) or name


def core_title(title: str) -> str:
    """The role without qualifiers, to spot likely duplicates across boards:
    "Full-Stack Engineer (Back-End Leaning)" and "Full-stack Engineer - Creative Agents" -> "full stack engineer".
    """
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title)
    title = re.split(r"\s[-\u2013\u2014|:]\s|,\s|\s/\s", title)[0]
    return _clean(title)


def content_key(company: str, title: str) -> str:
    return f"{norm_company(company)}|{norm_title(title)}"


def job_id(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def from_unix(value: int | str) -> datetime:
    return datetime.fromtimestamp(int(value), tz=timezone.utc)


def parse_datetime(value: int | str) -> datetime:
    """Unix seconds, ISO 8601 (with or without offset, 'Z' allowed) or RFC 822. Naive means UTC."""
    if isinstance(value, (int, float)) or str(value).strip().isdigit():
        return from_unix(value)
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        parsed = parsedate_to_datetime(text)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _amount(value: Any) -> str | None:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return f"{number:,}" if number > 0 else None


def format_salary(low: Any, high: Any, currency: str | None = "", period: str | None = "") -> str:
    low_s, high_s = _amount(low), _amount(high)
    if not low_s and not high_s:
        return ""
    amount = f"{low_s}-{high_s}" if low_s and high_s and low_s != high_s else (low_s or high_s)
    return f"{currency or ''} {amount}{' / ' + period if period else ''}".strip()


def strip_flags(text: str) -> str:
    """Remove emoji flags (regional indicator pairs) used by some feeds in country lists."""
    return re.sub(r"\s+", " ", re.sub(r"[\U0001F1E6-\U0001F1FF]", "", text)).strip()


_PER_YEAR = [(r"hour|hr\b|/h\b", 2080), (r"\bday|daily", 260), (r"week", 52), (r"month|\bmo\b", 12)]


def annual_usd_min(salary_text: str) -> float | None:
    """Lowest annual USD amount in a salary string, or None when it is not clearly USD or has no number."""
    text = salary_text.lower()
    if re.search(r"(ca|au|nz|hk|sg|a|c|s)\$", text) or not re.search(r"usd|\$", text):
        return None
    amounts = [float(n.replace(",", "")) * (1000 if k else 1)
               for n, k in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(k\b)?", text)]
    amounts = [a for a in amounts if a > 0]
    if not amounts:
        return None
    multiplier = next((m for pattern, m in _PER_YEAR if re.search(pattern, text)), 1)
    low = min(amounts) * multiplier
    return low if low >= 1000 else None   # a bare "20-30" with no period is not a salary we can read
