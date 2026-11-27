"""Final score and the fallback ladder (plan sections 4.3 and 4.4).

L0 strict   category match, intern/entry/junior and <= 1 year asked, eligibility verified
            (Egypt, a region including Egypt, or worldwide), posted <= 14 days, fit >= 60
L1          + posted <= 30 days                                 label "Older posting (N days)"
L2          + fit >= 45                                         label "Lower match"
L3          + asks ~2 years, or II / mid with <= 2 years        label "Stretch: asks ~2 yrs"
                                                                (or "Stretch: mid level", only with
                                                                allow_mid_stretch; off, mid is rejected)
L4          + eligibility timezone-only or unclear, no exclusion evidence (includes an aggregator's
              "worldwide" or "anywhere" that the company's own board does not confirm)
                                                                label "Timezone fits, residency unverified"
                                                                or "Eligibility unverified"
L5          empty slots filled from the other bucket's best remaining L0-L4 jobs
                                                                label "Extra AI pick (fills a backend slot)"
Fit is computed here from the model's skill lists (fit_from_skills), not taken from its own fit_score.
Hard rules: fit below the floor is never shown (50; 40 for intern, entry or junior roles asking at most
1 year with no red flag naming years or a proven or professional track record, see fit_floor), and a pick may use at most 2 relaxations (each label counts:
older, lower match, stretch, unverified eligibility or timezone-only fit, extra pick, second job from
the same company). With fewer qualifying jobs the digest is shorter and the alert fires.
Soft rule: at most one job per company (names compared without suffixes such as "Inc" or "Talents").
It is relaxed only when the digest would otherwise have fewer jobs than slots; such a pick is labeled
with its real count, for example "Second job from the same company" or "Third job from the same company".
Never relaxed: senior roles (including pay above the salary threshold or an LLM "salary suggests
senior" flag), 3+ years, explicit location exclusion, unpaid or part-time roles,
jobs already sent or applied to (all rejected before this stage). A pick shows a label for every
relaxation it actually uses, so a job admitted at L3 that is also 20 days old shows both labels.
The apply-link liveness check in L0 arrives with M7.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from jobdigest import normalize
from jobdigest.config import SelectionSettings
from jobdigest.filters import ATS_LONG_OPEN_DAYS, ATS_OPEN_DAYS, EGYPT_PLACES, TITLE_REGION, egypt_city
from jobdigest.models import Assessment, Candidate

VERIFIED = {"egypt_explicit", "region_includes_egypt", "worldwide"}
UNVERIFIED = {"timezone_only_compatible", "unclear"}
_ELIGIBILITY_POINTS = {"egypt_explicit": 1.0, "region_includes_egypt": 1.0, "worldwide": 1.0,
                       "timezone_only_compatible": 0.6, "unclear": 0.3}
_RULE_ELIGIBILITY = {"worldwide": "worldwide", "includes_egypt": "region_includes_egypt",
                     "timezone_fit": "timezone_only_compatible", "unknown": "unclear"}
# Sources whose LLM eligibility claims are capped at L4 unless their own location field says worldwide or
# names Egypt or its region (item 8: Arbeitnow lists most jobs as just "Remote").
_CAPPED_SOURCES = {"Arbeitnow"}
_EGYPT = EGYPT_PLACES   # Egypt, EG, Cairo, Giza and known districts
UNSCORED_FIT = 50          # stand-in fit when the LLM did not score a job (rules-only fallback)
# Fit = the weighted share of the role's skills that the CV covers. The model's own fit_score clustered at 72
# for very different roles, so it is kept only for comparison. A missing required skill weighs as much as a
# matched one, a missing preferred (nice-to-have) skill half as much: with no preferred gaps, fit 60 means at
# least 1.5 matched skills per missing one and fit 50 means at least as many matched as missing.
REQUIRED_WEIGHT = 1.0
PREFERRED_WEIGHT = 0.5
MIN_SKILLS = 4             # a posting naming fewer skills cannot reach a high fit on one or two matches
FIT_CAP = 59               # ceiling when the role needs experience the CV lacks or is above junior level;
                           # one below the strict 60, so a capped job always carries "Lower match"
_EXPERIENCE_FLAG = re.compile(r"\b(experience|expertise)\b", re.IGNORECASE)
_NOT_REQUIRED = re.compile(r"\bno (prior |previous )?(experience|expertise) (is )?(required|needed|necessary)\b",
                           re.IGNORECASE)
# Red flags that block the entry-level floor: a number of years, or a proven or professional track record.
# Other missing-experience flags do not ("requires distributed systems experience the CV lacks").
_TRACK_RECORD = re.compile(
    r"\b\d+\s*(\+|-\s*\d+)?\s*(years?|yrs?)\b(?!\s*old)|\byears of\b|\bproven\b|\btrack record\b|"
    r"\bprofessional\b[^;]*?\b(experience|proficiency|background)\b", re.IGNORECASE)
_FULL_STACK = re.compile(r"\bfull[\s-]?stack\b", re.IGNORECASE)
# A flag counts only when it claims the pay implies seniority ("salary suggests senior"), not when it
# merely mentions both words ("no seniority/location/salary stated").
_SALARY_SENIOR = re.compile(
    r"\b(salary|pay|compensation)\b[^;]*?\b(suggests?|implies|indicates?|signals?|points to|means)\b[^;]*?\bsenior",
    re.IGNORECASE)
# An LLM eligibility claim counts only if its quote actually says so. Vague lines such as
# "we prioritize talent, not location" or a bare "Fully remote" fall back to "unclear" (L4).
_EVIDENCE = {
    "egypt_explicit": re.compile(r"\b(egypt|cairo)\b", re.IGNORECASE),
    "region_includes_egypt": re.compile(
        r"\b(egypt|cairo|emea|mena|middle east|north africa)\b|(?<!south\s)\bafrica\b", re.IGNORECASE),
    "worldwide": re.compile(
        r"\b(world\s*wide|anywhere|any country|any location|all countries|international(ly)?|"
        r"regardless of (your )?(location|country)|global(ly)?\b(?!\s+(team|company|workforce|customers|"
        r"presence|leader|brand|platform|scale|reach|community)))", re.IGNORECASE),
    "timezone_only_compatible": re.compile(
        r"\b(utc|gmt|cet|cest|eet|time\s*zones?|working hours|overlap)\b", re.IGNORECASE),
}
_BUCKET_NAMES = {"ai": "AI", "backend": "backend"}


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quote_in_posting(quote: str, job) -> bool:
    """True when the quote appears in the posting's title, location or description (ignoring case/punctuation)."""
    needle = _squash(quote)
    if len(needle) < 3:
        return False
    haystack = _squash(" ".join([job.title, job.location_raw, job.timezone_raw, job.description_text]))
    return needle in haystack


def _missing_experience_flag(a: Assessment) -> str | None:
    """The first red flag that cites experience or expertise the CV lacks, or None."""
    return next((f for f in a.red_flags if _EXPERIENCE_FLAG.search(f) and not _NOT_REQUIRED.search(f)), None)


def fit_floor(cand: Candidate, sel: SelectionSettings) -> int:
    """entry_fit_floor for an entry-level role (intern, entry or junior, at most 1 year asked or none stated,
    no red flag naming years or a proven or professional track record); relaxed_min_fit for every other job.
    A local job with the local section on uses local.fit_floor instead (set by prepare)."""
    if cand.local_fit_floor is not None:
        return cand.local_fit_floor
    a = cand.assessment
    if (a is not None and a.seniority in ("intern", "entry", "junior")
            and (cand.min_years is None or cand.min_years <= 1)
            and not any(_TRACK_RECORD.search(f) for f in a.red_flags)):
        return sel.entry_fit_floor
    return sel.relaxed_min_fit


def fit_from_skills(a: Assessment) -> tuple[int, str]:
    """Fit 0..100 from the skill lists, plus the reason when it was capped at FIT_CAP:
    100 * matched / max(matched + required_missing + 0.5 * preferred_missing, 4)."""
    matched = len(a.skills_matched)
    missing = REQUIRED_WEIGHT * len(a.skills_missing_required) + PREFERRED_WEIGHT * len(a.skills_missing_preferred)
    fit = round(100 * matched / max(matched + missing, MIN_SKILLS))
    flag = _missing_experience_flag(a)
    cap = f"red flag '{flag}'" if flag else f"assessed as {a.seniority}" if a.seniority in ("mid", "senior") else ""
    return (FIT_CAP, cap) if cap and fit > FIT_CAP else (fit, "")


def reject(cand: Candidate, reason: str) -> None:
    cand.rejected = True
    cand.reasons.append(reason)


def _unconfirmed_worldwide(cand: Candidate) -> None:
    """An aggregator's "worldwide" is unverified (L4) unless the job came from the company's own board.
    Dedupe keeps the board copy of a job listed on both, so a surviving aggregator job has no board copy.
    Two such claims were wrong (Tailscale and Dremio on We Work Remotely, 2026-10-10)."""
    if cand.eligibility == "worldwide" and not cand.job.direct_apply:
        cand.eligibility = "unclear"
        cand.reasons.append(f"worldwide per {cand.job.source}, not confirmed by the company's own board")


def resolve(cand: Candidate) -> None:
    """Combine rule results with the LLM assessment into effective fields, or reject."""
    a = cand.assessment
    if a is None:
        cand.eligibility = _RULE_ELIGIBILITY.get(cand.location_class, "unclear")
        if cand.eligibility == "region_includes_egypt" and _EGYPT.search(cand.job.location_raw):
            cand.eligibility = "egypt_explicit"
        _unconfirmed_worldwide(cand)
        if cand.generic_swe:
            reject(cand, "generic SWE title, no bucket without an LLM score")
        return

    if a.category == "other":
        return reject(cand, "LLM: not an AI or backend role")
    if cand.generic_swe:
        cand.category = a.category
        cand.reasons.append(f"LLM bucket: {a.category}")
    elif cand.category == "backend" and _FULL_STACK.search(cand.job.title) and not a.backend_heavy:
        return reject(cand, "LLM: full-stack role is not backend-heavy")
    if any(_SALARY_SENIOR.search(flag) for flag in a.red_flags):
        return reject(cand, "senior (salary): LLM flagged the pay as senior level")
    if a.employment_type in ("internship_unpaid", "part_time"):
        return reject(cand, f"LLM: {a.employment_type.replace('_', ' ')}")

    # Seniority from stated years when the posting gives them (0-1 entry, 2 stretch, 3+ rejected);
    # the model's own seniority label is used only when no years are stated.
    years = [y for y in (cand.min_years, a.min_years_required) if y is not None]
    cand.min_years = max(years) if years else None
    if cand.min_years is not None and cand.min_years >= 3:
        return reject(cand, f"LLM: asks for {cand.min_years}+ years of experience")
    if cand.min_years is None and a.seniority == "senior":
        return reject(cand, "LLM: senior role (no years stated)")

    # The quote must really be in the posting: the model sometimes writes its own "evidence".
    evidence = a.eligibility_evidence.strip() if quote_in_posting(a.eligibility_evidence, cand.job) else ""
    cand.eligibility_quote = evidence    # the PDF shows only verified quotes
    title_only = cand.location_evidence.startswith(TITLE_REGION)
    if title_only and a.eligibility == "restricted_excludes_egypt" and evidence:   # a title is weaker than a quote
        return reject(cand, f"LLM: location excludes Egypt: '{evidence}'")
    if cand.location_class == "includes_egypt":          # the structured field (or title) names Egypt or its region
        explicit = a.eligibility == "egypt_explicit" or _EGYPT.search(cand.job.location_raw)
        cand.eligibility = "egypt_explicit" if explicit else "region_includes_egypt"
    elif a.eligibility == "restricted_excludes_egypt" and evidence:
        return reject(cand, f"LLM: location excludes Egypt: '{evidence}'")
    else:
        pattern = _EVIDENCE.get(a.eligibility)
        eligibility = a.eligibility if pattern and pattern.search(evidence) else "unclear"
        if cand.location_class == "worldwide" and eligibility != "egypt_explicit" and cand.job.direct_apply:
            eligibility = "worldwide"   # the board's location field beats a weaker or unverified LLM claim
        if cand.location_class == "timezone_fit" and eligibility in VERIFIED - {"egypt_explicit"}:
            eligibility = "timezone_only_compatible"   # a timezone restriction caps a broader claim
        if (cand.job.source in _CAPPED_SOURCES and eligibility in VERIFIED
                and cand.location_class not in ("worldwide", "includes_egypt")):
            eligibility = "unclear"     # at most L4 unless the source's own location field says so
        cand.eligibility = eligibility
        _unconfirmed_worldwide(cand)

    cand.stretch = cand.stretch_title or cand.min_years == 2 or (cand.min_years is None and a.seniority == "mid")
    cand.fit_score, cand.fit_cap = fit_from_skills(a)
    if cand.fit_cap:
        cand.reasons.append(f"fit capped at {FIT_CAP}: {cand.fit_cap}")


def freshness_points(cand: Candidate, now: datetime) -> float:
    days = (now - cand.job.posted_at).days
    if cand.job.direct_apply:   # still listed on the employer's own board: open now
        return 1.0 if days <= ATS_OPEN_DAYS else 0.7 if days <= ATS_LONG_OPEN_DAYS else 0.5
    return 1.0 if days <= 3 else 0.7 if days <= 7 else 0.4 if days <= 14 else 0.1


def final_score(cand: Candidate, now: datetime) -> float:
    fit = UNSCORED_FIT if cand.fit_score is None else cand.fit_score
    seniority = 0.5 if cand.stretch else 1.0
    eligibility = _ELIGIBILITY_POINTS.get(cand.eligibility, 0.0)
    return round(0.55 * fit + 20 * seniority + 15 * eligibility + 10 * freshness_points(cand, now), 1)


def admission_level(cand: Candidate, now: datetime, sel: SelectionSettings) -> int | None:
    """Lowest ladder level (0..4) that admits the job, or None if no level does."""
    fit = cand.fit_score
    if fit is not None and fit < fit_floor(cand, sel):
        return None
    verified = cand.eligibility in VERIFIED
    if not verified and cand.eligibility not in UNVERIFIED:
        return None
    fresh = cand.job.direct_apply or (now - cand.job.posted_at).days <= sel.strict_max_age_days
    strong = fit is None or fit >= sel.strict_min_fit
    if verified and not cand.stretch and strong and fresh:
        return 0
    if verified and not cand.stretch and strong:
        return 1
    if verified and not cand.stretch:
        return 2
    if verified:
        return 3
    return 4


def labels_for(cand: Candidate, now: datetime, sel: SelectionSettings) -> list[str]:
    labels = []
    days = (now - cand.job.posted_at).days
    if days > sel.strict_max_age_days and not cand.job.direct_apply:   # an open ATS listing is not "older"
        labels.append(f"Older posting ({days} days)")
    if cand.fit_score is not None and cand.fit_score < sel.strict_min_fit:
        labels.append("Lower match")
    if cand.stretch:
        labels.append("Stretch: asks ~2 yrs" if cand.min_years == 2 else "Stretch: mid level")
    if cand.eligibility == "timezone_only_compatible":
        labels.append("Timezone fits, residency unverified")
    elif cand.eligibility in UNVERIFIED:
        labels.append("Eligibility unverified")
    if cand.assessment is None:
        labels.append("Not AI-scored")
    return labels


MID_LEVEL_OFF = "mid level (allow_mid_stretch off)"
LOCAL = "local"   # the "In Egypt" section's key in picked (only when the local section is enabled)


def mid_level(cand: Candidate) -> bool:
    """Assessed as mid level by the model, or a stretch that is not the ~2-year one (an "II" or "Mid" title):
    every job that would carry "Stretch: mid level"."""
    a = cand.assessment
    return (a is not None and a.seniority == "mid") or (cand.stretch and cand.min_years != 2)


def _place_on_ladder(cand: Candidate, now: datetime, sel: SelectionSettings) -> bool:
    """Score and ladder level from the current fit; rejects (and returns False) below the ladder."""
    cand.final_score = final_score(cand, now)
    cand.ladder_level = admission_level(cand, now, sel)
    if cand.ladder_level is None:
        cand.selected, cand.labels = False, []   # it may have been picked before a re-score lowered its fit
        reject(cand, f"below the ladder (fit {cand.fit_score}, eligibility {cand.eligibility}, "
                     f"floor {fit_floor(cand, sel)})")
        return False
    cand.relax_level = cand.ladder_level
    cand.relaxations_needed = len([l for l in labels_for(cand, now, sel) if l != "Not AI-scored"])
    return True


def prepare(candidates: list[Candidate], quotas: dict[str, int], now: datetime, sel: SelectionSettings,
            local_mid: bool = False, local_floor: int | None = None) -> list[Candidate]:
    """Resolve rules and LLM results and place jobs on the ladder, once per run. Returns the admissible jobs.
    `local_mid`: the local section is on and allows mid-level local roles (a "Stretch: mid level" label).
    `local_floor`: the local section is on; local jobs use this fit floor (remote jobs keep theirs)."""
    admissible: list[Candidate] = []
    for cand in candidates:
        if cand.rejected or cand.llm_status == "deferred":   # deferred jobs wait for a later day's LLM budget
            continue
        resolve(cand)
        if local_floor is not None and cand.local:
            cand.local_fit_floor = local_floor
        allow_mid = sel.allow_mid_stretch or (local_mid and cand.local)
        if not cand.rejected and not allow_mid and mid_level(cand):
            reject(cand, MID_LEVEL_OFF)
        if cand.rejected or cand.category not in quotas:
            continue
        if _place_on_ladder(cand, now, sel):
            admissible.append(cand)
    return admissible


def refresh(cand: Candidate, now: datetime, sel: SelectionSettings) -> bool:
    """Re-place a job after its fit changed (borderline re-score). False if it fell below the ladder."""
    if cand.assessment is not None:
        cand.fit_score, cand.fit_cap = fit_from_skills(cand.assessment)
    return _place_on_ladder(cand, now, sel)


def borderline(cand: Candidate, margin: int, thresholds: tuple[int, ...]) -> bool:
    """Near a threshold on the model's evidence; a capped fit is set by the cap, so a re-score cannot help."""
    return cand.fit_score is not None and not cand.fit_cap and any(abs(cand.fit_score - t) <= margin for t in thresholds)


def _ordinal(n: int) -> str:
    return {2: "Second", 3: "Third", 4: "Fourth", 5: "Fifth"}.get(n, f"{n}th")


def local_label(cand: Candidate) -> str:
    """"Local: Cairo, hybrid" or "Local: Giza, on-site"."""
    where = "hybrid" if cand.job.workplace == "hybrid" else "on-site"
    return f"Local: {egypt_city(cand.job.location_raw) or 'Egypt'}, {where}"


def choose(
    admissible: list[Candidate], quotas: dict[str, int], now: datetime, sel: SelectionSettings, local_cap: int = 0,
) -> tuple[dict[str, list[Candidate]], dict[int, int]]:
    """Fill the slots from admissible jobs. Safe to call again after the pool changes (it resets picks).

    With `local_cap` (the local section is on), up to that many local jobs are picked first into picked["local"],
    on top of the quotas; remote slots never take a local job and skip the local picks' companies.
    Returns (picked per slot bucket, {id(cand): relaxations needed} for jobs skipped for too many).
    """
    for cand in admissible:   # reset every earlier pick, including jobs rejected since (dead link, re-score)
        cand.selected, cand.labels, cand.relax_level = False, [], cand.ladder_level
    pool = [c for c in admissible if not c.rejected]

    def ranked(group: list[Candidate]) -> list[Candidate]:
        # Board-only links on sources that ask for a free account rank below every job with an employer link.
        return sorted(group, key=lambda c: (c.job.needs_account, c.relax_level, -c.final_score,
                                            -c.job.posted_at.timestamp()))

    picked: dict[str, list[Candidate]] = {bucket: [] for bucket in quotas}
    too_many: dict[int, int] = {}
    if local_cap:
        local = picked[LOCAL] = []
        for cand in ranked([c for c in pool if c.local]):
            if len(local) >= local_cap:
                break
            if normalize.company_key(cand.job.company) in {normalize.company_key(c.job.company) for c in local}:
                continue
            relaxations = len([l for l in labels_for(cand, now, sel) if l != "Not AI-scored"])
            if relaxations > sel.max_relaxations:
                too_many[id(cand)] = relaxations
                continue
            cand.labels = [local_label(cand)]
            local.append(cand)
        pool = [c for c in pool if not c.local]

    def fill(allow_same_company: bool) -> None:
        """Own bucket first (L0-L4), then L5 from the other bucket, one job per company unless allowed."""
        companies = Counter(normalize.company_key(c.job.company) for cands in picked.values() for c in cands)

        def take(bucket: str, group: list[Candidate], cross: bool) -> None:
            for cand in ranked(group):
                if len(picked[bucket]) >= quotas[bucket]:
                    return
                if any(cand is c for cands in picked.values() for c in cands):
                    continue
                company = normalize.company_key(cand.job.company)
                same_company = company in companies
                if same_company and not allow_same_company:
                    continue
                labels = [l for l in labels_for(cand, now, sel) if l != "Not AI-scored"]
                relaxations = len(labels) + cross + same_company
                if relaxations > sel.max_relaxations:
                    too_many[id(cand)] = relaxations
                    continue
                extra = []
                if cross:
                    cand.relax_level = 5
                    slot = _BUCKET_NAMES[bucket]
                    article = "an" if slot[0].lower() in "aeiou" else "a"
                    extra.append(f"Extra {_BUCKET_NAMES[cand.category]} pick (fills {article} {slot} slot)")
                if same_company:
                    extra.append(f"{_ordinal(companies[company] + 1)} job from the same company")
                cand.labels = extra
                picked[bucket].append(cand)
                companies[company] += 1

        for bucket in quotas:
            take(bucket, [c for c in pool if c.category == bucket], cross=False)
        for bucket in quotas:
            take(bucket, [c for c in pool if c.category != bucket], cross=True)

    fill(allow_same_company=False)
    if sum(len(picked[bucket]) for bucket in quotas) < sum(quotas.values()):
        fill(allow_same_company=True)   # soft rule: relaxed only when the digest would otherwise be short

    for cands in picked.values():
        for cand in cands:
            cand.selected = True
            cand.labels = [*cand.labels, *labels_for(cand, now, sel)]
    return picked, too_many


def note_too_many(admissible: list[Candidate], too_many: dict[int, int], sel: SelectionSettings) -> None:
    for cand in admissible:
        if not cand.selected and not cand.rejected and id(cand) in too_many:
            cand.reasons.append(f"not picked: would need {too_many[id(cand)]} relaxations (max {sel.max_relaxations})")


def pick(
    candidates: list[Candidate], quotas: dict[str, int], now: datetime, sel: SelectionSettings
) -> dict[str, list[Candidate]]:
    """prepare() then choose() once: the whole selection when nothing needs re-checking."""
    admissible = prepare(candidates, quotas, now, sel)
    picked, too_many = choose(admissible, quotas, now, sel)
    note_too_many(admissible, too_many, sel)
    return picked
