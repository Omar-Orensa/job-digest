from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, model_validator

from jobdigest import normalize


class Job(BaseModel):
    source: str
    source_job_id: str
    title: str
    company: str
    listing_url: str          # board page, used for attribution
    apply_url: str            # most direct apply link available (replaced by the employer link when resolved)
    posted_at: datetime       # timezone-aware UTC
    location_raw: str = ""
    timezone_raw: str = ""
    employment_type_raw: str = ""
    seniority_raw: str = ""
    salary_text: str = ""
    tags: list[str] = []
    description_text: str = ""
    direct_apply: bool = False   # listed on the employer's own applicant tracking system (open now)
    workplace: str = ""          # "remote" | "hybrid" | "onsite" | "" (unknown)
    description_links: list[str] = []   # hrefs in the posting HTML (apply.from_fields looks for employer links)
    apply_gate: str = "none"     # the source's apply_gate: "none" | "free_account" (paid sources are not fetched)
    apply_resolved: bool = False # apply_url is the employer's own page or its ATS
    apply_detail: str = ""       # how apply_url was resolved, or why it was not
    resolve_tried: bool = False  # the public listing page was read (or a cached result used) this run
    key_url: str = ""            # the source's apply URL at parse time: identity stays stable after resolving

    @model_validator(mode="after")
    def _freeze_key_url(self) -> "Job":
        if not self.key_url:
            self.key_url = self.apply_url or self.listing_url
        return self

    @property
    def url_key(self) -> str:
        return normalize.url_key(self.key_url)

    @property
    def needs_account(self) -> bool:
        """Only a board link after resolving was tried, on a source whose Apply button asks for a free account."""
        return self.apply_gate == "free_account" and not self.apply_resolved and self.resolve_tried

    @property
    def content_key(self) -> str:
        return normalize.content_key(self.company, self.title)

    @property
    def id(self) -> str:
        return normalize.job_id(self.url_key)


Eligibility = Literal[
    "egypt_explicit", "region_includes_egypt", "worldwide",
    "timezone_only_compatible", "restricted_excludes_egypt", "unclear",
]


class Assessment(BaseModel):
    """LLM output for one job (structured output schema; see llm.py for the rubric)."""
    job_id: str
    category: Literal["ai", "backend", "other"]
    backend_heavy: bool
    seniority: Literal["intern", "entry", "junior", "mid", "senior"]
    min_years_required: Optional[int]
    eligibility: Eligibility
    eligibility_evidence: str
    employment_type: Literal["full_time", "contract", "internship_paid", "internship_unpaid", "part_time", "unknown"]
    skills_matched: list[str]
    skills_missing_required: list[str]
    skills_missing_preferred: list[str]
    fit_score: int
    red_flags: list[str]


class AssessmentBatch(BaseModel):
    results: list[Assessment]


class Candidate(BaseModel):
    """A job plus everything the rules, the LLM and the ladder decided about it."""
    job: Job
    category: str | None = None          # "ai" | "backend" | None
    rejected: bool = False
    reasons: list[str] = []
    junior_marker: bool = False
    stretch: bool = False
    stretch_title: bool = False          # "II" / "mid" in the title or the structured seniority field
    generic_swe: bool = False            # generic "Software Engineer" title: bucket comes from the LLM
    local: bool = False                  # on-site or hybrid in Egypt (the "In Egypt" section, when enabled)
    local_fit_floor: int | None = None   # local.fit_floor, set only while the local section is on
    min_years: int | None = None
    location_class: str = ""             # worldwide | includes_egypt | region_maybe | unknown | excludes_egypt
    location_evidence: str = ""
    matched_skills: list[str] = []
    rule_score: int = 0
    # LLM (M5) and ladder (M6)
    assessment: Assessment | None = None
    llm_status: str = ""                 # scored | cached | failed | over_cap | off
    eligibility: str = ""                # effective eligibility after combining rules and LLM
    eligibility_quote: str = ""          # the LLM's evidence, only when it appears verbatim in the posting
    fit_score: int | None = None         # computed from the skill lists (select.fit_from_skills)
    fit_cap: str = ""                    # why the fit was capped (select.FIT_CAP), or ""
    final_score: float = 0.0
    ladder_level: int | None = None      # 0..4, the lowest ladder level that admits the job
    relax_level: int | None = None       # 0..5, the level it was picked at (5 = filling the other bucket's slot)
    fit_checks: list[int] = []           # fits from a borderline re-score; the lower one is used
    link_status: str = ""                # ok | dead | unverified (apply link check)
    relaxations_needed: int | None = None  # ladder relaxations this job needs (before extra-pick/company)
    labels: list[str] = []               # shown in the PDF, e.g. "Eligibility unverified"
    selected: bool = False
