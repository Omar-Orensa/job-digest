from datetime import datetime, timedelta, timezone

import pytest

from conftest import make_assessment
from jobdigest.config import SelectionSettings
from jobdigest.models import Candidate, Job
from jobdigest.select import (MID_LEVEL_OFF, admission_level, borderline, final_score, fit_floor, fit_from_skills,
                              pick, prepare, resolve)

NOW = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)
SEL = SelectionSettings()
QUOTAS = {"ai": 3, "backend": 2}


def cand(title, category, days=1, location_class="includes_egypt", min_years=None, stretch_title=False,
         generic=False, company=None, board=False, **llm):
    # Default: an aggregator job whose location field names a region including Egypt (verified eligibility).
    # board=True is a job from the company's own board, the only place a "worldwide" claim counts.
    # The posting text contains the quoted evidence, as a real posting would (quotes must be verbatim).
    evidence = llm.get("eligibility_evidence", "Remote, work from anywhere")
    job = Job(source="t", source_job_id=title, title=title, company=company or f"{title} Co",
              description_text=f"About the role. {evidence}", listing_url=f"https://x.test/{title}",
              apply_url=f"https://x.test/{title}", posted_at=NOW - timedelta(days=days), direct_apply=board)
    c = Candidate(job=job, category=None if generic else category, generic_swe=generic,
                  location_class=location_class, min_years=min_years, stretch_title=stretch_title,
                  stretch=stretch_title or min_years == 2)
    if llm is not None and llm.get("unscored") is not True:
        c.assessment = make_assessment(job.id, title, category=category, **llm)
    return c


def scarcity_pool():
    """Few junior jobs: forces every ladder level. Returns candidates; expected picks are in the test."""
    return [
        cand("A1 strict", "ai", days=2, fit_score=82),
        cand("A2 older", "ai", days=20, fit_score=75),
        cand("A3 lower match", "ai", days=5, fit_score=50),
        cand("A4 asks two years", "ai", days=3, min_years=2, fit_score=70),
        cand("B1 unverified", "backend", days=4, location_class="unknown", fit_score=68,
             eligibility="unclear", eligibility_evidence=""),
        # never relaxed, whatever the shortage:
        cand("X senior by salary", "backend", seniority="senior", red_flags=["salary suggests senior"]),
        cand("X three years", "backend", min_years_required=3),
        cand("X US only", "backend", location_class="unknown", eligibility="restricted_excludes_egypt",
             eligibility_evidence="Must be authorized to work in the US"),
        cand("X unpaid", "ai", employment_type="internship_unpaid"),
        cand("X weak fit", "ai", fit_score=30),
    ]


def test_scarcity_uses_every_ladder_level_with_labels():
    pool = scarcity_pool()
    picked = pick(pool, QUOTAS, NOW, SEL)
    got = {bucket: [(c.job.title, c.relax_level, c.labels) for c in cands] for bucket, cands in picked.items()}
    assert got == {
        "ai": [
            ("A1 strict", 0, []),
            ("A2 older", 1, ["Older posting (20 days)"]),
            ("A3 lower match", 2, ["Lower match"]),
        ],
        "backend": [
            ("B1 unverified", 4, ["Eligibility unverified"]),
            ("A4 asks two years", 5, ["Extra AI pick (fills a backend slot)", "Stretch: asks ~2 yrs"]),
        ],
    }
    rejected = {c.job.title: c.reasons[-1] for c in pool if c.rejected}
    assert rejected == {
        "X senior by salary": "senior (salary): LLM flagged the pay as senior level",
        "X three years": "LLM: asks for 3+ years of experience",
        "X US only": "LLM: location excludes Egypt: 'Must be authorized to work in the US'",
        "X unpaid": "LLM: internship unpaid",
        "X weak fit": "below the ladder (fit 30, eligibility region_includes_egypt, floor 40)",
    }


def test_strict_jobs_always_beat_relaxed_ones_even_with_lower_score():
    strict = cand("strict", "ai", days=10, fit_score=61)
    relaxed = cand("older but great", "ai", days=25, fit_score=99)
    picked = pick([relaxed, strict], {"ai": 1}, NOW, SEL)
    assert [c.job.title for c in picked["ai"]] == ["strict"]


@pytest.mark.parametrize(
    "kwargs, level",
    [
        ({"fit_score": 60}, 0),
        ({"fit_score": 60, "days": 15}, 1),
        ({"fit_score": 59}, 2),
        ({"fit_score": 50}, 2),
        ({"fit_score": 49, "seniority": "mid"}, None),   # floor 50 for anything above junior
        ({"fit_score": 49}, 2),                  # junior, no years stated: entry floor 40, "Lower match"
        ({"fit_score": 39}, None),               # below the entry floor
        ({"fit_score": 90, "min_years": 2}, 3),
        ({"fit_score": 90, "stretch_title": True}, 3),
        ({"fit_score": 90, "seniority": "mid"}, 3),
        ({"fit_score": 90, "eligibility": "timezone_only_compatible", "eligibility_evidence": "CET +/- 3h",
          "location_class": "region_maybe"}, 4),
        ({"fit_score": 90, "eligibility": "unclear", "eligibility_evidence": "", "location_class": "unknown"}, 4),
    ],
)
def test_admission_levels(kwargs, level):
    c = cand("job", "ai", **kwargs)
    resolve(c)
    assert admission_level(c, NOW, SEL) == level


def test_title_region_yields_to_a_verified_llm_restriction_quote():
    from jobdigest.filters import TITLE_REGION
    quote = "You must be based in France"
    by_title = cand("a", "ai", eligibility="restricted_excludes_egypt", eligibility_evidence=quote)
    by_title.location_evidence = f"{TITLE_REGION}EMEA"
    by_field = cand("b", "ai", eligibility="restricted_excludes_egypt", eligibility_evidence=quote)
    by_field.location_evidence = "EMEA"                       # the location field itself names the region
    unquoted = cand("c", "ai", eligibility="unclear", eligibility_evidence="")
    unquoted.location_evidence = f"{TITLE_REGION}EMEA"
    for c in (by_title, by_field, unquoted):
        resolve(c)
    assert by_title.rejected and by_title.reasons[-1] == f"LLM: location excludes Egypt: '{quote}'"
    assert not by_field.rejected and by_field.eligibility == "region_includes_egypt"
    assert not unquoted.rejected and unquoted.eligibility == "region_includes_egypt"


def test_eligibility_combines_structured_field_and_llm_evidence():
    egypt_field = cand("a", "ai", location_class="includes_egypt", eligibility="unclear", eligibility_evidence="")
    worldwide_field = cand("b", "ai", location_class="worldwide", eligibility="unclear", eligibility_evidence="",
                           board=True)
    no_quote = cand("c", "ai", location_class="unknown", eligibility="worldwide", eligibility_evidence="")
    restricted_no_quote = cand("d", "ai", location_class="unknown", eligibility="restricted_excludes_egypt",
                               eligibility_evidence="")
    for c in (egypt_field, worldwide_field, no_quote, restricted_no_quote):
        resolve(c)
    assert egypt_field.eligibility == "region_includes_egypt"
    assert worldwide_field.eligibility == "worldwide"
    assert no_quote.eligibility == "unclear"                  # no quote, no claim
    assert restricted_no_quote.eligibility == "unclear" and not restricted_no_quote.rejected


def test_llm_overrides_structured_worldwide_when_it_quotes_a_restriction():
    c = cand("wwr anywhere", "backend", location_class="worldwide", eligibility="restricted_excludes_egypt",
             eligibility_evidence="Headquarters: Remote - United States, US residents only")
    resolve(c)
    assert c.rejected and "US residents only" in c.reasons[-1]


def test_full_stack_needs_backend_heavy_and_generic_gets_llm_bucket():
    fullstack = cand("Junior Full-Stack Developer", "backend", backend_heavy=False)
    generic = cand("Software Engineer", "ai", generic=True)
    other = cand("Software Engineer", "other", generic=True)
    for c in (fullstack, generic, other):
        resolve(c)
    assert fullstack.rejected and "not backend-heavy" in fullstack.reasons[-1]
    assert generic.category == "ai" and not generic.rejected
    assert other.rejected and "not an AI or backend role" in other.reasons[-1]


def test_unscored_jobs_use_rules_and_are_labeled():
    c = cand("rules only", "backend", unscored=True)
    picked = pick([c], {"backend": 1}, NOW, SEL)
    assert picked["backend"][0].labels == ["Not AI-scored"] and c.fit_score is None
    generic = cand("generic", "ai", generic=True, unscored=True)
    resolve(generic)
    assert generic.rejected and "no bucket" in generic.reasons[-1]


def test_final_score_formula_matches_plan():
    c = cand("job", "ai", days=5, fit_score=80)
    resolve(c)
    assert final_score(c, NOW) == pytest.approx(0.55 * 80 + 20 * 1.0 + 15 * 1.0 + 10 * 0.7, abs=0.05)
    stretch = cand("job2", "ai", days=20, fit_score=80, min_years=2, location_class="unknown",
                   eligibility="unclear", eligibility_evidence="")
    resolve(stretch)
    assert final_score(stretch, NOW) == pytest.approx(0.55 * 80 + 20 * 0.5 + 15 * 0.3 + 10 * 0.1, abs=0.05)


def test_salary_flag_rejects_even_when_llm_says_mid():
    c = cand("mid but rich", "ai", seniority="mid", red_flags=["salary suggests senior ($150k-250k)"])
    resolve(c)
    assert c.rejected and c.reasons[-1] == "senior (salary): LLM flagged the pay as senior level"


@pytest.mark.parametrize("evidence, expected", [
    ("Global team: We prioritize your talent, not your location.", "unclear"),
    ("Fully remote", "unclear"),
    ("Remote-first company", "unclear"),
    ("Remote, work from anywhere", "worldwide"),
    ("Open to candidates worldwide", "worldwide"),
])
def test_vague_worldwide_evidence_is_unclear(evidence, expected):
    c = cand("job", "ai", location_class="unknown", eligibility="worldwide", eligibility_evidence=evidence, board=True)
    resolve(c)
    assert c.eligibility == expected
    if expected == "unclear":
        assert admission_level(c, NOW, SEL) == 4


def test_region_claim_needs_a_region_in_the_quote():
    ok = cand("a", "ai", location_class="unknown", eligibility="region_includes_egypt",
              eligibility_evidence="Remote (Europe; Middle East; North America)")
    vague = cand("b", "ai", location_class="unknown", eligibility="region_includes_egypt",
                 eligibility_evidence="Remote within our hubs")
    for c in (ok, vague):
        resolve(c)
    assert ok.eligibility == "region_includes_egypt" and vague.eligibility == "unclear"


def test_one_job_per_company_when_enough_jobs():
    pool = [
        cand("Growe AI 1", "ai", company="Growe Talents", fit_score=90),
        cand("Growe AI 2", "ai", company="Growe", fit_score=88),          # same company, suffix differs
        cand("Other AI", "ai", fit_score=70),
        cand("Third AI", "ai", fit_score=65),
        cand("B1", "backend", fit_score=80),
        cand("B2", "backend", fit_score=75),
    ]
    picked = pick(pool, QUOTAS, NOW, SEL)
    assert [c.job.title for c in picked["ai"]] == ["Growe AI 1", "Other AI", "Third AI"]
    assert all("Second job" not in label for cs in picked.values() for c in cs for label in c.labels)


def test_same_company_allowed_and_labeled_only_when_short():
    pool = [
        cand("Acme AI", "ai", company="Acme, Inc.", fit_score=90),
        cand("Acme AI 2", "ai", company="Acme", fit_score=85),
        cand("Acme Backend", "backend", company="ACME", fit_score=80),
        cand("Solo Backend", "backend", fit_score=70),
    ]
    picked = pick(pool, QUOTAS, NOW, SEL)
    titles = {c.job.title: c.labels for cs in picked.values() for c in cs}
    assert set(titles) == {"Acme AI", "Acme AI 2", "Acme Backend", "Solo Backend"}
    assert titles["Acme AI"] == [] and titles["Solo Backend"] == []
    assert "Second job from the same company" in titles["Acme AI 2"]
    assert "Third job from the same company" in titles["Acme Backend"]
    assert not any("Second" in l for l in titles["Acme Backend"])


@pytest.mark.parametrize("flag, rejected", [
    ("salary suggests senior ($150k-250k)", True),
    ("Compensation implies a senior hire", True),
    ("pay indicates senior level", True),
    ("no seniority/location/salary stated", False),
    ("senior colleagues; salary not listed", False),
])
def test_salary_senior_flag_needs_a_claim(flag, rejected):
    c = cand("job", "ai", red_flags=[flag])
    resolve(c)
    assert c.rejected is rejected


def test_l5_label_grammar():
    picked = pick([cand("B only", "backend", fit_score=80)], {"ai": 1, "backend": 0}, NOW, SEL)
    assert picked["ai"][0].labels[0] == "Extra backend pick (fills an AI slot)"


def _with_description(c, description, location=""):
    c.job = c.job.model_copy(update={"description_text": description, "location_raw": location})
    return c


def test_made_up_evidence_does_not_count():
    invented = _with_description(
        cand("a", "ai", location_class="unknown", eligibility="timezone_only_compatible",
             eligibility_evidence="Remote role; Cairo (UTC+2/3) overlaps with typical US business hours."),
        "Remote role. We build voice AI.", "Remote")
    real = _with_description(
        cand("b", "ai", location_class="unknown", eligibility="timezone_only_compatible",
             eligibility_evidence="must overlap 4 hours with CET"),
        "You must overlap 4 hours with CET.", "Remote")
    fake_restriction = _with_description(
        cand("c", "ai", location_class="unknown", eligibility="restricted_excludes_egypt",
             eligibility_evidence="US residents only"), "Remote anywhere you like.", "Remote")
    for c in (invented, real, fake_restriction):
        resolve(c)
    assert invented.eligibility == "unclear"
    assert real.eligibility == "timezone_only_compatible"
    assert not fake_restriction.rejected and fake_restriction.eligibility == "unclear"


def test_structured_worldwide_beats_a_weaker_llm_claim_on_the_company_board_only():
    def tailscale(board):
        return _with_description(
            cand("tailscale", "backend", location_class="worldwide", eligibility="timezone_only_compatible",
                 eligibility_evidence="Cairo timezone compatible with US operations.", board=board),
            "Fully distributed company.", "Anywhere in the World")
    on_board, on_wwr = tailscale(True), tailscale(False)
    on_wwr.job.source = "We Work Remotely"
    resolve(on_board)
    resolve(on_wwr)
    assert on_board.eligibility == "worldwide"
    # WWR said "Anywhere in the World" while Tailscale's own board said US/CA/UK: an aggregator's worldwide is L4.
    assert on_wwr.eligibility == "unclear" and admission_level(on_wwr, NOW, SEL) == 4
    quoted = cand("dremio", "backend", location_class="worldwide", eligibility="worldwide",
                  eligibility_evidence="Remote, work from anywhere")
    quoted.job.source = "We Work Remotely"
    resolve(quoted)                                       # a verified "anywhere" quote on an aggregator: still L4
    assert quoted.eligibility == "unclear" and admission_level(quoted, NOW, SEL) == 4
    assert "worldwide per We Work Remotely, not confirmed by the company's own board" in quoted.reasons


def test_aggregator_worldwide_from_rules_only_is_unverified_too():
    c = cand("rules only", "backend", location_class="worldwide", unscored=True)
    resolve(c)
    assert c.eligibility == "unclear"
    board = cand("rules only board", "backend", location_class="worldwide", unscored=True, board=True)
    resolve(board)
    assert board.eligibility == "worldwide"


# ---- review round 2 (items 2, 8, 11) ---------------------------------------------

def test_arbeitnow_capped_at_l4_unless_its_location_field_says_so():
    remote = cand("Applied AI Engineer", "ai", location_class="unknown", eligibility="worldwide",
                  eligibility_evidence="Open to candidates worldwide")
    remote.job = remote.job.model_copy(update={"source": "Arbeitnow", "location_raw": "Remote"})
    emea = cand("ML Engineer", "ai", location_class="includes_egypt", eligibility="region_includes_egypt",
                eligibility_evidence="EMEA")
    emea.job = emea.job.model_copy(update={"source": "Arbeitnow", "location_raw": "EMEA"})
    for c in (remote, emea):
        resolve(c)
    assert remote.eligibility == "unclear" and admission_level(remote, NOW, SEL) == 4
    assert emea.eligibility == "region_includes_egypt"


def test_timezone_fit_gets_its_own_label_at_l4():
    c = cand("tz job", "backend", location_class="timezone_fit", eligibility="worldwide",
             eligibility_evidence="Remote, work from anywhere")
    picked = pick([c], {"backend": 1}, NOW, SEL)
    assert picked["backend"][0].relax_level == 4
    assert picked["backend"][0].labels == ["Timezone fits, residency unverified"]


def test_at_most_two_relaxations_per_pick():
    three = cand("older, weak, unverified", "ai", days=20, fit_score=55, location_class="unknown",
                 eligibility="unclear", eligibility_evidence="")
    two = cand("older and weak", "ai", days=20, fit_score=55)
    picked = pick([three, two], {"ai": 2}, NOW, SEL)
    assert [c.job.title for c in picked["ai"]] == ["older and weak"]
    assert three.reasons[-1] == "not picked: would need 3 relaxations (max 2)"


def test_cross_bucket_and_same_company_count_as_relaxations():
    first = cand("AI one", "ai", company="Acme", fit_score=90)
    second = cand("AI two", "ai", company="Acme", fit_score=55, days=20)   # older + lower + same company = 3
    picked = pick([first, second], {"ai": 2}, NOW, SEL)
    assert [c.job.title for c in picked["ai"]] == ["AI one"]


def test_cairo_location_is_open_to_egypt():
    c = cand("Junior Backend Engineer", "backend", location_class="includes_egypt",
             eligibility="region_includes_egypt", eligibility_evidence="Cairo Office")
    c.job = c.job.model_copy(update={"location_raw": "Cairo Office; Egypt"})
    resolve(c)
    assert c.eligibility == "egypt_explicit"


def test_ats_listing_is_not_an_older_posting_but_mildly_penalized_after_90_days():
    def ats(days):
        c = cand(f"ats {days}", "backend", days=days, fit_score=70)
        c.job = c.job.model_copy(update={"direct_apply": True})
        resolve(c)
        return c
    recent, open_long = ats(40), ats(200)
    board_old = cand("board old", "backend", days=20, fit_score=70)
    resolve(board_old)
    assert admission_level(recent, NOW, SEL) == 0 and admission_level(open_long, NOW, SEL) == 0
    assert admission_level(board_old, NOW, SEL) == 1
    assert final_score(open_long, NOW) == pytest.approx(final_score(recent, NOW) - 3.0, abs=0.05)
    picked = pick([open_long], {"backend": 1}, NOW, SEL)
    assert picked["backend"][0].labels == []


MID_POOL = [
    ("mid, no years", dict(fit_score=90, seniority="mid"), False),
    ("mid asking 2 years", dict(fit_score=90, seniority="mid", min_years_required=2), False),
    ("mid asking 1 year", dict(fit_score=90, seniority="mid", min_years_required=1), False),
    ("Engineer II", dict(fit_score=90, stretch_title=True), False),
    ("Engineer II asking 2 years", dict(fit_score=90, stretch_title=True, min_years=2), True),
    ("junior asking 2 years", dict(fit_score=90, min_years_required=2), True),
    ("junior", dict(fit_score=90), True),
]


@pytest.mark.parametrize("title, kwargs, kept", MID_POOL)
def test_mid_level_is_rejected_unless_allowed(title, kwargs, kept):
    off = cand(title, "ai", **kwargs)
    assert prepare([off], QUOTAS, NOW, SEL) == ([off] if kept else [])
    assert SEL.allow_mid_stretch is False and (off.rejected, off.reasons[-1:] == [MID_LEVEL_OFF]) == (not kept, not kept)
    on = cand(title, "ai", **kwargs)
    assert prepare([on], QUOTAS, NOW, SelectionSettings(allow_mid_stretch=True)) == [on] and not on.rejected


def test_with_mid_stretch_off_a_mid_role_is_never_picked_but_two_years_still_is():
    pool = [cand(t, "ai", **kw) for t, kw, _ in MID_POOL]
    titles = [c.job.title for c in pick(pool, {"ai": 7}, NOW, SEL)["ai"]]
    assert titles == ["junior", "Engineer II asking 2 years", "junior asking 2 years"]
    picked = pick([cand(t, "ai", **kw) for t, kw, _ in MID_POOL], {"ai": 7}, NOW,
                  SelectionSettings(allow_mid_stretch=True))["ai"]
    assert "Stretch: mid level" in [label for c in picked for label in c.labels]   # the old relaxation, when allowed


def test_unscored_ii_title_follows_the_setting_too():
    off = cand("Engineer II", "ai", stretch_title=True, unscored=True)
    off.assessment = None
    assert prepare([off], QUOTAS, NOW, SEL) == [] and off.reasons[-1] == MID_LEVEL_OFF


@pytest.mark.parametrize("years, label, outcome", [
    (1, "senior", "entry"),        # years stated: the model's "senior" label is ignored
    (0, "mid", "entry"),           # ... and so is "mid"
    (2, "junior", "stretch"),      # 2 years is the "asks ~2 yrs" stretch whatever the label
    (3, "junior", "rejected"),     # 3+ years is rejected
    (None, "senior", "rejected"),  # no years: the label decides
    (None, "mid", "stretch"),
    (None, "junior", "entry"),
])
def test_seniority_from_stated_years_before_model_label(years, label, outcome):
    c = cand("job", "backend", seniority=label, min_years_required=years)
    resolve(c)
    got = "rejected" if c.rejected else "stretch" if c.stretch else "entry"
    assert got == outcome


# ---- fit computed from the skill lists (not the model's own fit_score) ----------------------------------

def _lists(fit_score=72, matched=(), missing=(), preferred=(), **kw):
    return make_assessment("j", "Backend", fit_score=fit_score, skills_matched=list(matched),
                           skills_missing_required=list(missing), skills_missing_preferred=list(preferred), **kw)


def test_fit_is_the_share_of_skills_the_cv_covers_not_the_models_number():
    # The five 2026-10-10 picks all had model fit 62 or 72; their lists say otherwise.
    assert fit_from_skills(_lists(matched=["Python", "C", "Git"], missing=["Rust", "Go", "Flutter"])) == (50, "")
    assert fit_from_skills(_lists(fit_score=62, matched=["Python"],
                                  missing=["Kubernetes", "Kubeflow", "MLFlow", "Rust"])) == (20, "")
    assert fit_from_skills(_lists(matched=["Python", "C", "Git", "Docker", "Kubernetes"],
                                  missing=["Golang", "Rust", "JavaScript"])) == (62, "")
    assert fit_from_skills(_lists(matched=["Python"])) == (25, "")       # one lucky match is not a strong fit
    assert fit_from_skills(_lists(matched=["Python", "C", "Git", "Docker"])) == (100, "")


def test_preferred_gaps_count_half_and_required_experience_counts_fully():
    ubuntu = _lists(matched=["Python", "C", "Git"], missing=["Linux systems programming"],
                    preferred=["Rust", "Go", "Flutter"])
    assert fit_from_skills(ubuntu) == (55, "")                           # 3 / (3 + 1 + 1.5)
    kafka = _lists(matched=["Python", "PostgreSQL", "MongoDB", "Docker", "Kubernetes"],
                   missing=["Kafka", "Spark", "distributed systems", "Linux systems administration", "DBA"])
    assert fit_from_skills(kafka) == (50, "")                            # 5 / (5 + 5)
    assert fit_from_skills(_lists(matched=["Python", "Go"], preferred=["Rust"])) == (50, "")   # 4-skill minimum


def test_fit_is_capped_for_missing_experience_or_above_junior_level():
    kafka = _lists(matched=["Python", "PostgreSQL", "MongoDB", "Docker", "Kubernetes"],
                   missing=["Kafka", "Spark", "Linux systems administration"],
                   red_flags=["requires distributed systems experience (Kafka/Spark)"])
    assert fit_from_skills(kafka) == (59, "red flag 'requires distributed systems experience (Kafka/Spark)'")
    expertise = _lists(matched=["Python"] * 4, red_flags=["requires Go and C expertise"])
    assert fit_from_skills(expertise)[0] == 59
    mid = _lists(matched=["Python"] * 4, seniority="mid")
    assert fit_from_skills(mid) == (59, "assessed as mid")
    fine = _lists(matched=["Python"] * 4, red_flags=["no prior experience required", "30% travel"])
    assert fit_from_skills(fine) == (100, "")
    low = _lists(matched=["Python"], missing=["Go"] * 3, seniority="mid")
    assert fit_from_skills(low) == (25, "")                               # already below the cap


def test_capped_fit_is_labeled_in_reasons_and_not_rescored():
    c = cand("Kafka role", "backend", fit_score=72, red_flags=["requires distributed systems experience"])
    resolve(c)
    assert c.fit_score == 59 and "fit capped at 59: red flag 'requires distributed systems experience'" in c.reasons
    assert not borderline(c, 5, (50, 60))
    picked = pick([c], {"backend": 1}, NOW, SEL)
    assert "Lower match" in picked["backend"][0].labels             # a capped job is never a strict pick
    plain = cand("Plain role", "backend", fit_score=62)
    resolve(plain)
    assert plain.fit_score == 62 and borderline(plain, 5, (50, 60))


def test_aggregator_worldwide_field_keeps_a_verified_timezone_quote():
    c = _with_description(
        cand("wwr tz", "backend", location_class="worldwide", eligibility="timezone_only_compatible",
             eligibility_evidence="Overlap with CET working hours."), "Overlap with CET working hours.", "Anywhere")
    resolve(c)
    assert c.eligibility == "timezone_only_compatible"


# ---- entry-level fit floor (40) ------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, floor", [
    ({"seniority": "junior"}, 40),
    ({"seniority": "entry", "min_years": 1}, 40),
    ({"seniority": "intern"}, 40),
    ({"seniority": "junior", "min_years": 2}, 50),                     # asks 2 years
    ({"seniority": "entry", "red_flags": ["requires Kafka experience the CV lacks"]}, 40),   # no longer blocks
    ({"seniority": "junior", "red_flags": ["no prior experience required"]}, 40),
    ({"seniority": "entry", "red_flags": ["30% travel", "requires 2+ years industry experience"]}, 50),
    ({"seniority": "junior", "red_flags": ["requires 2-4 years distributed systems experience"]}, 50),
    ({"seniority": "entry", "red_flags": ["proven track record shipping APIs"]}, 50),
    ({"seniority": "entry", "red_flags": ["role expects professional software engineer experience"]}, 50),
    ({"seniority": "entry", "red_flags": ["international travel 2-4 weeks/year required"]}, 40),
    ({"seniority": "junior", "red_flags": ["posted in 2021 (3+ years old)"]}, 40),
    ({"seniority": "mid"}, 50),
    ({"seniority": "senior", "min_years_required": 2}, 50),
])
def test_entry_floor_needs_entry_level_few_years_and_no_missing_experience(kwargs, floor):
    c = cand("job", "backend", fit_score=45, **kwargs)
    resolve(c)
    assert fit_floor(c, SEL) == floor
    assert (admission_level(c, NOW, SEL) is None) is (floor == 50)


def test_entry_floor_picks_keep_the_lower_match_label():
    c = cand("Junior Ubuntu", "backend", fit_score=44)
    picked = pick([c], {"backend": 1}, NOW, SEL)
    assert picked["backend"][0].labels == ["Lower match"] and picked["backend"][0].relax_level == 2


def test_entry_floor_job_with_a_missing_experience_flag_is_capped_and_labeled():
    # Real case: junior role, "requires Rust or Go experience the CV lacks" no longer blocks the 40 floor.
    c = cand("Junior Ubuntu", "backend", fit_score=44, seniority="entry",
             red_flags=["requires Rust or Go experience the CV lacks"])
    picked = pick([c], {"backend": 1}, NOW, SEL)
    assert fit_floor(c, SEL) == 40 and picked["backend"][0].labels == ["Lower match"]
