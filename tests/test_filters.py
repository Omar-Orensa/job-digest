from datetime import timedelta

import pytest

from jobdigest.filters import TITLE_REGION, Rules, classify_location, evaluate, years_required
from jobdigest.models import Job


def make_job(now, title, description="", employment="Full Time", days=1):
    return Job(
        source="test", source_job_id=title, title=title, company="Co", listing_url="https://x.test/a",
        apply_url="https://x.test/a", posted_at=now - timedelta(days=days),
        employment_type_raw=employment, description_text=description,
    )


@pytest.fixture
def rules(settings):
    return Rules(settings.keywords)


@pytest.mark.parametrize(
    "title, expected",
    [
        # AI bucket
        ("Machine Learning Engineer", "ai"),
        ("ML Engineer Intern", "ai"),
        ("Junior AI Engineer", "ai"),
        ("AI/ML Engineer", "ai"),
        ("LLM Engineer", "ai"),
        ("GenAI Developer", "ai"),
        ("Generative AI Engineer - New Grad", "ai"),
        ("MLOps Engineer", "ai"),
        ("Computer Vision Engineer", "ai"),
        ("NLP Engineer (Entry Level)", "ai"),
        ("Deep Learning Intern", "ai"),
        ("AI Application Engineer", "ai"),
        # Backend bucket
        ("Backend Engineer", "backend"),
        ("Junior Back-End Developer", "backend"),
        ("Back End Engineer I", "backend"),
        ("API Engineer", "backend"),
        ("Full-Stack Developer", "backend"),
        ("Fullstack Engineer, Graduate", "backend"),
        ("Junior DevOps / Cloud Engineer", "backend"),
        ("Platform Engineer, Managed Postgres", "backend"),
        ("Cloud Engineer", "backend"),
        ("Site Reliability Engineer", "backend"),
        ("SRE Engineer (Entry Level)", "backend"),
        ("Dev-Ops Developer", "backend"),
        ("Software Engineer, Cloud Platform", "backend"),
        ("ML Platform Engineer", "ai"),                    # AI wins over platform
        ("Senior Platform Engineer", None),               # seniority rules unchanged
        ("Staff Site Reliability Engineer", None),
        ("Engineering Manager, Cloud Infrastructure", None),
        ("DevOps Engineer III", None),
        ("Infrastructure Engineer", "backend"),
        ("IT Infrastructure Engineer", "backend"),
        ("Engineer, Inference Infrastructure (Junior)", "backend"),
        ("AI Infrastructure Engineer", "ai"),              # AI wins over infrastructure
        ("Senior Infrastructure Engineer", None),
        ("Lead Infrastructure Engineer", None),
        # Rejected by exclusions or seniority
        ("Senior Machine Learning Engineer", None),
        ("Sr. Backend Engineer", None),
        ("Staff Backend Engineer", None),
        ("Lead AI Engineer", None),
        ("Principal ML Engineer", None),
        ("Engineering Manager, Backend", None),
        ("Head of AI", None),
        ("Software Architect", None),
        ("Backend Engineer III", None),
        ("AI Trainer - Python", None),
        ("AI Tutor (Coding)", None),
        ("Data Annotator", None),
        ("Junior Data Scientist", None),
        ("Data Engineer", None),
        ("Data Analyst", None),
        ("Security Engineer Expression of Interest Form", None),
        ("Join Our Talent Community", None),
        ("Junior Software Engineer (QA & Automation)", None),
        ("QA Automation Engineer", None),
        # Not AI or backend
        ("Business Development & Strategy Intern (MBA) - Nearby.ai", None),
        ("Frontend Engineer", None),
        ("AI Content Writer", None),
        ("Customer Support Specialist", None),
        ("QA Tester", None),
    ],
)
def test_title_buckets(rules, now, title, expected):
    cand = evaluate(rules, make_job(now, title), now)
    assert cand.category == expected
    assert cand.rejected is (expected is None)


@pytest.mark.parametrize("title", ["Platform Product Owner", "Cloud Sales Representative",
                                   "Platform Operations Specialist", "DevOps Coordinator",
                                   "Datacenter Infrastructure Specialist"])
def test_platform_words_need_an_engineering_role_word(rules, now, title):
    cand = evaluate(rules, make_job(now, title), now)
    assert cand.rejected and cand.reasons[-1] == "title is not an AI or backend role"


def test_generic_swe_bucketed_by_tags_not_description(rules, now):
    def swe(tags, description=""):
        job = make_job(now, "Software Engineer Intern", description).model_copy(update={"tags": tags})
        return evaluate(rules, job, now)

    assert swe(["Software-Engineer", "AI-Engineering"]).category == "ai"
    assert swe(["Machine-Learning-Engineer"]).category == "ai"
    assert swe(["Backend-Development", "API-Development"]).category == "backend"
    ambiguous = swe(["AI-Engineering", "Backend-Engineer"])
    assert ambiguous.category is None and ambiguous.generic_swe and not ambiguous.rejected  # bucket from the LLM
    # Description never decides the bucket: with no tag signal the LLM decides.
    no_tags = swe([], "Machine learning with PyTorch and LLMs. REST APIs on PostgreSQL.")
    assert no_tags.category is None and no_tags.generic_swe and not no_tags.rejected


def test_generic_swe_still_checked_for_years_and_location(rules, now):
    def swe(description="", location="Worldwide"):
        job = make_job(now, "Software Engineer", description).model_copy(update={"location_raw": location})
        return evaluate(rules, job, now)

    assert "3+ years" in swe("3+ years of experience.").reasons[-1]
    assert "location excludes Egypt" in swe(location="USA Only").reasons[-1]
    assert not swe().rejected


def test_company_name_never_decides(rules, now):
    def job(title, company, tags=()):
        j = make_job(now, title).model_copy(update={"company": company, "tags": list(tags)})
        return evaluate(rules, j, now)

    assert job("Backend Engineer - Acme AI", "Acme AI").category == "backend"
    assert job("Software Engineer, Acme AI", "Acme AI").category is None      # "AI" only from company
    assert job("Software Engineer", "Ritual AI", ["Ritual-AI-Engineering"]).category is None
    assert job("Backend Engineer", "Lead Bank").category == "backend"           # "Lead" is the company
    assert job("Junior Backend Engineer (Expert.ai)", "Expert.ai").category == "backend"
    assert job("Machine Learning Engineer", "MLabs Inc.").category == "ai"      # real AI title still wins


def test_stretch_title_kept_but_penalized(rules, now):
    plain = evaluate(rules, make_job(now, "LLM Engineer"), now)
    stretch = evaluate(rules, make_job(now, "LLM Engineer II"), now)
    assert stretch.category == "ai" and stretch.stretch
    assert stretch.rule_score == plain.rule_score - 2


def test_part_time_rejected(rules, now):
    cand = evaluate(rules, make_job(now, "Backend Developer", employment="Part Time"), now)
    assert cand.rejected and "employment type" in cand.reasons[0]


def test_rule_score_rewards_junior_skills_and_freshness(rules, now):
    strong = evaluate(rules, make_job(now, "Junior Backend Engineer", "Python, FastAPI, Docker", days=1), now)
    weak = evaluate(rules, make_job(now, "Backend Engineer", "Ruby on Rails", days=20), now)
    assert strong.matched_skills == ["python", "fastapi", "docker"]
    assert strong.rule_score == 2 + 3 + 3
    assert weak.rule_score == 0


# ---- M4 rules ---------------------------------------------------------------



@pytest.mark.parametrize(
    "text, expected",
    [
        ("3+ years of experience with Python.", 3),
        ("2-4 years of professional experience.", 2),
        ("At least three years of hands-on experience.", 3),
        ("0-2 years of experience is fine.", 0),
        ("1 year of industry experience.", 1),
        ("5+ years of Python experience; 1 year of AWS experience.", 5),
        ("Minimum of 3 yrs experience in backend development.", 3),
        ("We were founded 10 years ago.\nNo experience required.", None),
        ("Experience with Docker is a plus.", None),
        ("", None),
        # No "experience" in the sentence, but the phrasing is a requirement:
        ("3\u20135+ years in a business systems engineering role", 3),
        ("2\u20134 years backend software development in production environments", 2),
        ("5 years of Python and Django.", 5),
        ("At least two years building REST APIs.", 2),
        ("4+ years with Kubernetes", 4),
        ("Minimum of 3 years using Go.", 3),
        ("More than 3 years of Python.", 3),
        ("Python: 2 years. Go: 6+ years.", 6),            # largest number found
        # Company history never counts:
        ("We were founded 10 years ago and are growing.", None),
        ("Over 10 years of history serving banks.", None),
        ("For the past 12 years we have built payment tools.", None),
        ("Join a company with 8 years of growth.", None),
        ("Our 5 year anniversary is next month.", None),
        ("Paid sabbatical after four years of service.", None),
        ("Equity vests over 4 years with a 1 year cliff.", None),
        ("Get a sabbatical every 5 years.", None),
        ("Over 3 years of experience with Go.", 3),          # "over N years" is still a requirement
    ],
)
def test_years_required(text, expected):
    assert years_required(text) == expected


def _loc(rules, now, location, description=""):
    return classify_location(rules, make_job(now, "Backend Engineer", description).model_copy(
        update={"location_raw": location}))[0]


@pytest.mark.parametrize(
    "location, expected",
    [
        ("Worldwide", "worldwide"),
        ("Anywhere in the World", "worldwide"),
        ("Anywhere", "worldwide"),
        ("Global", "worldwide"),
        ("Internationally located (not in the US, CA, UK, NZ, or AU)", "worldwide"),
        ("Worldwide (no country restriction listed)", "worldwide"),
        ("Egypt, Saudi Arabia", "includes_egypt"),
        ("EMEA", "includes_egypt"),
        ("MENA", "includes_egypt"),
        ("Middle East", "includes_egypt"),
        ("Africa", "includes_egypt"),
        ("Time zone: CET (+/- 3 hours)", "timezone_fit"),
        ("UTC+2", "timezone_fit"),
        ("CET timezone", "timezone_fit"),
        ("European time zones", "timezone_fit"),
        ("Full Remote, European Timezones Only (UTC\u22121 to UTC+3)", "timezone_fit"),
        ("Remote (UTC-8 to UTC-5)", "excludes_egypt"),
        ("Remote", "unknown"),
        ("", "unknown"),
        ("Remoto", "unknown"),
        ("USA Only", "excludes_egypt"),
        ("USA", "excludes_egypt"),
        ("Remote - US", "excludes_egypt"),
        ("Europe", "excludes_egypt"),
        ("Americas, Europe, Israel", "excludes_egypt"),
        ("Anywhere in India", "excludes_egypt"),
        ("Philippines, Guatemala, Nicaragua, South Africa", "excludes_egypt"),
        ("Berlin", "excludes_egypt"),
    ],
)
def test_location_classes(rules, now, location, expected):
    assert _loc(rules, now, location) == expected


def _title_loc(rules, now, title, location, description=""):
    job = make_job(now, title, description)
    job.location_raw = location
    return classify_location(rules, job)


@pytest.mark.parametrize("title, location", [
    ("Open-Source Machine Learning Engineer - EMEA Remote", "Remote; Paris, France"),   # real Hugging Face listing
    ("Backend Engineer (Remote - Africa)", "Lagos"),
    ("Software Engineer, Middle East", "Dubai"),
    ("ML Engineer, MENA", "Remote"),
    ("Platform Engineer - EMEA", "Time zone: CET"),
])
def test_region_in_the_title_counts_when_the_field_only_lists_places(rules, now, title, location):
    assert _title_loc(rules, now, title, location)[0] == "includes_egypt"
    assert _title_loc(rules, now, title, location)[1].startswith(TITLE_REGION)
    cand = evaluate(rules, make_job(now, title).model_copy(update={"location_raw": location}), now)
    assert not cand.rejected and cand.location_class == "includes_egypt"


@pytest.mark.parametrize("title, location, description", [
    ("ML Engineer - EMEA Remote", "France only", ""),                          # restricting words in the field
    ("Backend Engineer, EMEA", "Remote - must reside in Germany", ""),
    ("Backend Engineer, EMEA", "UK residents; London", ""),
    ("Backend Engineer, EMEA", "Paris, France", "Candidates must be located in the EU."),   # description red flag
    ("Backend Engineer, EMEA", "Paris, France", "Working hours UTC-8 to UTC-5."),           # timezone misses Cairo
    ("Backend Engineer - South Africa", "Cape Town", ""),                      # "South Africa" is not Africa
    ("Global Backend Engineer", "Berlin", ""),                                  # "Global" in a title is not a region
])
def test_title_region_never_overrides_an_exclusion(rules, now, title, location, description):
    assert _title_loc(rules, now, title, location, description)[0] == "excludes_egypt"


def test_worldwide_field_stays_worldwide_with_a_region_title(rules, now):
    assert _title_loc(rules, now, "Backend Engineer - EMEA", "Worldwide")[0] == "worldwide"


@pytest.mark.parametrize(
    "description",
    [
        "Candidates must be located in the US.",
        "You must be authorized to work in the United States.",
        "This is a W-2 position.",
        "Active security clearance required.",
        "Open to U.S. citizens only.",
        "You need the right to work in the UK.",
    ],
)
def test_red_flags_override_worldwide_and_unknown(rules, now, description):
    assert _loc(rules, now, "Worldwide", description) == "excludes_egypt"
    assert _loc(rules, now, "Remote", description) == "excludes_egypt"


def test_explicit_egypt_location_ignores_description_red_flags(rules, now):
    assert _loc(rules, now, "Egypt, EMEA", "US applicants must be authorized to work in the US.") == "includes_egypt"


def test_rejections_and_labels(rules, now):
    def ev(title="Junior Backend Engineer", description="", location="Worldwide", seniority="", employment="Full Time"):
        j = make_job(now, title, description, employment=employment).model_copy(
            update={"location_raw": location, "seniority_raw": seniority})
        return evaluate(rules, j, now)

    assert ev(description="3+ years of experience required.").reasons[-1] == (
        "asks for 3+ years of experience: '3+ years of experience required.'")
    assert ev(description="This is an unpaid internship.").reasons[-1].startswith("unpaid")
    assert not ev(description="Paid time off and unpaid leave available.").rejected
    assert ev(location="USA Only").reasons[-1].startswith("location excludes Egypt")
    weak = ev(seniority="Senior")
    assert not weak.rejected and weak.reasons[-1] == "seniority field 'Senior' (weak signal, LLM decides)"
    assert weak.rule_score == ev().rule_score - 2
    assert not ev(seniority="Entry-level, Mid-level").rejected
    assert ev(employment="Part-Time, Freelance").rejected
    assert not ev(employment="Full-Time, Part-Time").rejected

    stretch = ev(description="2 years of experience preferred.", location="Remote", seniority="Midweight")
    assert not stretch.rejected and stretch.stretch and stretch.stretch_title and stretch.min_years == 2
    assert stretch.location_class == "unknown"           # labels are assigned by the ladder (select.py)
    eligible = ev(description="0-2 years of experience.")
    assert not eligible.stretch and eligible.location_class == "worldwide" and eligible.min_years == 0


# ---- review round 2026-10-09 ----------------------------------------------------

def test_blocked_company_and_new_excluded_words(rules, now):
    blocked = evaluate(rules, make_job(now, "AI Engineer").model_copy(update={"company": "Your Personal AI"}), now)
    assert blocked.reasons == ["blocked company 'Your Personal AI'"]
    for title in ("Video Study Participant", "AI Security Research Study", "Junior Backend Developer - Future Position"):
        assert evaluate(rules, make_job(now, title), now).reasons[0].startswith("excluded title word")


@pytest.mark.parametrize("title", ["Research Intern", "ML Research Engineer", "Research Scientist, NLP"])
def test_research_titles_go_to_llm_bucketing(rules, now, title):
    cand = evaluate(rules, make_job(now, title).model_copy(update={"location_raw": "Worldwide"}), now)
    assert cand.generic_swe and cand.category is None and not cand.rejected
    assert cand.reasons[0] == "research title (bucket from LLM)"


def test_salary_above_threshold_is_rejected_before_the_llm(settings, now):
    rules = Rules(settings.keywords, high_salary_usd=100_000)
    def ev(salary):
        return evaluate(rules, make_job(now, "AI Engineer").model_copy(
            update={"salary_text": salary, "location_raw": "Worldwide"}), now)
    assert ev("USD 150,000-250,000 / year").reasons[-1] == "senior (salary): pays at least USD 150,000 a year"
    assert not ev("USD 90,000-130,000 / year").rejected      # the bottom of the range is what counts
    assert not ev("EUR 150,000").rejected                    # not USD: left to the LLM rubric
    assert not ev("").rejected


# ---- review round 2 (items 7, 10, 11) ------------------------------------------

def test_explicit_country_list_on_another_listing_wins(rules, now):
    job = make_job(now, "Full-stack Engineer - Creative Agents").model_copy(update={"location_raw": "Remote"})
    siblings = [("Jobicy", "Bulgaria,  Germany,  Ireland,  Netherlands,  Poland,  Portugal,  Spain,  UK,  USA")]
    cand = evaluate(rules, job, now, siblings)
    assert cand.rejected and cand.reasons[-1].startswith("another listing of this job (Jobicy) restricts location")
    assert not evaluate(rules, job, now, [("Himalayas", "Remote"), ("WWR", "Worldwide")]).rejected


def test_sibling_listings_group_by_company_and_core_title(now):
    from jobdigest.dedupe import sibling_listings
    def j(title, company, source, location):
        return make_job(now, title).model_copy(update={"company": company, "source": source, "location_raw": location,
                                                        "source_job_id": f"{source}-{title}"})
    a = j("Full-stack Engineer - Creative Agents", "ElevenLabs", "Arbeitnow", "Remote")
    b = j("Full-Stack Engineer (Back-End Leaning)", "ElevenLabs", "Jobicy", "Bulgaria, USA")
    c = j("Applied AI Engineer", "ElevenLabs", "Arbeitnow", "Remote")
    same_text = "Build creative agent tools with React and Python. Own features end to end with a small team."
    a = a.model_copy(update={"description_text": same_text})
    b = b.model_copy(update={"description_text": same_text + " Benefits apply."})
    siblings = sibling_listings([a, b, c])
    assert siblings[id(a)] == [("Jobicy", "Bulgaria, USA")] and siblings[id(c)] == []


def test_unrelated_generic_title_roles_at_one_company_do_not_merge(rules, now):
    from jobdigest.dedupe import sibling_listings
    def j(title, location, description):
        return make_job(now, title, description).model_copy(update={
            "company": "LiveKit", "source": "Ashby", "location_raw": location, "source_job_id": title})
    agents = j("Software Engineer, Agents", "North America / APJ / EMEA",
               "Build the voice agents framework in Python and TypeScript for real-time conversations.")
    dist = j("Software Engineer, Distributed Systems", "USA",
             "Scale our global media routing mesh in Go across many data centers and regions.")
    assert sibling_listings([agents, dist]) == {id(agents): [], id(dist): []}
    assert not evaluate(rules, agents, now, sibling_listings([agents, dist])[id(agents)]).rejected


def test_specific_core_title_merges_without_matching_text(now):
    from jobdigest.dedupe import sibling_listings
    a = make_job(now, "Applied AI Engineer", "Agents.").model_copy(update={"company": "ElevenLabs", "location_raw": "Remote"})
    b = make_job(now, "Applied AI Engineer - GTM", "Different words entirely here.").model_copy(update={
        "company": "ElevenLabs", "source": "Jobicy", "location_raw": "USA", "source_job_id": "b"})
    assert sibling_listings([a, b])[id(a)] == [("Jobicy", "USA")]


@pytest.mark.parametrize("title, tags, routed", [
    ("Junior Data Scientist, AI", [], True),
    ("Data Scientist", ["Machine-Learning"], True),
    ("Junior Data Scientist", [], False),
    ("Python Developer", [], True),
    ("Golang Engineer", [], True),
    ("Go Developer", [], True),
    (".NET Developer", [], True),
    ("Ruby on Rails Engineer", [], True),
    ("PHP Developer", [], True),
    ("Node.js Engineer", [], True),
    ("Senior Python Developer", [], False),        # senior titles are still rejected first
    ("Go-to-Market Engineer", [], False),
])
def test_llm_routing_for_data_science_and_language_titles(rules, now, title, tags, routed):
    cand = evaluate(rules, make_job(now, title).model_copy(update={"tags": tags, "location_raw": "Worldwide"}), now)
    assert (cand.generic_swe and not cand.rejected) is routed


def test_european_timezone_restriction_is_a_timezone_fit(rules, now):
    job = make_job(now, "Backend Developer (Go) \u2014 Full Remote, European Timezones Only (UTC\u22121 to UTC+3)").model_copy(
        update={"location_raw": "Remote"})
    cand = evaluate(rules, job, now)
    assert cand.location_class == "timezone_fit" and cand.location_evidence == "UTC\u22121 to UTC+3"
    us_only = make_job(now, "Backend Developer", "Work hours UTC-8 to UTC-5.").model_copy(update={"location_raw": "Remote"})
    assert evaluate(rules, us_only, now).reasons[-1] == "location excludes Egypt: 'timezone UTC-8 to UTC-5 does not cover Cairo'"
