import json
import xml.etree.ElementTree as ET

import httpx
import pytest

from conftest import FIXTURES
from jobdigest.http import make_client
from jobdigest.sources import REGISTRY, arbeitnow, build_sources, jobicy, remoteok, remotive, weworkremotely, workingnomads
from jobdigest.sources.himalayas import HimalayasSource, parse_job


def test_parse_job_fields(himalayas_pages):
    raw = himalayas_pages["worldwide"]["jobs"][1]
    job = parse_job(raw)
    assert job.source == "Himalayas"
    assert job.title == "Junior Backend Engineer (Remote)"
    assert job.apply_url == raw["applicationLink"]
    assert job.location_raw.startswith("Worldwide")
    assert job.salary_text == "USD 40,000-55,000 / annual"
    assert "FastAPI" in job.description_text
    assert job.posted_at.tzinfo is not None


def test_parse_job_location_and_timezones(himalayas_pages):
    ml = parse_job(himalayas_pages["worldwide"]["jobs"][0])
    fullstack = parse_job(himalayas_pages["egypt"]["jobs"][3])
    assert ml.timezone_raw == "UTC+0 to UTC+3"
    assert fullstack.location_raw == "Egypt, Saudi Arabia"


def test_fetch_merges_queries_dedupes_and_drops_stale(settings, himalayas_transport, now):
    source = HimalayasSource(settings.sources["himalayas"], settings.http, make_client(transport=himalayas_transport),
                             settings.max_age_days, now=now, sleep=lambda s: None)
    jobs = source.fetch()
    titles = [j.title for j in jobs]
    assert titles.count("Junior Backend Engineer (Remote)") == 1   # in both queries
    assert "AI Engineer" not in titles                              # 45 days old
    assert len(jobs) == 6 + 5 - 1 - 1
    # Short first page stops paging: exactly one request per query.
    assert len(himalayas_transport.calls) == 2
    assert {c.params.get("seniority") for c in himalayas_transport.calls} == {"Entry-level"}


def test_fetch_stops_when_page_is_all_stale(settings, himalayas_pages, now):
    stale = [j for j in himalayas_pages["worldwide"]["jobs"] if j["title"] == "AI Engineer"] * 20
    calls = []

    def handler(request):
        calls.append(request.url)
        return httpx.Response(200, json={"limit": 20, "jobs": stale})

    cfg = settings.sources["himalayas"].model_copy(update={"queries": [{"seniority": "Entry-level"}]})
    source = HimalayasSource(cfg, settings.http, make_client(transport=httpx.MockTransport(handler)),
                             settings.max_age_days, now=now, sleep=lambda s: None)
    assert source.fetch() == []
    assert len(calls) == 1


def test_fetch_retries_on_429(settings, himalayas_pages, now):
    responses = iter([httpx.Response(429, headers={"Retry-After": "0"}), httpx.Response(200, json=himalayas_pages["egypt"])])
    cfg = settings.sources["himalayas"].model_copy(update={"queries": [{"country": "Egypt"}]})
    client = make_client(transport=httpx.MockTransport(lambda request: next(responses)))
    jobs = HimalayasSource(cfg, settings.http, client, settings.max_age_days, now=now, sleep=lambda s: None).fetch()
    assert len(jobs) == 5


# ---- M3 sources -------------------------------------------------------------


def _load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_remotive_parse():
    job = remotive.parse_job(_load("remotive.json")["jobs"][0])
    assert (job.source, job.title, job.company) == ("Remotive", "Junior ML Engineer", "Delta AI")
    assert job.location_raw == "Worldwide" and job.employment_type_raw == "full time"
    assert job.posted_at.tzinfo is not None and job.salary_text == "$40k - $60k"


def test_remoteok_skips_legal_notice_and_keeps_direct_apply_link():
    raws = _load("remoteok.json")
    assert remoteok.parse_job(raws[0]) is None
    job = remoteok.parse_job(raws[1])
    assert job.title == "Python Backend Developer"
    assert job.apply_url == "https://jobs.lever.co/epsilon/201"
    assert job.listing_url.startswith("https://remoteOK.com/")


def test_jobicy_parse_structured_level_and_salary():
    job = jobicy.parse_job(_load("jobicy.json")["jobs"][1])
    assert job.seniority_raw == "Entry-Level, Junior" and job.location_raw == "Anywhere"
    assert job.employment_type_raw == "Full-Time" and job.salary_text == "USD 30,000-45,000 / yearly"


def test_wwr_splits_company_and_uses_country_list_without_flags():
    items = list(ET.fromstring((FIXTURES / "weworkremotely.xml").read_text(encoding="utf-8")).iter("item"))
    job = weworkremotely.parse_item(items[0])
    assert (job.company, job.title) == ("Omicron", "Junior Python Developer")
    assert job.location_raw == "Egypt, Saudi Arabia, United Arab Emirates"
    assert "Django" in job.tags and "Back-End Programming" in job.tags


def test_workingnomads_parse():
    job = workingnomads.parse_job(_load("workingnomads.json")[0])
    assert job.location_raw == "Time zone: CET (+/- 3 hours)" and job.tags == ["python", "llm", "Development"]
    assert job.posted_at.isoformat() == "2026-10-04T10:00:00+00:00"


def test_arbeitnow_drops_non_remote():
    raws = _load("arbeitnow.json")["data"]
    assert arbeitnow.parse_job(raws[0]) is None
    assert arbeitnow.parse_job(raws[1]).location_raw == "Berlin"


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_source_fetches_from_fixtures(settings, all_sources_transport, now, name):
    settings.sources = {name: settings.sources[name]}
    (source,) = build_sources(settings, make_client(transport=all_sources_transport), now=now)
    jobs = source.fetch()
    assert jobs and all(j.source == source.label for j in jobs)
    assert len({j.source_job_id for j in jobs}) == len(jobs)  # no duplicates within a source


def test_malformed_item_is_skipped_not_fatal(settings, now):
    good = _load("remotive.json")["jobs"][0]
    payload = {"jobs": [{"id": 1, "title": "broken"}, good]}  # first item lacks url/publication_date
    client = make_client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)))
    source = REGISTRY["remotive"](settings.sources["remotive"], settings.http, client, 30, now=now)
    assert [j.title for j in source.fetch()] == ["Junior ML Engineer"]


def test_unknown_source_in_settings_is_an_error(settings, now):
    settings.sources["linkedin"] = settings.sources["remoteok"]
    with pytest.raises(ValueError, match="linkedin"):
        build_sources(settings, make_client(), now=now)
