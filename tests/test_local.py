"""The "In Egypt" section (settings.yaml `local`): Egypt place parsing, the Lever parser, workplace fields,
the local section's selection, caps and labels, email and PDF text, weekly status and the off switch."""
import csv
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from conftest import FIXTURES, make_assessment
from jobdigest import alerts, cli, mailer, pdf, pipeline, state
from jobdigest.config import CompanyCooldown, SelectionSettings
from jobdigest.filters import EGYPT_PLACES, Rules, classify_location_text, egypt_city, evaluate, is_local
from jobdigest.http import make_client
from jobdigest.models import Candidate, Job
from jobdigest.select import LOCAL, choose, local_label, prepare
from jobdigest.sources import build_sources
from jobdigest.sources.ats import BoardSource, GreenhouseSource, LeverSource, workplace_from_text

HOST_FIXTURES = {"api.lever.co": "lever_klivvr.json", "boards-api.greenhouse.io": "greenhouse_tamara.json",
                 "api.ashbyhq.com": "ashby_thndr.json"}


def local_transport():
    calls = []

    def handler(request):
        calls.append(request.url.host)
        return httpx.Response(200, content=(FIXTURES / HOST_FIXTURES[request.url.host]).read_bytes())
    transport = httpx.MockTransport(handler)
    transport.calls = calls
    return transport


def local_settings(settings, enabled=True):
    """Only company boards: Thndr (existing remote board) plus local-only Klivvr (Lever) and Tamara (Greenhouse)."""
    BoardSource._requests_per_ats.clear()
    for name, cfg in settings.sources.items():
        cfg.enabled = name in ("greenhouse", "ashby", "lever")
        cfg.delay_seconds = 0
    settings.sources["greenhouse"].boards = {}
    settings.sources["ashby"].boards = {"thndr": "Thndr"}
    settings.sources["lever"].boards = {}
    settings.local.enabled = enabled
    settings.local.boards = {"lever": {"klivvr": "Klivvr"}, "greenhouse": {"tamara": "Tamara"}}
    return settings


def run(settings, tmp_path, now, llm, mode="dry-run", send_fn=None, transport=None):
    return pipeline.run(settings, mode, tmp_path / "out", tmp_path / "state",
                        client=make_client(transport=transport or local_transport()), now=now,
                        send_fn=send_fn or (lambda msg: None), scorer_factory=llm.factory)


def rows(tmp_path, day="2026-10-05"):
    with (tmp_path / "out" / day / "candidates.csv").open(encoding="utf-8") as f:
        return {(r["company"], r["title"]): r for r in csv.DictReader(f)}


@pytest.fixture
def llm(fake_llm):
    fake_llm.overrides.update({"Backend Engineer II": {"seniority": "mid"},
                               "Junior Backend Engineer": {"fit_score": 82},   # Klivvr's best local role
                               "Backend Developer": {"fit_score": 55}})
    return fake_llm


# ---- Egypt places ---------------------------------------------------------------

@pytest.mark.parametrize("text, city", [
    ("Cairo, Egypt", "Cairo"), ("Mohandeseen, Giza; EG", "Giza"), ("One Kattameya, Cairo; EG", "Cairo"),
    ("Maadi", "Cairo"), ("Sheikh Zayed", "Giza"), ("6th of October City", "Giza"), ("Egypt", "Egypt"),
    ("EG", "Egypt"), ("Alexandria, Egypt", "Alexandria"), ("Alexandria; EG", "Alexandria"),
    ("Alexandria, VA", None), ("Alexandria", None), ("Berlin, Germany", None), ("e.g. anywhere", None),
    ("Remote (eg)", None), ("Pegasus", None),
])
def test_egypt_places_and_city_labels(text, city):
    assert egypt_city(text) == city
    assert bool(EGYPT_PLACES.search(text)) == (city is not None)


def test_giza_and_eg_count_as_includes_egypt(settings):
    rules = Rules(settings.keywords)
    assert classify_location_text(rules, "Mohandeseen, Giza; EG")[0] == "includes_egypt"
    assert classify_location_text(rules, "Alexandria, VA")[0] == "excludes_egypt"


def _job(location, workplace, title="Junior Backend Engineer", **kw):
    return Job(source="t", source_job_id=title + location, title=title, company="Acme", listing_url="https://x.test/a",
               apply_url="https://x.test/a", posted_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
               location_raw=location, workplace=workplace, **kw)


@pytest.mark.parametrize("location, workplace, local", [
    ("Cairo, Egypt", "onsite", True), ("Mohandeseen, Giza; EG", "hybrid", True),
    ("Egypt", "remote", False), ("Cairo, Egypt", "", False), ("Berlin", "hybrid", False),
])
def test_local_means_onsite_or_hybrid_in_egypt(location, workplace, local):
    assert is_local(_job(location, workplace)) is local


def test_onsite_giza_passes_the_rules_and_onsite_abroad_is_still_rejected(settings, now):
    rules = Rules(settings.keywords)
    giza = evaluate(rules, _job("Mohandeseen, Giza; EG", "onsite"), now)
    assert not giza.rejected and giza.local and giza.location_class == "includes_egypt"
    berlin = evaluate(rules, _job("Berlin", "onsite"), now)
    assert berlin.rejected


# ---- parsers ----------------------------------------------------------------------

def test_lever_parser_reads_workplace_dates_location_and_salary(settings, now):
    settings = local_settings(settings)
    (source,) = [s for s in build_sources(settings, make_client(transport=local_transport()), now=now)
                 if isinstance(s, LeverSource)]
    jobs = {j.title: j for j in source.fetch()}
    junior = jobs["Junior Backend Engineer"]
    assert junior.company == "Klivvr" and junior.source == "Klivvr (Lever)" and junior.direct_apply
    assert junior.workplace == "hybrid" and junior.location_raw == "One Kattameya, Cairo; EG"
    assert junior.posted_at == datetime(2026, 10, 1, 9, tzinfo=timezone.utc)          # createdAt is milliseconds
    assert junior.apply_url.endswith("/apply") and junior.employment_type_raw == "Full-time"
    assert junior.salary_text == "EGP 30,000-45,000 / per month" and "Requirements" in junior.description_text
    assert jobs["DevOps Engineer"].workplace == "onsite"
    assert jobs["Backend Developer"].workplace == "onsite"    # "unspecified": the description says on-site (Egypt)


def test_every_board_parser_sets_workplace(settings, now):
    settings = local_settings(settings)
    for source in build_sources(settings, make_client(transport=local_transport()), now=now):
        assert all(j.workplace in ("remote", "hybrid", "onsite", "") for j in source.fetch())
    tamara = {j.title: j for s in build_sources(settings, make_client(transport=local_transport()), now=now)
              if isinstance(s, GreenhouseSource) for j in s.fetch()}
    assert tamara["Backend Engineer II"].workplace == "onsite"     # description read: the location is in Egypt
    assert tamara["Junior API Developer"].workplace == "remote"
    assert tamara["Junior Backend Engineer"].workplace == ""      # Berlin: the description is not read


def test_workplace_from_text_reads_the_description_only_in_egypt():
    assert workplace_from_text("Remote - United States", "hybrid") == "remote"
    assert workplace_from_text("San Francisco (Hybrid)") == "hybrid"
    assert workplace_from_text("London", "Hybrid, in the office") == ""
    assert workplace_from_text("Cairo, Egypt", "Hybrid, three days in the office") == "hybrid"


def test_local_boards_are_fetched_only_when_enabled_and_cooldowns_still_apply(settings, now):
    off = [s.label for s in build_sources(local_settings(settings, enabled=False), make_client(), now=now)]
    assert off == ["Thndr (Ashby)"]
    settings = local_settings(settings)
    on = {s.label: s.local for s in build_sources(settings, make_client(), now=now)}
    assert on == {"Tamara (Greenhouse)": True, "Thndr (Ashby)": False, "Klivvr (Lever)": True}
    settings.company_cooldowns = [CompanyCooldown(company="Klivvr", until="2027-01-01")]
    assert "Klivvr (Lever)" not in [s.label for s in build_sources(settings, make_client(), now=now)]


# ---- selection ----------------------------------------------------------------------

def test_off_switch_leaves_the_digest_unchanged(settings, tmp_path, now, llm):
    transport = local_transport()
    result = run(local_settings(settings, enabled=False), tmp_path, now, llm, transport=transport)
    assert "api.lever.co" not in transport.calls and "boards-api.greenhouse.io" not in transport.calls
    assert set(result["selected"]) == {"ai", "backend"} and "local" not in result
    thndr = rows(tmp_path)[("Thndr", "Junior Backend Engineer")]
    assert thndr["selected"] and thndr["labels"] == ""                     # Cairo hybrid stays a remote pick
    assert "local_sent" not in result["llm"]
    assert all(r.get("local") is False for r in state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE))


def test_local_section_picks_up_to_two_one_per_company_with_labels(settings, tmp_path, now, llm):
    result = run(local_settings(settings), tmp_path, now, llm)
    r = rows(tmp_path)
    local = {(r_["company"], r_["title"]) for r_ in r.values() if r_["selected"] and r_["labels"].startswith("Local:")}
    assert local == {("Thndr", "Junior Backend Engineer"), ("Klivvr", "Junior Backend Engineer")}
    assert len(result["selected"]["local"]) == 2 and result["local"]["selected"] == 2
    assert r[("Klivvr", "Junior Backend Engineer")]["labels"] == "Local: Cairo, hybrid"
    assert r[("Klivvr", "Junior Backend Engineer")]["eligibility"] == "egypt_explicit"   # verified Egypt eligibility
    assert not r[("Klivvr", "DevOps Engineer")]["selected"]                 # one job per company
    assert r[("Klivvr", "Senior Backend Engineer")]["rejected"]
    remote = r[("Tamara", "Junior API Developer")]                         # remote in Egypt: the remote section
    assert remote["selected"] and remote["labels"] == "" and remote["id"] in result["selected"]["backend"]
    assert ("Klivvr", "Junior Platform Engineer") not in r                  # 2025 posting on a local-only board
    assert result["sources"]["Klivvr (Lever)"]["fetched"] - result["sources"]["Klivvr (Lever)"]["fresh"] == 1


def test_local_mid_level_role_is_a_stretch_pick(settings, tmp_path, now, llm):
    settings = local_settings(settings)
    settings.local.max_per_day = 3
    run(settings, tmp_path, now, llm)
    two = rows(tmp_path)[("Tamara", "Backend Engineer II")]
    # A mid-level assessment caps the fit at 59, so the pick also carries "Lower match" (2 relaxations, the max).
    assert two["selected"] and two["labels"] == "Local: Cairo, on-site; Lower match; Stretch: mid level"


def test_mid_level_stays_rejected_for_remote_jobs_and_senior_or_three_years_for_local():
    sel = SelectionSettings()
    remote = Candidate(job=_job("Egypt", "remote", title="Backend Engineer II"), category="backend",
                       location_class="includes_egypt", stretch_title=True, stretch=True)
    remote.assessment = make_assessment(remote.job.id, "Backend Engineer II", seniority="mid")
    onsite = Candidate(job=_job("Cairo, Egypt", "onsite", title="Backend Engineer II"), category="backend",
                       location_class="includes_egypt", stretch_title=True, stretch=True, local=True)
    onsite.assessment = make_assessment(onsite.job.id, "Backend Engineer II", seniority="mid")
    kept = prepare([remote, onsite], {"backend": 2}, datetime(2026, 10, 5, tzinfo=timezone.utc), sel, local_mid=True)
    assert kept == [onsite] and remote.rejected
    senior = Candidate(job=_job("Cairo, Egypt", "onsite", title="Backend Engineer"), category="backend",
                       location_class="includes_egypt", local=True)
    senior.assessment = make_assessment(senior.job.id, "Backend Engineer", seniority="senior")
    years = Candidate(job=_job("Cairo, Egypt", "hybrid", title="Backend Engineer"), category="backend",
                      location_class="includes_egypt", local=True)
    years.assessment = make_assessment(years.job.id, "Backend Engineer", min_years_required=3)
    assert prepare([senior, years], {"backend": 2}, datetime(2026, 10, 5, tzinfo=timezone.utc), sel,
                   local_mid=True) == []


def test_remote_slots_skip_a_local_picks_company():
    sel = SelectionSettings()
    day = datetime(2026, 10, 5, tzinfo=timezone.utc)

    def cand(title, location, workplace, company, local):
        c = Candidate(job=_job(location, workplace, title=title), category="backend",
                      location_class="includes_egypt", local=local)
        c.job.company = company
        c.assessment = make_assessment(c.job.id, title, eligibility="egypt_explicit", eligibility_evidence="")
        return c
    pool = [cand("Junior Backend Engineer", "Cairo, Egypt", "hybrid", "Acme", True),
            cand("Junior API Developer", "Egypt", "remote", "Acme", False),
            cand("Junior Django Developer", "Egypt", "remote", "Other", False),
            cand("Junior FastAPI Developer", "Egypt", "remote", "Third", False)]
    admissible = prepare(pool, {"backend": 2}, day, sel, local_mid=True)
    picked, _ = choose(admissible, {"backend": 2}, day, sel, local_cap=2)
    assert [c.job.title for c in picked[LOCAL]] == ["Junior Backend Engineer"]
    assert {c.job.company for c in picked["backend"]} == {"Other", "Third"}       # Acme already has a pick
    assert local_label(picked[LOCAL][0]) == "Local: Cairo, hybrid"
    picked, _ = choose(admissible, {"backend": 2}, day, sel)                    # off: no local section
    assert LOCAL not in picked


def test_local_jobs_have_their_own_llm_cap(settings, tmp_path, now, llm):
    settings = local_settings(settings)
    settings.local.max_llm_per_day = 1
    result = run(settings, tmp_path, now, llm)
    assert result["llm"]["local_sent"] == 1
    assert result["llm"]["board_sent"] == 1              # Tamara's remote API job (Berlin fails the rules)
    r = rows(tmp_path)
    assert r[("Klivvr", "Junior Backend Engineer")]["llm_status"] in ("scored", "deferred")
    assert sum(1 for x in r.values() if "daily local LLM cap" in x["reasons"]) >= 2
    cache = state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE)
    assert sum(1 for row in cache if row["local"]) == 1


def test_old_local_job_on_an_existing_board_is_dropped(settings, tmp_path, llm):
    later = datetime(2026, 12, 10, 9, tzinfo=timezone.utc)      # Thndr's job is from 2026-10-03: 68 days
    run(local_settings(settings), tmp_path, later, llm)
    thndr = rows(tmp_path, "2026-12-10")[("Thndr", "Junior Backend Engineer")]
    assert thndr["rejected"] and "local posting older than 60 days" in thndr["reasons"]
    assert alerts.rejection_category(thndr["reasons"].split("; ")) == "stale"


# ---- send: sent.jsonl, subject, history -------------------------------------------------

@pytest.fixture
def send_env(monkeypatch):
    for var in ("GMAIL_ADDRESS", "DIGEST_TO", "GMAIL_APP_PASSWORD"):
        monkeypatch.setenv(var, "me@gmail.com")


def test_send_records_sections_and_already_sent_local_jobs_are_not_repeated(settings, tmp_path, now, llm, send_env):
    sent = []
    run(local_settings(settings), tmp_path, now, llm, mode="send", send_fn=sent.append)
    assert sent[0]["Subject"] == "Job digest 2026-10-05: 2 in Egypt + 1 remote"
    body = sent[0].get_body().get_content() if sent[0].is_multipart() else sent[0].get_content()
    assert "[In Egypt] Junior Backend Engineer at Klivvr (Local: Cairo, hybrid)" in body
    rows_ = state.read_jsonl(tmp_path / "state" / state.SENT)
    assert sorted(r["section"] for r in rows_) == ["local", "local", "remote"]
    assert {r["category"] for r in rows_ if r["section"] == "local"} == {"backend"}
    run(local_settings(settings), tmp_path, now + timedelta(days=1), llm, mode="send", send_fn=sent.append)
    again = rows(tmp_path, "2026-10-06")[("Klivvr", "Junior Backend Engineer")]
    assert again["rejected"] and again["reasons"].startswith("already sent")


def _pick(title, company="Acme", category="backend", location="Cairo, Egypt", workplace="hybrid"):
    job = _job(location, workplace, title=title)
    job.company = company
    return Candidate(job=job, category=category, selected=True, local=workplace != "remote")


@pytest.mark.parametrize("picked, subject, lines", [
    ({"local": [_pick("Junior Backend Engineer")], "ai": [], "backend": [_pick("Junior API Developer", "B", workplace="remote")]},
     "Job digest 2026-10-05: 1 in Egypt + 1 remote", ["[In Egypt] Junior Backend Engineer", "[Backend] Junior API Developer"]),
    ({"local": [_pick("Junior Backend Engineer")], "ai": [], "backend": []},
     "Job digest 2026-10-05: 1 in Egypt + 0 remote", ["No remote picks today."]),
    ({"local": [], "ai": [], "backend": [_pick("Junior API Developer", workplace="remote")]},
     "Job digest 2026-10-05: 0 in Egypt + 1 remote", ["No new roles in Egypt today."]),
    ({"ai": [], "backend": [_pick("Junior API Developer", workplace="remote")]},
     "Job digest 2026-10-05: 1 job (0 AI, 1 backend)", ["[Backend] Junior API Developer"]),   # local section off
])
def test_subject_and_body_for_each_day_type(tmp_path, picked, subject, lines):
    pdf_path = tmp_path / "d.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    msg = mailer.build_digest_message(picked, pdf_path, "2026-10-05", "a@x.test", "b@x.test")
    body = msg.get_body(("plain",)).get_content()
    assert msg["Subject"] == subject and all(line in body for line in lines)
    assert "\u2014" not in body + subject and "\u2013" not in body + subject


def test_pdf_has_an_in_egypt_section_first(now):
    from datetime import date
    local = _pick("Junior Backend Engineer")
    local.labels = ["Local: Cairo, hybrid"]
    html = pdf.render_html({"local": [local], "ai": [], "backend": []}, {"ai": 3, "backend": 2}, date(2026, 10, 5), now)
    assert html.index("In Egypt") < html.index("No remote picks today.") and "Local: Cairo, hybrid" in html
    assert "<h1>Job digest</h1>" in html and "\u2014" not in html
    only_remote = pdf.render_html({"local": [], "ai": [], "backend": [_pick("Junior API Developer", workplace="remote")]},
                                  {"ai": 3, "backend": 2}, date(2026, 10, 5), now)
    assert "No new roles in Egypt today." in only_remote and "No matching AI / ML jobs today." in only_remote
    off = pdf.render_html({"ai": [], "backend": []}, {"ai": 3, "backend": 2}, date(2026, 10, 5), now)
    assert "In Egypt" not in off and "<h1>Remote job digest</h1>" in off


# ---- weekly status ------------------------------------------------------------------------------

def test_weekly_status_has_local_and_remote_rows_and_short_days_count_remote_only():
    from datetime import date
    def day(d, local, remote, local_counts=True):
        r = {"run_id": f"2026101{d}T09", "digest_date": f"2026-10-1{d}", "mode": "send", "status": "ok",
             "qualifying": 9, "selected": {"ai": remote[:3], "backend": remote[3:]}}
        if local_counts:
            r["selected"]["local"] = local
            r["local"] = {"passed_rules": 4, "qualifying": 3, "selected": len(local)}
        return r
    runs = [day(0, ["l1", "l2"], ["a", "b", "c", "d", "e"]), day(1, ["l3"], ["a", "b"]), day(2, [], [], False)]
    text = alerts.weekly_text(runs, date(2026, 10, 12))
    assert "- 2026-10-10: 9 qualifying, 7 in the digest (2 in Egypt + 5 remote) (send)" in text
    assert "- in Egypt (2 days with the local section on): 8 passed rules, 6 qualifying, 3 in the digest" in text
    assert "- remote (same days): 12 qualifying, 7 in the digest" in text
    assert "short days: 6 of 7" in text                       # the full remote day is not short
    assert "in Egypt" not in alerts.weekly_text([day(2, [], [], False)], date(2026, 10, 12))


# ---- manual dry run switch -----------------------------------------------------------------------

def test_local_flag_is_for_dry_runs_only_and_never_writes_sent(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "--send", "--local"])
    seen = {}

    def fake_run(settings, mode, out, state_dir, **kw):
        seen.update(mode=mode, local=settings.local.enabled)
        return {"status": "ok"}
    monkeypatch.setattr(pipeline, "run", fake_run)
    cli.main(["run", "--dry-run", "--local", "--state", str(tmp_path / "state"), "--out", str(tmp_path / "out")])
    assert seen == {"mode": "dry-run", "local": True}
    assert not (tmp_path / "state" / state.SENT).exists()


def test_production_config_has_local_on_and_remote_mid_stretch_off():
    from conftest import ROOT
    from jobdigest.config import load_settings
    s = load_settings(ROOT / "config")
    assert s.local.enabled is True and s.selection.allow_mid_stretch is False
    assert s.local.max_per_day == 2 and s.local.max_llm_per_day == 5 and s.local.max_age_days == 60 and s.local.fit_floor == 40
    assert {k: v for k, v in s.local.boards.items() if k != "workable"} == {
        "lever": {"Yassir": "Yassir", "Bosta": "Bosta", "klivvr": "Klivvr", "incorta": "Incorta"},
        "ashby": {"chatbase": "Chatbase"}, "greenhouse": {"tamara": "Tamara"}}
    assert "thndr" in s.sources["ashby"].boards and s.sources["lever"].boards == {}


# ---- Workable (local boards only) ----------------------------------------------------------------

def workable_transport():
    """Serves the Workable fixture for the API and answers any other request (HEAD link checks) with 200.
    `.urls` records every URL requested."""
    urls = []

    def handler(request):
        urls.append(str(request.url))
        if request.url.path.startswith("/api/accounts/"):
            return httpx.Response(200, content=(FIXTURES / "workable_acme.json").read_bytes())
        return httpx.Response(200)
    transport = httpx.MockTransport(handler)
    transport.urls = urls
    return transport


def workable_settings(settings, enabled=True):
    settings = local_settings(settings, enabled)
    settings.sources["ashby"].boards = {}
    settings.sources["workable"].enabled = True
    settings.local.boards = {"workable": {"acme": "Acme"}}
    return settings


def test_workable_parser_sets_workplace_location_and_links(settings, now):
    settings = workable_settings(settings)
    transport = workable_transport()
    (source,) = build_sources(settings, make_client(transport=transport), now=now)
    assert source.label == "Acme (Workable)" and source.local
    jobs = {j.title: j for j in source.fetch()}
    assert transport.urls == ["https://www.workable.com/api/accounts/acme?details=true"]   # one request per board
    hybrid, onsite, remote = jobs["Junior Backend Engineer"], jobs["Junior AI Engineer"], jobs["Junior API Developer"]
    assert hybrid.workplace == "hybrid" and onsite.workplace == "onsite" and remote.workplace == "remote"
    assert hybrid.location_raw == "Cairo, Egypt" and onsite.location_raw == "Giza, Egypt"
    assert hybrid.posted_at == datetime(2026, 10, 2, tzinfo=timezone.utc) and hybrid.direct_apply
    assert hybrid.apply_url == "https://apply.workable.com/j/W1/apply" and hybrid.listing_url.endswith("/j/W1")
    assert hybrid.employment_type_raw == "Full-time" and hybrid.seniority_raw == "Entry level"
    assert "Python" in hybrid.description_text and hybrid.tags == ["Engineering", "Engineering"]
    assert is_local(hybrid) and is_local(onsite) and not is_local(remote)   # remote in Egypt stays remote


def test_workable_boards_are_not_fetched_while_local_is_off(settings, now):
    assert build_sources(workable_settings(settings, enabled=False), make_client(), now=now) == []


def test_workable_pipeline_never_requests_job_pages_and_remote_in_egypt_stays_remote(settings, tmp_path, now, llm):
    settings = workable_settings(settings)
    settings.links.enabled = True                       # the live link check runs, but skips workable.com
    transport = workable_transport()
    result = run(settings, tmp_path, now, llm, transport=transport)
    assert not [u for u in transport.urls if "/j/" in u or "jobs.workable.com" in u]
    assert all(u.startswith("https://www.workable.com/api/accounts/") for u in transport.urls)
    r = rows(tmp_path)
    local = [x for x in r.values() if x["selected"] and x["labels"].startswith("Local:")]
    assert len(local) == 1 and local[0]["company"] == "Acme"                      # one job per company
    api = r[("Acme", "Junior API Developer")]
    assert api["id"] not in result["selected"]["local"] and not api["labels"].startswith("Local:")
    assert r[("Acme", "Backend Engineer")]["rejected"]                            # Riyadh office
    assert ("Acme", "Junior Python Developer") not in r                           # 2024: over the 60-day cap
    assert result["links"]["dead"] == 0 and result["links"]["ok"] >= 1


def test_production_workable_boards_exclude_agencies():
    from conftest import ROOT
    from jobdigest.config import load_settings
    s = load_settings(ROOT / "config")
    boards = s.local.boards["workable"]
    assert "t63" not in boards and "robusta" not in boards and len(boards) == 10
    assert s.sources["workable"].base_url == "https://www.workable.com/api/accounts/{board}"
    assert s.sources["workable"].boards == {} and s.local.enabled is True


def test_pdf_local_rows_contents_marker_and_on_site_wording(now):
    from datetime import date
    onsite = _pick("Junior Backend Engineer", "Acme", "backend", "Cairo, Egypt", "onsite")
    hybrid = _pick("Junior AI Engineer", "Beta", "ai", "Giza, Egypt", "hybrid")
    remote = _pick("Junior API Developer", "Gamma", "backend", "Egypt", "remote")
    for c in (onsite, hybrid, remote):
        c.eligibility = "egypt_explicit"
    quotas = {"ai": 3, "backend": 2}
    html = pdf.render_html({"local": [onsite, hybrid], "ai": [], "backend": [remote]}, quotas, date(2026, 10, 5), now)
    assert "(In Egypt, Backend)" in html and "(In Egypt, AI / ML)" in html            # contents marker
    assert html.count('<span class="muted">(Backend)</span>') == 1                     # the remote pick: unchanged
    assert "<td>Cairo, Egypt (on-site)</td>" in html and "<td>Giza, Egypt (hybrid)</td>" in html
    assert "Open to Egypt: Cairo, Egypt" not in html and "Open to Egypt: Egypt" in html  # remote keeps its wording
    assert "&middot; on-site" in html and "&middot; hybrid" in html and "&middot; onsite" not in html
    # With the local section off, an on-site Cairo job is a remote-section pick: old Location wording, new Type word.
    off = pdf.render_html({"ai": [], "backend": [onsite]}, quotas, date(2026, 10, 5), now)
    assert "Open to Egypt: Cairo, Egypt" in off and "&middot; on-site" in off and "In Egypt," not in off


# ---- local fit floor ------------------------------------------------------------------------------

DAY = datetime(2026, 10, 5, tzinfo=timezone.utc)


def _scored(title, location, workplace, local, fit, seniority="junior", years=None, company=None, days=2, board=True):
    job = _job(location, workplace, title=title)
    job.company, job.direct_apply = company or title, board
    job.posted_at = DAY - timedelta(days=days)
    c = Candidate(job=job, category="backend", location_class="includes_egypt", local=local, min_years=years,
                  stretch=years == 2)
    c.assessment = make_assessment(job.id, title, fit_score=fit, seniority=seniority, min_years_required=years,
                                   eligibility="egypt_explicit", eligibility_evidence="")
    return c


def _select(cands, local_on=True):
    sel = SelectionSettings()
    admissible = prepare(cands, {"backend": 2}, DAY, sel, local_mid=local_on, local_floor=40 if local_on else None)
    picked, _ = choose(admissible, {"backend": 2}, DAY, sel, local_cap=2 if local_on else 0)
    return picked


def test_local_floor_admits_a_local_job_between_40_and_50_with_lower_match():
    two_years = _scored("Backend Engineer A", "Cairo, Egypt", "onsite", True, 45, years=2)   # remote floor: 50
    mid = _scored("Backend Engineer II", "Giza, Egypt", "hybrid", True, 44, seniority="mid")
    picked = _select([two_years, mid])
    assert {c.job.title: c.labels for c in picked[LOCAL]} == {
        "Backend Engineer A": ["Local: Cairo, on-site", "Lower match", "Stretch: asks ~2 yrs"],
        "Backend Engineer II": ["Local: Giza, hybrid", "Lower match", "Stretch: mid level"]}
    below = _scored("Backend Engineer B", "Cairo, Egypt", "onsite", True, 35, years=2)
    assert _select([below])[LOCAL] == [] and below.rejected and "floor 40" in below.reasons[-1]


def test_local_job_needing_a_third_relaxation_is_not_picked():
    # An aggregator copy 20 days old: "Older posting" + "Lower match" + "Stretch: mid level" = 3 relaxations.
    old = _scored("Backend Engineer II", "Cairo, Egypt", "onsite", True, 45, seniority="mid", days=20, board=False)
    assert _select([old])[LOCAL] == [] and not old.selected and not old.rejected


def test_local_floor_keeps_senior_and_three_years_rejected():
    senior = _scored("Backend Engineer S", "Cairo, Egypt", "onsite", True, 70, seniority="senior")
    years = _scored("Backend Engineer Y", "Cairo, Egypt", "onsite", True, 70, years=3)
    assert _select([senior, years])[LOCAL] == [] and senior.rejected and years.rejected


def test_remote_floors_are_unchanged_by_the_local_floor():
    remote = _scored("Backend Engineer R", "Egypt", "remote", False, 45, years=2)     # floor 50: rejected
    entry = _scored("Junior API Developer", "Egypt", "remote", False, 42, company="Entry")   # entry floor 40: kept
    picked = _select([remote, entry])
    assert remote.rejected and "floor 50" in remote.reasons[-1] and remote.local_fit_floor is None
    assert [c.job.title for c in picked["backend"]] == ["Junior API Developer"] and picked["backend"][0].labels == ["Lower match"]
    # With the local section off, a local job is a remote-section job with the remote floor.
    off = _scored("Backend Engineer A", "Cairo, Egypt", "onsite", True, 45, years=2)
    _select([off], local_on=False)
    assert off.rejected and "floor 50" in off.reasons[-1] and off.local_fit_floor is None
