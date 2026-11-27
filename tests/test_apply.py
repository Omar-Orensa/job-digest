from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from conftest import make_assessment

from jobdigest import apply, pdf, select
from jobdigest.config import SelectionSettings, load_settings
from jobdigest.http import make_client
from jobdigest.models import Candidate, Job
from jobdigest.sources import build_sources

NOW = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)
ROBOTS_OK = "User-agent: *\nAllow: /\n"


def job(listing="https://board.test/jobs/1", apply_url=None, text="", links=(), gate="free_account", title="Junior Backend"):
    return Job(source="Board", source_job_id=listing, title=title, company=f"{title} Co", listing_url=listing,
               apply_url=apply_url or listing, posted_at=NOW - timedelta(days=1), description_text=text,
               description_links=list(links), apply_gate=gate)


# ---- from_fields: no network ------------------------------------------------------

def test_api_apply_field_on_the_employer_site_counts_as_direct():
    j = apply.from_fields(job(apply_url="https://jobs.lever.co/acme/123"))
    assert j.apply_resolved and j.apply_url == "https://jobs.lever.co/acme/123"


def test_to_apply_line_and_ats_links_in_the_posting():
    j = apply.from_fields(job(text="Great team.\nTo apply: https://acme.com/careers/42."))
    assert j.apply_resolved and j.apply_url == "https://acme.com/careers/42"
    j = apply.from_fields(job(links=["https://acme.com", "https://boards.greenhouse.io/acme/jobs/9"]))
    assert j.apply_url == "https://boards.greenhouse.io/acme/jobs/9" and j.apply_detail == "from the posting text"


def test_board_social_homepage_and_sign_up_links_do_not_count():
    j = apply.from_fields(job(text="To apply: https://board.test/jobs/1", links=[
        "https://acme.com", "https://linkedin.com/company/acme", "https://acme.com/signup?next=careers",
        "https://weworkremotely.com/remote-jobs/acme"]))
    assert not j.apply_resolved and j.apply_url == "https://board.test/jobs/1"


def test_vendor_pages_and_careers_sub_pages_are_not_apply_links():
    j = apply.from_fields(job(links=[
        "https://www.ashbyhq.com/add-ons/people-workflows", "https://www.ashbyhq.com/downloadables/audit.pdf",
        "https://www.cision.com/careers/cision-candidate-privacy-notice/", "https://canonical.com/careers/travel",
        "https://www.collibra.com/us/en/company/careers/benefits", "https://join.com/pricing"]))
    assert not j.apply_resolved
    j = apply.from_fields(job(links=["https://www.collibra.com/us/en/company/careers/benefits", "https://dune.com/careers"]))
    assert j.apply_url == "https://dune.com/careers"
    j = apply.from_fields(job(links=["https://dune.com/careers", "https://apply.workable.com/acme/j/FF51/apply/"]))
    assert j.apply_url == "https://apply.workable.com/acme/j/FF51/apply/"   # a job's ATS page beats a careers page


def test_resolving_does_not_change_the_job_identity():
    j = job()
    before = (j.id, j.url_key)
    j.apply_url = "https://acme.com/careers/42"
    assert (j.id, j.url_key) == before


# ---- Resolver: public listing pages, picks only -------------------------------------

class Site:
    """Fake web: routes {url: (status, body or Location)}; records every request."""

    def __init__(self, routes):
        self.routes, self.requests = routes, []

    def __call__(self, request):
        url = str(request.url)
        self.requests.append(url)
        status, value = self.routes.get(url, (404, ""))
        if 300 <= status < 400:
            return httpx.Response(status, headers={"Location": value})
        return httpx.Response(status, text=value)


def resolver(routes, **kwargs):
    site = Site(routes)
    clock = iter(range(0, 10_000, 1))
    sleeps = []
    r = apply.Resolver(make_client(transport=httpx.MockTransport(site)), delay_seconds=2, budget_seconds=40,
                       today="2026-10-05", sleep=sleeps.append, clock=lambda: next(clock), **kwargs)
    return r, site, sleeps


def test_board_go_link_redirecting_to_the_employer():
    r, site, _ = resolver({"https://wn.test/robots.txt": (200, ROBOTS_OK),
                           "https://wn.test/job/go/1/": (302, "https://jobs.ashbyhq.com/acme/1")})
    j = r.resolve(job("https://wn.test/job/go/1/", gate="none"))
    assert j.apply_resolved and j.apply_url == "https://jobs.ashbyhq.com/acme/1"
    assert j.apply_detail == "board redirect to the employer" and r.new_rows[0]["resolved"]


def test_outbound_apply_link_or_board_apply_redirect_on_the_page():
    page = ('<a href="https://acme.com">Acme</a><a href="/jobs/1#apply">Apply for this job</a>'
            '<a href="https://acme.breezy.hr/p/9">Apply for this position</a>')
    r, _, _ = resolver({"https://board.test/robots.txt": (200, ROBOTS_OK), "https://board.test/jobs/1": (200, page)})
    assert r.resolve(job()).apply_url == "https://acme.breezy.hr/p/9"

    page = '<a href="/jobs/1/apply">company portal</a>'
    r, _, _ = resolver({"https://board.test/robots.txt": (200, ROBOTS_OK), "https://board.test/jobs/1": (200, page),
                        "https://board.test/jobs/1/apply": (302, "https://join.com/companies/acme/1")})
    j = r.resolve(job())
    assert j.apply_url == "https://join.com/companies/acme/1" and j.apply_detail == "board apply redirect to the employer"


def test_sign_up_redirects_blocked_pages_and_robots_leave_the_job_unresolved():
    r, site, _ = resolver({"https://board.test/robots.txt": (200, ROBOTS_OK),
                           "https://board.test/jobs/1": (302, "https://board.test/signup?job=1"),
                           "https://blocked.test/robots.txt": (200, ROBOTS_OK),
                           "https://blocked.test/jobs/1": (403, "Just a moment..."),
                           "https://private.test/robots.txt": (200, "User-agent: *\nDisallow: /jobs/\n")})
    assert not r.resolve(job()).apply_resolved
    first = r.resolve(job("https://blocked.test/jobs/1"))
    second = r.resolve(job("https://blocked.test/jobs/2"))
    assert first.apply_detail == "listing page not readable (HTTP 403)"
    assert second.apply_detail == "listing page blocked earlier this run"
    assert "https://blocked.test/jobs/2" not in site.requests            # no retry, no workaround
    blocked_by_robots = r.resolve(job("https://private.test/jobs/1"))
    assert blocked_by_robots.apply_detail.startswith("robots.txt") and "https://private.test/jobs/1" not in site.requests
    assert all(j.needs_account for j in (first, second, blocked_by_robots))


def test_requests_to_one_host_are_paced():
    r, _, sleeps = resolver({"https://board.test/robots.txt": (200, ROBOTS_OK)})
    r.resolve(job("https://board.test/jobs/1"))
    r.resolve(job("https://board.test/jobs/2"))
    assert sleeps and all(s > 0 for s in sleeps)


def test_cache_reuses_results_and_retries_unresolved_after_a_week():
    j = job()
    rows = [{"id": j.id, "apply_url": "https://acme.com/careers/42", "resolved": True, "detail": "x", "checked_on": "2026-09-01"},
            {"id": "old", "apply_url": "", "resolved": False, "detail": "y", "checked_on": "2026-09-20"},
            {"id": "new", "apply_url": "", "resolved": False, "detail": "z", "checked_on": "2026-10-01"}]
    cache = apply.load_cache(rows, date(2026, 10, 5))
    assert set(cache) == {j.id, "new"}
    r, site, _ = resolver({}, cache=cache)
    assert r.resolve(j).apply_url == "https://acme.com/careers/42" and site.requests == []


# ---- selection, PDF and config ------------------------------------------------------

def _cand(j, fit):
    c = Candidate(job=j, category="backend", location_class="worldwide")
    c.assessment = make_assessment(j.id, j.title, category="backend", fit_score=fit,
                                   eligibility="worldwide", eligibility_evidence="")
    return c


def test_board_only_free_account_jobs_rank_below_resolved_jobs():
    strong = job("https://board.test/jobs/strong", title="Junior Backend Strong")
    strong.resolve_tried = True                                         # page read, no employer link found
    weaker = apply.from_fields(job("https://board.test/jobs/weak", apply_url="https://jobs.lever.co/a/1",
                                   title="Junior Backend Weaker"))
    picked = select.pick([_cand(strong, 90), _cand(weaker, 62)], {"backend": 1}, NOW, SelectionSettings())
    assert [c.job.title for c in picked["backend"]] == ["Junior Backend Weaker"]
    # Untried jobs are not demoted: they get their chance to be resolved.
    fresh = job("https://board.test/jobs/fresh", title="Junior Backend Fresh")
    picked = select.pick([_cand(fresh, 90), _cand(weaker, 62)], {"backend": 1}, NOW, SelectionSettings())
    assert [c.job.title for c in picked["backend"]] == ["Junior Backend Fresh"]


def test_pdf_labels_direct_and_board_links():
    direct = apply.from_fields(job("https://board.test/jobs/d", apply_url="https://jobs.lever.co/a/1", title="Junior Backend D"))
    board = job("https://board.test/jobs/b", title="Junior Backend B")
    board.resolve_tried = True
    picked = select.pick([_cand(direct, 80), _cand(board, 80)], {"backend": 2}, NOW, SelectionSettings())
    html = pdf.render_html(picked, {"backend": 2}, NOW.date(), NOW)
    d_card, b_card = html.split('<article class="card"')[1:3]
    assert "Direct employer link" in d_card and 'href="https://jobs.lever.co/a/1"' in d_card
    assert "Board link, free account may be required" in b_card and "Direct employer link" not in b_card
    tip = html.split('<p class="tip">')[1].split("</p>")[0]
    assert "Direct employer link" in tip and "job board listing" in tip and "link back to their original" not in tip


def test_paid_sources_are_not_fetched():
    settings = load_settings(Path(__file__).parent.parent / "config")
    assert settings.sources["remoteok"].apply_gate == "paid"
    names = {s.name for s in build_sources(settings, make_client())}
    assert "remoteok" not in names and "weworkremotely" in names
