"""Company boards (M10): Greenhouse and Ashby parsing, open-now handling, on-site rule, per-board sources."""
import json

import httpx

from conftest import FIXTURES
from jobdigest import pipeline
from jobdigest.filters import Rules, evaluate
from jobdigest.http import make_client
from jobdigest.sources import build_sources
from jobdigest.sources.ats import AshbySource, BoardSource, GreenhouseSource

BOARD_FIXTURES = {"boards-api.greenhouse.io": "greenhouse_canonical.json", "api.ashbyhq.com": "ashby_thndr.json"}


def board_transport():
    def handler(request):
        return httpx.Response(200, content=(FIXTURES / BOARD_FIXTURES[request.url.host]).read_bytes())
    return httpx.MockTransport(handler)


def boards_only(settings):
    for name, cfg in settings.sources.items():
        cfg.enabled = name in ("greenhouse", "ashby")
    settings.sources["greenhouse"].boards = {"canonical": "Canonical"}
    settings.sources["ashby"].boards = {"thndr": "Thndr"}
    return settings


def test_one_source_per_board_with_labels(settings):
    sources = build_sources(boards_only(settings), make_client())
    assert [s.label for s in sources] == ["Canonical (Greenhouse)", "Thndr (Ashby)"]
    assert [s.name for s in sources] == ["greenhouse:canonical", "ashby:thndr"]


def test_greenhouse_parse(settings, now):
    (source,) = [s for s in build_sources(boards_only(settings), make_client(transport=board_transport()), now=now)
                 if isinstance(s, GreenhouseSource)]
    jobs = source.fetch()
    job = jobs[0]
    assert job.title == "Junior Ubuntu Software Engineer" and job.company == "Canonical"
    assert job.location_raw == "Home based - Worldwide" and job.direct_apply
    assert job.description_text == "Python and Go. 0-2 years of experience."   # HTML entities decoded
    assert job.posted_at.year == 2025                                              # real first-published date


def test_ashby_parse_skips_unlisted_and_reads_workplace(settings, now):
    (source,) = [s for s in build_sources(boards_only(settings), make_client(transport=board_transport()), now=now)
                 if isinstance(s, AshbySource)]
    jobs = {j.title: j for j in source.fetch()}
    assert set(jobs) == {"Junior Backend Engineer", "Backend Engineer"}
    cairo = jobs["Junior Backend Engineer"]
    assert cairo.location_raw == "Cairo Office; Egypt" and cairo.workplace == "hybrid"
    assert cairo.apply_url.endswith("/application") and cairo.employment_type_raw == "Full Time"
    assert jobs["Backend Engineer"].workplace == "onsite"


def test_board_requests_are_paced_per_ats_host(settings, now):
    pauses = []
    BoardSource._requests_per_ats.clear()
    settings = boards_only(settings)
    settings.sources["ashby"].boards = {"thndr": "Thndr", "other": "Other"}
    settings.sources["ashby"].delay_seconds = 1.5
    for source in build_sources(settings, make_client(transport=board_transport()), now=now):
        source.sleep = pauses.append
        source.fetch()
    assert pauses == [1.5]          # second Ashby board waits; the first board on each host does not


def test_pipeline_keeps_open_old_board_jobs_and_applies_location_rules(settings, tmp_path, now, fake_llm):
    BoardSource._requests_per_ats.clear()
    fake_llm.overrides["Junior Ubuntu Software Engineer"] = {"category": "backend", "fit_score": 70}
    result = pipeline.run(boards_only(settings), "dry-run", tmp_path / "out", tmp_path / "state",
                          client=make_client(transport=board_transport()), now=now,
                          scorer_factory=fake_llm.factory)
    import csv
    rows = {r["title"]: r for r in csv.DictReader((tmp_path / "out" / "2026-10-05" / "candidates.csv").open())}
    assert result["sources"]["Canonical (Greenhouse)"]["fresh"] == 2          # 2025 posting kept: open now
    ubuntu = rows["Junior Ubuntu Software Engineer"]
    assert ubuntu["selected"] and ubuntu["labels"] == "" and ubuntu["relax_level"] == "L0"   # open now, not "older"
    assert "Graduate HR Generalist - Americas" in rows and rows["Graduate HR Generalist - Americas"]["rejected"]
    assert "onsite role outside Egypt: 'EMEA; Germany'" in rows["Backend Engineer"]["reasons"]
    cairo = rows["Junior Backend Engineer"]
    assert cairo["selected"] and cairo["eligibility"] == "egypt_explicit"


def test_cairo_office_shown_in_pdf(settings, tmp_path, now):
    BoardSource._requests_per_ats.clear()
    pipeline.run(boards_only(settings), "dry-run", tmp_path / "out", tmp_path / "state",
                 client=make_client(transport=board_transport()), now=now, use_llm=False)
    from pypdf import PdfReader
    text = "".join(p.extract_text() for p in PdfReader(tmp_path / "out" / "2026-10-05" / "job-digest-2026-10-05.pdf").pages)
    assert "Open to Egypt: Cairo Office; Egypt" in text and "hybrid" in text
    assert "Open on the company site since 2026-10-03" in text


def _remoteok_payload(*jobs):
    return [{"legal": "x"}] + [{"id": str(i), "epoch": "1791190800", "date": "2026-10-05T09:00:00+00:00",
                                "company": company, "position": title, "tags": [], "location": "Remote",
                                "description": f"<p>{description}</p>", "apply_url": f"https://remoteOK.com/{i}",
                                "url": f"https://remoteOK.com/{i}", "salary_min": 0, "salary_max": 0}
                               for i, (company, title, description) in enumerate(jobs)]


def _mixed_transport(payload, broken_board=False):
    def handler(request):
        if request.url.host == "remoteok.com":
            return httpx.Response(200, json=payload)
        if broken_board:
            return httpx.Response(500)
        return httpx.Response(200, content=(FIXTURES / BOARD_FIXTURES[request.url.host]).read_bytes())
    return httpx.MockTransport(handler)


def test_aggregator_listing_absent_from_a_fetched_board_is_closed(settings, tmp_path, now):
    import csv
    BoardSource._requests_per_ats.clear()
    settings = boards_only(settings)
    settings.sources["remoteok"].enabled = True
    settings.http.attempts = 1
    payload = _remoteok_payload(
        ("Canonical", "Junior Kernel Engineer - Ubuntu", "Linux kernel work in C."),          # not on the board
        ("Canonical", "Ubuntu Software Engineer (Junior)", "Python and Go. 0-2 years of experience."),  # same text
        ("Acme", "Junior Backend Engineer", "No board for Acme."))
    pipeline.run(settings, "dry-run", tmp_path / "out", tmp_path / "state",
                 client=make_client(transport=_mixed_transport(payload)), now=now, use_llm=False)
    rows = {(r["source"], r["title"]): r for r in csv.DictReader((tmp_path / "out/2026-10-05/candidates.csv").open())}
    assert rows[("RemoteOK", "Junior Kernel Engineer - Ubuntu")]["reasons"] == "not on company board"
    assert rows[("RemoteOK", "Ubuntu Software Engineer (Junior)")]["reasons"] != "not on company board"
    assert rows[("RemoteOK", "Junior Backend Engineer")]["reasons"] != "not on company board"   # no board for Acme

    BoardSource._requests_per_ats.clear()                     # a failed board fetch proves nothing
    pipeline.run(settings, "dry-run", tmp_path / "out2", tmp_path / "state2",
                 client=make_client(transport=_mixed_transport(payload, broken_board=True)), now=now, use_llm=False)
    rows = {r["title"]: r for r in csv.DictReader((tmp_path / "out2/2026-10-05/candidates.csv").open())}
    assert rows["Junior Kernel Engineer - Ubuntu"]["reasons"] != "not on company board"
