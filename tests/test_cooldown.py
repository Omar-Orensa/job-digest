"""Company cooldowns: no jobs from the company and no fetch of its board through the `until` date."""
import csv
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from conftest import FIXTURES
from jobdigest import pipeline
from jobdigest.config import CompanyCooldown, load_settings
from jobdigest.filters import cooldown_until
from jobdigest.http import make_client
from jobdigest.sources import build_sources
from jobdigest.sources.ats import BoardSource
from test_boards import BOARD_FIXTURES, _remoteok_payload, boards_only

UNTIL = date(2027, 4, 15)
CANONICAL = [CompanyCooldown(company="Canonical", until=UNTIL, reason="test")]
REASON = "company cooldown until 2027-04-15"


@pytest.mark.parametrize("company", ["Canonical", "Canonical Ltd", "Canonical Ltd.", "CANONICAL", "canonical, inc.",
                                     "Canonical Ubuntu", "Canonical Group"])
def test_name_variants_are_caught(company):
    assert cooldown_until(CANONICAL, company, date(2026, 10, 12)) == UNTIL


@pytest.mark.parametrize("company", ["Canonicalize", "Not Canonical", "Acme", ""])
def test_other_companies_are_not(company):
    assert cooldown_until(CANONICAL, company, date(2026, 10, 12)) is None


def test_cooldown_is_active_on_its_date_and_lapses_after_it():
    assert cooldown_until(CANONICAL, "Canonical", UNTIL) == UNTIL
    assert cooldown_until(CANONICAL, "Canonical", date(2027, 4, 16)) is None
    assert cooldown_until(CANONICAL, "Canonical", date(2027, 6, 1)) is None


def test_the_real_settings_hold_a_valid_example_cooldown():
    (entry,) = load_settings(Path(__file__).parent.parent / "config").company_cooldowns
    assert entry.company == "Example Corp" and entry.until is not None and "re-apply limit" in entry.reason


def _setup(settings):
    BoardSource._requests_per_ats.clear()
    settings = boards_only(settings)                   # greenhouse: canonical, ashby: thndr
    settings.sources["remoteok"].enabled = True
    settings.company_cooldowns = CANONICAL
    return settings


def _transport(payload):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        if request.url.host == "remoteok.com":
            return httpx.Response(200, json=payload)
        return httpx.Response(200, content=(FIXTURES / BOARD_FIXTURES[request.url.host]).read_bytes())
    return httpx.MockTransport(handler), hosts


PAYLOAD = _remoteok_payload(
    ("Canonical Ltd", "Junior Python Engineer - Ubuntu", "Python and Go. 0-2 years of experience."),
    ("Acme", "Junior Backend Engineer", "Python and FastAPI. 0-1 years of experience. Remote worldwide."))


def _rows(out):
    return {(r["source"], r["title"]): r for r in csv.DictReader((out / "2026-10-05" / "candidates.csv").open())}


def test_board_is_not_fetched_and_aggregator_listing_is_rejected_without_an_llm_call(settings, tmp_path, now, fake_llm):
    transport, hosts = _transport(PAYLOAD)
    result = pipeline.run(_setup(settings), "dry-run", tmp_path / "out", tmp_path / "state",
                          client=make_client(transport=transport), now=now, scorer_factory=fake_llm.factory)
    assert "boards-api.greenhouse.io" not in hosts and "api.ashbyhq.com" in hosts   # only the cooled-down board
    assert "Canonical (Greenhouse)" not in result["sources"]
    rows = _rows(tmp_path / "out")
    canonical = rows[("RemoteOK", "Junior Python Engineer - Ubuntu")]
    assert canonical["rejected"] and canonical["reasons"] == REASON and canonical["llm_status"] == ""
    assert rows[("RemoteOK", "Junior Backend Engineer")]["reasons"] != REASON
    prompts = [m["content"] for call in fake_llm.messages.calls for m in call["messages"]]
    assert prompts and not any("Ubuntu" in p for p in prompts)                     # others scored, Canonical never


def test_a_board_listing_that_still_arrives_is_rejected(settings, tmp_path, now, fake_llm, monkeypatch):
    # The board skip is bypassed here (as if the board were listed under another display name).
    real = build_sources
    monkeypatch.setattr(pipeline, "build_sources",
                        lambda s, c, now=None: real(s.model_copy(update={"company_cooldowns": []}), c, now=now))
    transport, hosts = _transport(_remoteok_payload())
    pipeline.run(_setup(settings), "dry-run", tmp_path / "out", tmp_path / "state",
                 client=make_client(transport=transport), now=now, scorer_factory=fake_llm.factory)
    assert "boards-api.greenhouse.io" in hosts
    board = [r for (source, _), r in _rows(tmp_path / "out").items() if source == "Canonical (Greenhouse)"]
    assert board and all(r["rejected"] and r["reasons"] == REASON and r["llm_status"] == "" for r in board)
    prompts = [m["content"] for call in fake_llm.messages.calls for m in call["messages"]]
    assert not any("Ubuntu" in p for p in prompts)


def test_after_the_date_the_board_is_fetched_and_jobs_come_back(settings):
    settings = _setup(settings)
    client = make_client(transport=_transport([])[0])

    def boards(now):
        return {s.label for s in build_sources(settings, client, now=now) if isinstance(s, BoardSource)}
    # 2027-04-15 23:30 Cairo (UTC+2) is still the last day; 2027-04-16 00:30 Cairo is the first day back.
    assert boards(datetime(2027, 4, 15, 21, 30, tzinfo=timezone.utc)) == {"Thndr (Ashby)"}
    assert boards(datetime(2027, 4, 15, 22, 30, tzinfo=timezone.utc)) == {"Thndr (Ashby)", "Canonical (Greenhouse)"}
