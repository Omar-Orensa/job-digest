from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from jobdigest.config import load_settings
from jobdigest.llm import Scorer
from jobdigest.models import Assessment, AssessmentBatch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def settings():
    s = load_settings(ROOT / "config")
    for source in s.sources.values():
        source.delay_seconds = 0
    s.sources["remotive"].enabled = True        # off in production config; its parser stays covered
    s.sources["remoteok"].apply_gate = "none"    # paid in production (not fetched); its parser stays covered
    s.sources["greenhouse"].enabled = False      # company boards have their own fixtures and tests
    s.sources["ashby"].enabled = False
    s.links.enabled = False                      # live link checks have their own tests
    s.links.resolve = False                      # reading listing pages for employer links has its own tests
    s.company_cooldowns = []                     # the real cooldowns (Canonical) would hide fixture jobs
    s.local.enabled = False                      # on in production; the local section has its own tests (test_local.py)
    return s


@pytest.fixture
def himalayas_pages() -> dict:
    return json.loads((FIXTURES / "himalayas_search.json").read_text(encoding="utf-8"))


@pytest.fixture
def himalayas_transport(himalayas_pages):
    """Serves the worldwide page for worldwide=true and the Egypt page for country=Egypt (page 1 only)."""
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        params = request.url.params
        key = "worldwide" if params.get("worldwide") == "true" else "egypt"
        if params.get("page") != "1":
            return httpx.Response(200, json={**himalayas_pages[key], "jobs": []})
        return httpx.Response(200, json=himalayas_pages[key])

    transport = httpx.MockTransport(handler)
    transport.calls = calls
    return transport


_HOST_FIXTURES = {
    "remotive.com": "remotive.json",
    "remoteok.com": "remoteok.json",
    "jobicy.com": "jobicy.json",
    "weworkremotely.com": "weworkremotely.xml",
    "www.workingnomads.com": "workingnomads.json",
    "www.arbeitnow.com": "arbeitnow.json",
}


@pytest.fixture
def all_sources_transport(himalayas_transport):
    """Serves every configured source from tests/fixtures. Set `.broken = {"host"}` to make hosts fail."""
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        host = request.url.host
        if host in transport.broken:
            return httpx.Response(500)
        if host == "himalayas.app":
            return himalayas_transport.handle_request(request)
        body = (FIXTURES / _HOST_FIXTURES[host]).read_bytes()
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    transport.calls = calls
    transport.broken = set()
    return transport


# ---- LLM test doubles (never call the real API from tests) --------------------

CV_MARKER = "TEST-CV-MARKER-7f3a"
KEY_MARKER = "sk-ant-TEST-KEY-MARKER-91b2"


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests must never reach the real API or read the real CV, whatever the shell environment holds."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CV_MD", "CV_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)   # tests in CI never write to the run's summary page


def skills_for_fit(fit: int) -> tuple[list[str], list[str], list[str]]:
    """Smallest (matched, required missing, preferred missing) lists whose computed fit
    (select.fit_from_skills) is exactly `fit`, within the scorer's 3-item limit per missing list when possible.
    "Python" is in the test CV, so the matched entries survive the scorer's CV check."""
    def lists(m, r, p):
        return ["Python"] * m, [f"Gap{i}" for i in range(r)], [f"Nice{i}" for i in range(p)]
    within = [(m + r + p, m, r, p) for m in range(101) for r in range(4) for p in range(4)
              if round(100 * m / max(m + r + 0.5 * p, 4)) == fit]
    if within:
        return lists(*min(within)[1:])
    for total in range(4, 101):          # longer lists: only for tests that bypass the scorer
        for matched in range(total + 1):
            if round(100 * matched / total) == fit:
                return lists(matched, total - matched, 0)
    raise ValueError(fit)


def make_assessment(job_id: str, title: str, **overrides) -> Assessment:
    """A test assessment. A requested fit_score (default 70) also sets skill lists that compute to it,
    unless the test gives its own lists."""
    is_ai = re.search(r"\b(ml|ai|llm|machine learning)\b", title, re.IGNORECASE)
    fit = overrides.get("fit_score", 70)
    matched, missing, preferred = skills_for_fit(max(0, min(100, fit)))
    fields = {
        "job_id": job_id, "category": "ai" if is_ai else "backend", "backend_heavy": True,
        "seniority": "junior", "min_years_required": None, "eligibility": "worldwide",
        "eligibility_evidence": "Remote, work from anywhere", "employment_type": "full_time",
        "skills_matched": matched, "skills_missing_required": missing, "skills_missing_preferred": preferred, "fit_score": fit, "red_flags": [],
    }
    fields.update(overrides)
    return Assessment(**fields)


class FakeMessages:
    """Stands in for client.messages: answers create() (forced tool call) from per-title overrides."""

    def __init__(self, overrides: dict[str, dict]):
        self.overrides = overrides
        self.calls: list[dict] = []
        self.fail_with: Exception | None = None

    def build(self, kwargs) -> AssessmentBatch:
        jobs = re.findall(r'<job id="([^"]+)">\ntitle: (.*)', kwargs["messages"][0]["content"])
        return AssessmentBatch(results=[make_assessment(jid, title, **self.overrides.get(title, {}))
                                        for jid, title in jobs])

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with:
            raise self.fail_with
        batch = self.build(kwargs)
        n = len(batch.results)
        tool_call = SimpleNamespace(type="tool_use", name=kwargs["tool_choice"]["name"], input=batch.model_dump())
        return SimpleNamespace(content=[tool_call], stop_reason="tool_use",
                               usage=SimpleNamespace(input_tokens=1200 * n, output_tokens=180 * n))


@pytest.fixture
def fake_llm(monkeypatch):
    """Real Scorer, fake client. Sets a fake key and CV so the LLM path runs."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY_MARKER)
    monkeypatch.setenv("CV_MD", f"Omar test CV {CV_MARKER}: Python, FastAPI, PyTorch")
    messages = FakeMessages(overrides={})
    client = SimpleNamespace(messages=messages)
    return SimpleNamespace(messages=messages, overrides=messages.overrides,
                           factory=lambda cfg, cv: Scorer(cfg, cv, client=client))
