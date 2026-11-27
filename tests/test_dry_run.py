import csv
import json
import logging
import smtplib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from conftest import CV_MARKER, KEY_MARKER, FakeMessages
from jobdigest import pipeline, state, timeguard
from jobdigest.http import make_client
from jobdigest.llm import Scorer

# Fake LLM verdicts for the fixture jobs (by title). Unlisted titles get the fake default (fit 70, junior).
FITS = {
    "Machine Learning Engineer Intern": {"fit_score": 85, "seniority": "intern", "employment_type": "internship_paid"},
    "Junior Machine Learning Engineer": {"fit_score": 80},
    "Junior ML Engineer": {"fit_score": 75},
    "AI Engineer": {"fit_score": 60},
    "Software Engineer": {"fit_score": 72, "category": "ai"},          # Gamma: bucket from its AI tag
    "Software Engineer (Product)": {"fit_score": 36, "category": "ai"},  # untagged: bucket from the LLM
    "LLM Engineer II": {"fit_score": 70},
    "Junior Backend Engineer (Remote)": {"fit_score": 82},
    "Junior Python Developer": {"fit_score": 78},
    "Full-Stack Developer": {"fit_score": 64},   # reachable with at most 3 items per missing list
    "Junior Backend Engineer": {"fit_score": 60, "eligibility": "unclear", "eligibility_evidence": ""},
}


def _run(settings, tmp_path, transport, now, mode="dry-run", send_fn=None, llm=None, use_llm=True):
    sent_calls = []
    kwargs = {"scorer_factory": llm.factory} if llm else {}
    result = pipeline.run(
        settings, mode, tmp_path / "out", tmp_path / "state",
        client=make_client(transport=transport), now=now,
        send_fn=send_fn or (lambda msg: sent_calls.append(msg)), use_llm=use_llm, **kwargs,
    )
    return result, sent_calls


def _rows(tmp_path):
    with (tmp_path / "out" / "2026-10-05" / "candidates.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _picked(tmp_path):
    return {(r["category"], r["title"]): r for r in _rows(tmp_path) if r["selected"]}


@pytest.fixture
def llm(fake_llm):
    fake_llm.overrides.update(FITS)
    return fake_llm


@pytest.fixture
def send_env(monkeypatch):
    for var in ("GMAIL_ADDRESS", "DIGEST_TO", "GMAIL_APP_PASSWORD"):
        monkeypatch.setenv(var, "me@gmail.com")


# ---- dry run guarantees -------------------------------------------------------

def test_dry_run_never_emails_never_writes_sent_but_writes_cache_and_runs(
        settings, tmp_path, all_sources_transport, now, llm):
    result, sent_calls = _run(settings, tmp_path, all_sources_transport, now, llm=llm)

    assert result["status"] == "ok" and result["mode"] == "dry-run"
    assert sent_calls == []                                        # no digest and no alert email
    assert not (tmp_path / "state" / state.SENT).exists()
    assert len(state.read_jsonl(tmp_path / "state" / state.RUNS)) == 1
    cache = state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE)
    assert cache and {r["scored_on"] for r in cache} == {"2026-10-05"}
    assert (tmp_path / "out" / "2026-10-05" / "job-digest-2026-10-05.pdf").exists()


# ---- M5 LLM stage ---------------------------------------------------------------

def test_picks_follow_llm_fit_and_ladder(settings, tmp_path, all_sources_transport, now, llm):
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    picked = _picked(tmp_path)
    # An aggregator's "worldwide" is unverified (L4); Egypt or a region including it is verified (L0).
    assert {key: r["relax_level"] for key, r in picked.items()} == {
        ("ai", "Machine Learning Engineer"): "L0",        # fit 70, Jobicy, region includes Egypt
        ("ai", "Machine Learning Engineer Intern"): "L4", # fit 85, worldwide per Himalayas only
        ("ai", "Junior Machine Learning Engineer"): "L4", # fit 80, worldwide per Jobicy only
        ("backend", "Junior Python Developer"): "L0",     # fit 78, Egypt named
        ("backend", "Full-Stack Developer"): "L0",        # fit 64, Egypt named: beats the L4 fit-82 backend job
    }
    intern = picked[("ai", "Machine Learning Engineer Intern")]
    assert json.loads(intern["llm_json"])["fit_score"] == 85
    assert intern["labels"] == "Eligibility unverified"
    assert float(intern["final_score"]) == pytest.approx(0.55 * 85 + 20 + 15 * 0.3 + 10, abs=0.1)


def test_missing_skills_the_cv_has_are_dropped_from_cached_scores_too(settings, tmp_path, all_sources_transport,
                                                                        now, llm):
    llm.overrides["Junior Python Developer"] = {**FITS["Junior Python Developer"], "skills_matched": ["Python"] * 3,
                                                "skills_missing_required": ["FastAPI", "Kafka"],
                                                "skills_missing_preferred": ["Fast API", "dbt"]}
    for run in (1, 2):                                                  # run 2 reads the score from the cache
        result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
        row = next(r for r in _rows(tmp_path) if r["title"] == "Junior Python Developer")
        cleaned = json.loads(row["llm_json"])
        assert cleaned["skills_missing_required"] == ["Kafka"] and cleaned["skills_missing_preferred"] == ["dbt"]
        assert "missing skills already covered, dropped: FastAPI, Fast API" in row["reasons"]
        assert row["fit_score"] == "67"                                 # 3 / (3 + 1 + 0.5), not 3 / (3 + 2 + 1)
    cached = next(r for r in state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE)
                  if r["content_key"] == "omicron|junior python developer")
    assert cached["assessment"]["skills_missing_required"] == ["FastAPI", "Kafka"]   # the cache keeps the raw answer
    assert result["llm"]["calls"] == 0                                  # second run: no new LLM call


def test_dropped_matched_skill_names_are_logged_without_cv_text(settings, tmp_path, all_sources_transport, now, llm):
    llm.overrides["Junior Python Developer"] = {**FITS["Junior Python Developer"],
                                                "skills_matched": ["Python", "Rust", "Rust", "Elixir"]}
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    names = state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]["llm"]["unverified_skill_names"]
    assert names == {"Rust": 2, "Elixir": 1} and result["llm"]["unverified_skills_dropped"] == 3
    assert CV_MARKER not in json.dumps(state.read_jsonl(tmp_path / "state" / state.RUNS))


def test_generic_swe_title_is_bucketed_by_llm(settings, tmp_path, all_sources_transport, now, llm):
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "Software Engineer (Product)")
    assert row["category"] == "ai" and "LLM bucket: ai" in row["reasons"]
    assert "below the ladder (fit 36" in row["reasons"]        # below even the entry-level floor (40)


def test_generic_swe_daily_cap(settings, tmp_path, all_sources_transport, now, llm):
    settings.llm.max_generic_swe_per_day = 0
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "Software Engineer (Product)")
    assert not row["rejected"] and row["llm_status"] == "deferred"
    assert "deferred: over the daily generic-title LLM cap (0); will be scored on a later day" in row["reasons"]
    assert result["llm"]["generic_sent"] == 0


def test_salary_reaches_the_llm_and_rubric(settings, tmp_path, all_sources_transport, now, llm):
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    prompts = "\n".join(call["messages"][0]["content"] for call in llm.messages.calls)
    assert "salary: USD 40,000-55,000 / annual" in prompts
    assert "above 100,000 USD per year" in llm.messages.calls[0]["system"]


def test_tokens_cost_and_call_cap_logged(settings, tmp_path, all_sources_transport, now, llm):
    settings.llm.batch_size, settings.llm.max_calls_per_run = 5, 1
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    info = state.read_jsonl(tmp_path / "state" / state.RUNS)[0]["llm"]
    assert info["calls"] == 1 and len(llm.messages.calls) == 1
    assert info["jobs_scored"] == 5 and info["capped"] == info["jobs_sent"] - 5
    assert info["input_tokens"] == 6000 and info["output_tokens"] == 900
    assert info["cost_usd"] == pytest.approx(6000 / 1e6 * 1.0 + 900 / 1e6 * 5.0)
    deferred = [r for r in _rows(tmp_path) if "LLM call cap (1 calls per run) reached" in r["reasons"]]
    assert deferred and all(not r["rejected"] and r["llm_status"] == "deferred" for r in deferred)


def test_second_run_reuses_score_cache(settings, tmp_path, all_sources_transport, now, llm):
    first, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    calls_after_first = len(llm.messages.calls)
    second, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert len(llm.messages.calls) == calls_after_first          # nothing re-scored
    assert second["llm"]["cached"] == first["llm"]["jobs_scored"] and second["llm"]["cost_usd"] == 0


def test_cv_and_key_never_logged(settings, tmp_path, all_sources_transport, now, llm, caplog):
    caplog.set_level(logging.DEBUG)
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert CV_MARKER in llm.messages.calls[0]["system"]          # the CV does reach the model
    logged = caplog.text + "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "state").iterdir())
    assert CV_MARKER not in logged and KEY_MARKER not in logged


def test_llm_failure_falls_back_to_rules_with_alert_preview(settings, tmp_path, all_sources_transport, now, llm):
    llm.messages.fail_with = ValueError("boom")
    result, sent_calls = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert result["llm"]["status"] == "fallback"
    picked = _picked(tmp_path)
    assert picked and all("Not AI-scored" in r["labels"] for r in picked.values())
    assert any("LLM scoring failed" in r for r in result["alert_reasons"])
    assert (tmp_path / "out" / "2026-10-05" / "alert-preview.txt").exists() and sent_calls == []


def test_missing_key_falls_back(settings, tmp_path, all_sources_transport, now):
    result, _ = _run(settings, tmp_path, all_sources_transport, now)
    assert result["llm"]["status"] == "fallback" and "ANTHROPIC_API_KEY" in result["llm"]["reason"]


def test_no_llm_mode_is_rules_only_and_quiet(settings, tmp_path, all_sources_transport, now):
    result, _ = _run(settings, tmp_path, all_sources_transport, now, use_llm=False)
    assert result["llm"]["status"] == "off"
    assert not any("LLM" in r for r in result["alert_reasons"])
    assert not (tmp_path / "state" / state.SCORE_CACHE).exists()
    row = next(r for r in _rows(tmp_path) if r["title"] == "Software Engineer (Product)")
    assert "no bucket without an LLM score" in row["reasons"]



def test_scheduled_lateness_is_written_to_the_runs_row(settings, tmp_path, all_sources_transport, now):
    timing = {"cron": "35 11 * * *", "slot": "2026-10-05T11:35:00+03:00", "started": "2026-10-05T11:41:00+03:00",
              "late_minutes": 6}
    pipeline.run(settings, "dry-run", tmp_path / "out", tmp_path / "state",
                 client=make_client(transport=all_sources_transport), now=now, use_llm=False, schedule=timing)
    row = state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]
    assert row["status"] == "ok" and row["schedule"] == timing
    run_json = json.loads((tmp_path / "out" / "2026-10-05" / "run.json").read_text(encoding="utf-8"))
    assert run_json["schedule"]["late_minutes"] == 6


def test_mid_stretch_off_rejects_the_ii_title_with_its_reason(settings, tmp_path, all_sources_transport, now, llm):
    assert settings.selection.allow_mid_stretch is False                   # the production setting
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "LLM Engineer II")
    assert row["rejected"] and not row["selected"] and row["reasons"].endswith("mid level (allow_mid_stretch off)")


# ---- rules, counts, isolation ------------------------------------------------------

def test_rules_reject_with_reasons(settings, tmp_path, all_sources_transport, now, llm):
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    reasons = {(r["source"], r["title"]): r["reasons"] for r in _rows(tmp_path)}
    assert reasons[("Remotive", "Junior Backend Engineer")].startswith("duplicate of Himalayas listing")
    assert "3+ years" in reasons[("RemoteOK", "Python Backend Developer")]
    assert "unpaid" in reasons[("RemoteOK", "AI Engineer Intern")]
    assert "authorized to work in the US" in reasons[("RemoteOK", "Junior AI Engineer")]
    assert "seniority field 'Senior' (weak signal, LLM decides)" in reasons[("Jobicy", "Machine Learning Engineer")]
    assert "location excludes Egypt" in reasons[("We Work Remotely", "Backend Engineer")]
    assert "Anywhere in India" in reasons[("Working Nomads", "Backend Developer")]
    assert "Berlin" in reasons[("Arbeitnow", "Backend Developer")]
    assert "USA" in reasons[("Remotive", "Backend Engineer")]
    assert ("Arbeitnow", "Machine Learning Engineer (m/w/d)") not in reasons  # not remote: dropped at source


def test_per_source_counts_include_llm_and_picks(settings, tmp_path, all_sources_transport, now, llm):
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    sources = result["sources"]
    assert set(sources) == {"Himalayas", "Remotive", "RemoteOK", "Jobicy", "We Work Remotely",
                            "Working Nomads", "Arbeitnow"}
    assert sources["Remotive"] == {"ok": True, "fetched": 3, "fresh": 3, "duplicates": 1, "already_sent": 0,
                                   "passed_rules": 1, "llm_scored": 1, "deferred": 0, "selected": 0}
    assert sources["Arbeitnow"] == {"ok": True, "fetched": 1, "fresh": 1, "duplicates": 0, "already_sent": 0,
                                    "passed_rules": 0, "llm_scored": 0, "deferred": 0, "selected": 0}
    assert sum(s["selected"] for s in sources.values()) == 5


def test_one_broken_source_still_produces_digest(settings, tmp_path, all_sources_transport, now, llm):
    settings.http.attempts = 1
    all_sources_transport.broken = {"remoteok.com", "jobicy.com"}
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert result["status"] == "ok"
    assert result["sources"]["RemoteOK"]["ok"] is False and "500" in result["sources"]["RemoteOK"]["error"]
    assert len(result["selected"]["ai"]) == 3   # the LLM-bucketed "Software Engineer" fills Jobicy's place


# ---- sending, history, alerts --------------------------------------------------------

def test_send_mode_emails_and_records_sent(settings, tmp_path, all_sources_transport, now, send_env, llm):
    _, sent_calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    subjects = [m["Subject"] for m in sent_calls]
    # 2026-10-05 is a Monday: the digest plus the weekly status, and no alert.
    assert subjects == ["Job digest 2026-10-05: 5 jobs (3 AI, 2 backend)", "Job digest weekly status 2026-10-05"]
    sent = state.read_jsonl(tmp_path / "state" / state.SENT)
    assert len(sent) == 5 and {r["relax_level"] for r in sent} == {0, 4}


EVENING = datetime(2026, 10, 5, 18, 56, tzinfo=timezone.utc)     # 21:56 Cairo, still Monday 2026-10-05


def test_a_late_send_emails_at_once_and_the_dry_run_never_does(
        settings, tmp_path, all_sources_transport, send_env, llm):
    events = []
    for mode in ("dry-run", "send"):
        pipeline.run(settings, mode, tmp_path / mode / "out", tmp_path / mode / "state",
                     client=make_client(transport=all_sources_transport), now=EVENING,
                     send_fn=lambda msg: events.append(msg["Subject"]), scorer_factory=llm.factory)
    # 2026-10-05 is a Monday: the digest and the weekly status, unchanged subjects; nothing in the dry run.
    assert events[0].startswith("Job digest 2026-10-05: ") and "late" not in events[0]
    assert events[1:] == ["Job digest weekly status 2026-10-05"]


def test_an_evening_failure_alerts_once_per_cairo_date(settings, tmp_path, send_env):
    settings.http.attempts = 1
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    sent = []
    for minutes in (0, 40):                                        # 21:56, then a backup run at 22:36
        with pytest.raises(RuntimeError, match="all sources failed"):
            pipeline.run(settings, "send", tmp_path / "out", tmp_path / "state", client=make_client(transport=transport),
                         now=EVENING + timedelta(minutes=minutes), send_fn=sent.append)
    assert [m["Subject"] for m in sent] == [
        "Job digest alert 2026-10-05: All job sources failed this run; no digest was built."]


def test_a_send_run_whose_llm_scoring_fails_is_held_and_a_later_trigger_retries(
        settings, tmp_path, all_sources_transport, now, send_env, llm):
    llm.messages.fail_with = ValueError("boom")
    subjects = []
    for _ in range(2):                                           # two triggers, both fail to score
        result, calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
        subjects.append([m["Subject"] for m in calls])
        assert result["status"] == pipeline.HELD and result["digest"] == pipeline.HELD
    # One alert for the date, no digest, no weekly status (left to the retry), nothing marked sent.
    assert len(subjects[0]) == 1 and subjects[1] == []
    assert subjects[0][0].startswith("Job digest alert 2026-10-05: No digest sent: LLM scoring failed (")
    assert not (tmp_path / "state" / state.SENT).exists()
    runs = state.read_jsonl(tmp_path / "state" / state.RUNS)
    assert all(r["selected"] == {"ai": [], "backend": []} for r in runs)
    assert not any(c.get("selected") for r in runs for c in r["sources"].values())
    assert timeguard.skip_reason(now, settings.timezone, "send", runs, []) is None   # held: not finished
    # The next trigger scores normally: the digest and the weekly status go out, and no second alert.
    llm.messages.fail_with = None
    result, calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    assert result["status"] == "ok" and [m["Subject"] for m in calls] == [
        "Job digest 2026-10-05: 5 jobs (3 AI, 2 backend)", "Job digest weekly status 2026-10-05"]
    assert result["llm"]["sdk_version"] == anthropic.__version__ and "api_version" in result["llm"]


def test_in_send_mode_a_job_that_failed_scoring_is_never_picked(settings, tmp_path, all_sources_transport, now,
                                                                send_env, llm):
    class OneJobFails(FakeMessages):
        def create(self, **kwargs):
            if "title: Junior Python Developer\n" in kwargs["messages"][0]["content"]:
                self.calls.append(kwargs)
                raise ValueError("bad answer for this job")
            return super().create(**kwargs)

    client = SimpleNamespace(messages=OneJobFails(overrides=FITS))
    llm.factory = lambda cfg, cv: Scorer(cfg, cv, client=client)
    result, _ = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    assert result["status"] == "ok" and result["llm"]["status"] == "partial" and result["digest"] != pipeline.HELD
    row = next(r for r in _rows(tmp_path) if r["title"] == "Junior Python Developer")
    assert not row["selected"] and row["llm_status"] == "deferred" and "LLM scoring failed" in row["reasons"]
    assert all("Not AI-scored" not in r["labels"] for r in _picked(tmp_path).values())
    sent = state.read_jsonl(tmp_path / "state" / state.SENT)
    assert sent and "Junior Python Developer" not in {r["title"] for r in sent}


def test_consecutive_sends_never_repeat_and_thin_days_send_what_qualifies(
        settings, tmp_path, all_sources_transport, now, send_env, llm):
    settings.selection.allow_mid_stretch = True     # this test walks the whole ladder, "Stretch: mid level" too
    _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    first = set(_picked(tmp_path))
    _, second_calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    second = _picked(tmp_path)
    assert second and first.isdisjoint(second)
    assert sum(r["reasons"].startswith("already sent") for r in _rows(tmp_path)) == 5
    # Second day-run uses the ladder: the unverified 2-year job carries both labels.
    lambda_row = second[("backend", "Junior Backend Engineer")]
    assert lambda_row["relax_level"] == "L4"
    assert "Stretch: asks ~2 yrs" in lambda_row["labels"] and "Eligibility unverified" in lambda_row["labels"]
    # Run 3: one job still qualifies, so a 1-job digest goes out and its subject says so.
    _, third_calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    assert [m["Subject"] for m in third_calls] == ["Job digest 2026-10-05: 1 job (1 AI, 0 backend)"]
    assert "Stretch: mid level" in _picked(tmp_path)[("ai", "LLM Engineer II")]["labels"]
    # Run 4: nothing qualifies, so no digest and no alert; the run is still logged.
    fourth, fourth_calls = _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm)
    assert fourth_calls == [] and fourth["digest"] == "none: 0 qualifying jobs" and fourth["pdf"] is None
    assert state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]["digest"] == "none: 0 qualifying jobs"


def test_paused_does_nothing(settings, tmp_path, all_sources_transport, now):
    settings.paused = True
    result, sent_calls = _run(settings, tmp_path, all_sources_transport, now)
    assert result["status"] == "paused"
    assert all_sources_transport.calls == [] and sent_calls == []
    assert not (tmp_path / "state").exists()


def test_all_sources_failing_raises_and_logs_run(settings, tmp_path, now):
    settings.http.attempts = 1
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    with pytest.raises(RuntimeError, match="all sources failed"):
        _run(settings, tmp_path, transport, now)
    runs = state.read_jsonl(tmp_path / "state" / state.RUNS)
    assert runs[0]["status"].startswith("failed")


# ---- score cache key (rubric version, model, CV) ------------------------------------

def test_cv_change_triggers_rescoring(settings, tmp_path, all_sources_transport, now, llm, monkeypatch):
    first, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    monkeypatch.setenv("CV_MD", "a different CV text")
    second, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert second["llm"]["cached"] == 0 and second["llm"]["jobs_scored"] == first["llm"]["jobs_scored"]


def test_rubric_change_triggers_rescoring(settings, tmp_path, all_sources_transport, now, llm, monkeypatch):
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    monkeypatch.setattr(pipeline, "RUBRIC_VERSION", "rubric-test-next")
    second, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert second["llm"]["cached"] == 0 and second["llm"]["rubric_version"] == "rubric-test-next"


def test_rescoring_counted_generic_jobs_does_not_use_the_daily_cap_again(
        settings, tmp_path, all_sources_transport, now, llm, monkeypatch):
    first, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    assert first["llm"]["generic_sent"] == 2      # "Software Engineer (Product)" and "Junior Python Developer"
    settings.llm.max_generic_swe_per_day = 2
    monkeypatch.setattr(pipeline, "RUBRIC_VERSION", "rubric-test-next")
    second, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "Software Engineer (Product)")
    assert row["llm_status"] == "scored" and second["llm"]["generic_sent"] == 0


def test_cache_stores_neither_cv_nor_its_hash(settings, tmp_path, all_sources_transport, now, llm):
    import hashlib, os
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    cv = os.environ["CV_MD"]
    stored = (tmp_path / "state" / state.SCORE_CACHE).read_text(encoding="utf-8")
    assert CV_MARKER not in stored and hashlib.sha256(cv.encode()).hexdigest() not in stored
    row = state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE)[0]
    assert row["rubric_version"] == pipeline.RUBRIC_VERSION and len(row["key"]) == 32



# ---- item 1: caps defer, junior first, carry over to later days ----------------------

def test_capped_jobs_carry_over_and_are_scored_the_next_day(settings, tmp_path, all_sources_transport, now, llm):
    from datetime import timedelta
    settings.llm.max_generic_swe_per_day = 1
    day1, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    rows1 = {r["title"]: r for r in _rows(tmp_path)}
    # Junior marker first: "Junior Python Developer" gets the one slot, the other generic title waits.
    assert rows1["Junior Python Developer"]["llm_status"] == "scored"
    waiting = rows1["Software Engineer (Product)"]
    assert waiting["llm_status"] == "deferred" and not waiting["rejected"] and not waiting["selected"]
    assert waiting["id"] in day1["deferred"]

    calls_before = len(llm.messages.calls)
    next_day = now + timedelta(days=1)
    day2 = pipeline.run(settings, "dry-run", tmp_path / "out", tmp_path / "state",
                        client=make_client(transport=all_sources_transport), now=next_day,
                        scorer_factory=llm.factory)
    rows2 = {r["title"]: r for r in csv.DictReader((tmp_path / "out" / "2026-10-06" / "candidates.csv").open())}
    assert rows2["Software Engineer (Product)"]["llm_status"] == "scored"     # carried over and scored
    assert rows2["Junior Python Developer"]["llm_status"] == "cached"          # not re-scored
    assert len(llm.messages.calls) == calls_before + 1 and day2["llm"]["generic_sent"] == 1


def test_board_jobs_have_their_own_cap(settings, tmp_path, now, fake_llm):
    from test_boards import board_transport, boards_only
    from jobdigest.sources.ats import BoardSource
    BoardSource._requests_per_ats.clear()
    settings = boards_only(settings)
    settings.llm.max_board_llm_per_day = 1
    settings.llm.max_generic_swe_per_day = 0           # the aggregator cap must not limit board jobs
    result = pipeline.run(settings, "dry-run", tmp_path / "out", tmp_path / "state",
                          client=make_client(transport=board_transport()), now=now, scorer_factory=fake_llm.factory)
    rows = {r["title"]: r for r in _rows(tmp_path)}
    assert result["llm"]["board_sent"] == 1
    assert rows["Junior Backend Engineer"]["llm_status"] == "scored"            # junior, newest
    assert rows["Junior Ubuntu Software Engineer"]["llm_status"] == "deferred"  # junior, older: waits


# ---- M7 links, item 2 borderline, item 3 failure alerts -----------------------------

def _with_links(transport, dead_fragment):
    """Link checks use HEAD: answer them here (404 for one job), pass data fetches to the fixture transport."""
    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(404 if dead_fragment in str(request.url) else 200)
        return transport.handle_request(request)
    return httpx.MockTransport(handler)


def test_dead_apply_link_is_dropped_and_replaced(settings, tmp_path, all_sources_transport, now, llm):
    settings.links.enabled = True
    transport = _with_links(all_sources_transport, "302-junior-machine-learning-engineer")
    result, _ = _run(settings, tmp_path, transport, now, llm=llm)
    rows = {r["title"]: r for r in _rows(tmp_path)}
    dead = rows["Junior Machine Learning Engineer"]
    assert dead["rejected"] and "apply link dead (HTTP 404); replaced by the next candidate" in dead["reasons"]
    assert not dead["selected"] and sum(1 for r in rows.values() if r["selected"]) == 5   # the CSV shows the replacement
    assert sum(s["selected"] for s in result["sources"].values()) == 5 and result["sources"]["Jobicy"]["selected"] == 1
    assert rows["Junior ML Engineer"]["selected"]                      # the next AI candidate took the slot
    assert len(result["selected"]["ai"]) == 3 and result["links"]["dead"] == 1


class TwoScores(FakeMessages):
    """First score per title from `first`, a later score from `second` (or raise if `second` is an exception)."""
    def __init__(self, first, second):
        super().__init__(overrides={})
        self.first, self.second, self.seen = first, second, {}

    def create(self, **kwargs):
        content = kwargs["messages"][0]["content"]
        for title in self.first:
            if f"title: {title}\n" in content:
                count = self.seen[title] = self.seen.get(title, 0) + 1
                if count == 1:
                    self.overrides[title] = {**FITS.get(title, {}), "fit_score": self.first[title]}
                elif isinstance(self.second.get(title), Exception):
                    self.calls.append(kwargs)
                    raise self.second[title]
                else:
                    self.overrides[title] = {**FITS.get(title, {}), "fit_score": self.second[title]}
        for title, override in FITS.items():
            self.overrides.setdefault(title, override)
        return super().create(**kwargs)


def _two_score_llm(fake_llm, first, second):
    from jobdigest.llm import Scorer
    messages = TwoScores(first, second)
    fake_llm.messages = messages
    fake_llm.factory = lambda cfg, cv: Scorer(cfg, cv, client=SimpleNamespace(messages=messages))
    return fake_llm


def test_borderline_pick_is_rescored_and_the_lower_fit_used(settings, tmp_path, all_sources_transport, now, fake_llm):
    llm = _two_score_llm(fake_llm, {"Junior Python Developer": 62}, {"Junior Python Developer": 36})
    result, _ = _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    dropped = next(r for r in _rows(tmp_path) if r["title"] == "Junior Python Developer")
    assert dropped["rejected"] and not dropped["selected"]           # below the floor after the re-score
    assert sum(1 for r in _rows(tmp_path) if r["selected"]) == sum(len(v) for v in result["selected"].values())


def test_borderline_rescore_lowers_fit(settings, tmp_path, all_sources_transport, now, fake_llm):
    llm = _two_score_llm(fake_llm, {"Junior Python Developer": 62}, {"Junior Python Developer": 55})
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "Junior Python Developer")
    assert "borderline recheck: fit 62 then 55, using 55" in row["reasons"]
    assert row["fit_score"] == "55"
    assert not row["selected"] or "Lower match" in row["labels"]     # L2 now: a stronger job may take the slot
    checked = {r["content_key"]: r for r in state.read_jsonl(tmp_path / "state" / state.SCORE_CACHE) if r.get("fit_checks")}
    python_dev = checked["omicron|junior python developer"]
    assert python_dev["fit_checks"] == [62, 55] and python_dev["assessment"]["fit_score"] == 55
    assert "zeta|full stack developer" in checked   # the job that moved up into the slot was re-checked too
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)       # next run: already checked, no third score
    assert llm.messages.seen["Junior Python Developer"] == 2


def test_failed_borderline_recheck_keeps_the_first_score(settings, tmp_path, all_sources_transport, now, fake_llm):
    import anthropic
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.test"))
    llm = _two_score_llm(fake_llm, {"Junior Python Developer": 62}, {"Junior Python Developer": error})
    _run(settings, tmp_path, all_sources_transport, now, llm=llm)
    row = next(r for r in _rows(tmp_path) if r["title"] == "Junior Python Developer")
    assert "borderline recheck skipped (call cap or error)" in row["reasons"]
    assert row["fit_score"] == "62" and row["selected"]


def test_all_sources_failing_alerts_once_per_day_in_send_mode(settings, tmp_path, now, send_env):
    settings.http.attempts = 1
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    sent = []
    for _ in range(2):
        with pytest.raises(RuntimeError, match="all sources failed"):
            pipeline.run(settings, "send", tmp_path / "out", tmp_path / "state", client=make_client(transport=transport),
                         now=now, send_fn=sent.append)
    assert [m["Subject"] for m in sent] == [
        "Job digest alert 2026-10-05: All job sources failed this run; no digest was built."]


def test_email_failure_is_recorded_alerted_and_fails_the_run(settings, tmp_path, all_sources_transport, now, send_env, llm):
    attempts = []
    def failing_send(msg):
        attempts.append(msg["Subject"])
        raise smtplib.SMTPServerDisconnected("connection lost")
    with pytest.raises(smtplib.SMTPServerDisconnected):
        _run(settings, tmp_path, all_sources_transport, now, mode="send", llm=llm, send_fn=failing_send)
    assert attempts[0].startswith("Job digest 2026-10-05: 5 jobs") and attempts[1].startswith("Job digest alert")
    run = state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]
    assert run["status"] == "failed: email: SMTPServerDisconnected"
    assert not (tmp_path / "state" / state.SENT).exists()               # nothing recorded as sent


def test_monday_dry_run_writes_previews_only(settings, tmp_path, all_sources_transport, now, llm):
    result, sent_calls = _run(settings, tmp_path, all_sources_transport, now, llm=llm)   # 2026-10-05 is a Monday
    out = tmp_path / "out" / "2026-10-05"
    assert sent_calls == [] and not result.get("weekly_sent")
    weekly = (out / "weekly-preview.txt").read_text(encoding="utf-8")
    assert "Job digest weekly status, 2026-09-29 to 2026-10-05" in weekly and "LLM spend this month" in weekly
    # One run this week (5 picks): the six days without a run are short and empty.
    assert "- short days: 6 of 7 (fewer than 5 jobs), empty days: 6" in weekly
    run = state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]
    rows = list(csv.DictReader((out / "candidates.csv").open(encoding="utf-8")))
    assert sum(n for k, n in run["rejections"].items() if k != "stale") == sum(1 for r in rows if r["rejected"])
    assert "other" not in run["rejections"]                              # every fixture reason has a category
    top = max(run["rejections"], key=run["rejections"].get)
    assert f"top rejections: {top} {run['rejections'][top]}" in weekly


def test_weekly_email_failure_logs_run_and_fails_without_resending_digest(
        settings, tmp_path, all_sources_transport, now, send_env, llm):
    attempts = []

    def flaky(msg):   # the digest goes out, the weekly status email fails (2026-10-05 is a Monday)
        attempts.append(msg["Subject"])
        if "weekly status" in msg["Subject"]:
            raise smtplib.SMTPServerDisconnected("gone")

    with pytest.raises(smtplib.SMTPServerDisconnected):
        _run(settings, tmp_path, all_sources_transport, now, mode="send", send_fn=flaky, llm=llm)
    assert len(attempts) == 2 and attempts[0].startswith("Job digest 2026-10-05: 5 jobs")
    run = state.read_jsonl(tmp_path / "state" / state.RUNS)[-1]
    assert run["status"] == "failed: weekly email: SMTPServerDisconnected"
    assert "gone" in run["weekly_error"] and not run.get("weekly_sent")
    assert len(state.read_jsonl(tmp_path / "state" / state.SENT)) == 5    # digest recorded once, not resent


def test_dry_run_resolves_pick_links_caches_and_counts(settings, tmp_path, all_sources_transport, now, llm):
    settings.links.resolve, settings.links.resolve_delay_seconds = True, 0
    pages = []

    def handler(request):   # API and feed URLs come from the fixtures; listing pages are blocked (403)
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if path.startswith(("/remote-jobs/", "/companies/", "/jobs/", "/job/")) and "/api/" not in path:
            pages.append(str(request.url))
            return httpx.Response(403)
        return all_sources_transport.handle_request(request)

    result, _ = _run(settings, tmp_path, httpx.MockTransport(handler), now, llm=llm)
    counts = result["apply_links"]
    assert sum(r["direct"] + r["board_link"] for r in counts["picks"].values()) == 5
    assert sum(r["direct"] + r["board_link"] for r in counts["passed_rules"].values()) >= 5
    rows = state.read_jsonl(tmp_path / "state" / state.APPLY_LINKS)
    assert rows and all(not r["resolved"] for r in rows)
    hosts = [p.split("/")[2] for p in pages]
    assert pages and len(hosts) == len(set(hosts))                    # after a 403 the host is not asked again
    csv_rows = _rows(tmp_path)
    assert all(r["apply_link"] and r["listing_url"] for r in csv_rows)
    assert not (tmp_path / "state" / state.SENT).exists()
