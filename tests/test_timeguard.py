import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from jobdigest import cli, timeguard

TZ = "Africa/Cairo"
WORKFLOW = Path(__file__).parent.parent / ".github" / "workflows"


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


# Send mode has no time window: the first trigger of the Cairo date goes ahead whenever GitHub starts it,
# and every later trigger that date skips.
@pytest.mark.parametrize("now, cairo", [
    (utc(2026, 10, 14, 5, 0), "08:00"),
    (utc(2026, 10, 14, 8, 35), "11:35"),
    (utc(2026, 10, 14, 11, 30), "14:30"),
    (utc(2026, 10, 14, 14, 0), "17:00"),
    (utc(2026, 10, 14, 18, 56), "21:56"),
])
def test_a_send_has_no_window_and_only_the_first_run_of_the_date_goes_ahead(now, cairo):
    assert timeguard.skip_reason(now, TZ, "send", [], []) is None, cairo
    first = {"digest_date": "2026-10-14", "mode": "send", "status": "ok"}
    later = now + timedelta(minutes=33)                                # the next trigger, the same Cairo date
    assert timeguard.skip_reason(later, TZ, "send", [first], []) == "a send run already finished for 2026-10-14"
    assert timeguard.skip_reason(later, TZ, "send", [], [{"sent_on": "2026-10-14"}]) == \
        "a digest was already sent for 2026-10-14"


@pytest.mark.parametrize("now, cairo", [
    (utc(2026, 10, 30, 8, 35), "10:35 on the first winter-time day (the UTC line)"),
    (utc(2026, 10, 30, 12, 0), "14:00"),
    (utc(2026, 10, 14, 21, 30), "00:30 on 2026-10-15, yesterday's slot started after midnight"),
])
def test_early_late_and_after_midnight_sends_go_ahead(now, cairo):
    yesterday = {"digest_date": "2026-10-14", "mode": "send", "status": "ok"}
    assert timeguard.skip_reason(now, TZ, "send", [yesterday], [{"sent_on": "2026-10-14"}]) is None, cairo


def test_a_scheduled_dry_run_has_no_window_but_runs_once_per_cairo_date():
    late = utc(2026, 10, 11, 15, 2)                                  # 18:02 Cairo, the real run #2
    assert timeguard.skip_reason(late, TZ, "dry-run", [], []) is None
    assert timeguard.skip_reason(late, TZ, "send", [], []) is None                    # no window for a send either
    ok = {"digest_date": "2026-10-11", "mode": "dry-run", "status": "ok"}
    assert "already finished for 2026-10-11" in timeguard.skip_reason(utc(2026, 10, 11, 15, 35), TZ, "dry-run", [ok], [])
    assert timeguard.skip_reason(utc(2026, 10, 11, 22, 30), TZ, "dry-run", [ok], []) is None   # 01:30 the next day


@pytest.mark.parametrize("cron, started, slot, late", [
    ("35 11 * * *", utc(2026, 10, 11, 15, 2, 25), "2026-10-11T11:35:00+03:00", 387),    # real run #2
    ("5 12 * * *", utc(2026, 10, 11, 15, 35, 31), "2026-10-11T12:05:00+03:00", 391),    # real run #3
    ("35 11 * * *", utc(2026, 10, 11, 8, 35, 20), "2026-10-11T11:35:00+03:00", 0),
    ("35 11 * * *", utc(2026, 10, 30, 9, 40), "2026-10-30T11:35:00+02:00", 5),          # first winter-time day
    ("35 11 * * *", utc(2026, 10, 11, 21, 30), "2026-10-11T11:35:00+03:00", 775),       # 00:30 Cairo, next day
    ("35 11 * * *", utc(2026, 10, 29, 22, 10), "2026-10-29T11:35:00+03:00", 815),       # across the switch
])
def test_lateness_is_measured_from_the_cron_slot_that_fired(cron, started, slot, late):
    timing = timeguard.slot_lateness(cron, started, TZ)
    assert (timing["slot"], timing["late_minutes"], timing["cron"], timing["timezone"]) == (slot, late, cron, TZ)
    assert timing["started"] == started.astimezone(ZoneInfo(TZ)).isoformat(timespec="seconds")


def test_lateness_needs_a_daily_cron_line():
    assert timeguard.slot_lateness("", utc(2026, 10, 11, 9), TZ) is None
    assert timeguard.slot_lateness("*/5 * * * *", utc(2026, 10, 11, 9), TZ) is None
    assert timeguard.slot_lateness("35 11 * * 1", utc(2026, 10, 11, 9), TZ) is None
    timing = timeguard.slot_lateness("35 11 * * *", utc(2026, 10, 11, 15, 2, 25), TZ)
    assert timeguard.describe_lateness(timing) == ('Scheduled slot 2026-10-11 11:35 Cairo (cron "35 11 * * *", Africa/Cairo), '
                                                   'started 2026-10-11 18:02 Cairo: 387 min late')


# The UTC lines: the slot comes from the line itself, so it moves from 11:35 to 10:35 Cairo with winter time.
@pytest.mark.parametrize("cron, started, slot, late", [
    ("35 8 * * *", utc(2026, 10, 13, 8, 40), "2026-10-13T11:35:00+03:00", 5),            # summer time
    ("5 9 * * *", utc(2026, 10, 13, 18, 56, 22), "2026-10-13T12:05:00+03:00", 591),
    ("35 8 * * *", utc(2026, 10, 30, 8, 40), "2026-10-30T10:35:00+02:00", 5),            # first winter-time day
    ("35 8 * * *", utc(2026, 10, 29, 22, 10), "2026-10-29T11:35:00+03:00", 815),         # across the switch
    ("35 8 * * *", utc(2026, 10, 30, 8, 30), "2026-10-29T11:35:00+03:00", 1435),         # before the day's slot
])
def test_lateness_of_a_utc_line_is_measured_from_its_utc_slot(cron, started, slot, late):
    timing = timeguard.slot_lateness(cron, started, TZ, "UTC")
    assert (timing["slot"], timing["late_minutes"], timing["timezone"]) == (slot, late, "UTC")
    assert timing["started"] == started.astimezone(ZoneInfo(TZ)).isoformat(timespec="seconds")


def test_utc_line_is_described_with_its_timezone():
    timing = timeguard.slot_lateness("35 8 * * *", utc(2026, 10, 30, 8, 47), TZ, "UTC")
    assert timeguard.describe_lateness(timing) == ('Scheduled slot 2026-10-30 10:35 Cairo (cron "35 8 * * *", UTC), '
                                                   'started 2026-10-30 10:47 Cairo: 12 min late')


def test_cron_timezone_comes_from_the_workflow_line(tmp_path):
    digest = WORKFLOW / "digest.yml"
    assert timeguard.cron_timezone("35 11 * * *", digest) == "Africa/Cairo"
    assert timeguard.cron_timezone("5 12 * * *", digest) == "Africa/Cairo"
    assert timeguard.cron_timezone("35 8 * * *", digest) == "UTC"             # no timezone key: GitHub uses UTC
    assert timeguard.cron_timezone("5 9 * * *", digest) == "UTC"
    assert timeguard.cron_timezone("0 3 * * *", digest) == "UTC"              # not listed
    assert timeguard.cron_timezone("35 11 * * *", tmp_path / "missing.yml") == "UTC"


def test_backup_trigger_skips_after_a_finished_run_only():
    now = utc(2026, 10, 30, 10, 5)                                   # 12:05 Cairo
    ok = {"digest_date": "2026-10-30", "mode": "dry-run", "status": "ok"}
    failed = {"digest_date": "2026-10-30", "mode": "dry-run", "status": "failed: all sources failed"}
    yesterday = {**ok, "digest_date": "2026-10-29"}
    assert "already finished" in timeguard.skip_reason(now, TZ, "dry-run", [ok], [])
    assert timeguard.skip_reason(now, TZ, "dry-run", [failed, yesterday], []) is None   # the backup retries
    assert timeguard.skip_reason(now, TZ, "send", [ok], []) is None                     # other mode
    weekly = {"digest_date": "2026-10-30", "mode": "send", "status": "failed: weekly email: SMTPException"}
    assert timeguard.skip_reason(now, TZ, "send", [weekly], []) is not None              # digest already out
    assert timeguard.skip_reason(now, TZ, "send", [], [{"sent_on": "2026-10-30"}]) is not None


def _cli(tmp_path, monkeypatch, *args):
    monkeypatch.chdir(tmp_path)                                       # no real .env is loaded
    config = Path(__file__).parent.parent / "config"
    return cli.main([*args, "--config", str(config), "--state", str(tmp_path)])


def test_one_digest_email_per_cairo_date_manual_sends_included(tmp_path, monkeypatch):
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(TZ)).date().isoformat()
    (tmp_path / "sent.jsonl").write_text(json.dumps({"id": "x", "sent_on": today}) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: pytest.fail("pipeline must not run"))
    assert _cli(tmp_path, monkeypatch, "run", "--send") == 0
    seen = {}
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: seen.update(mode=a[1]) or {"status": "ok"})
    assert _cli(tmp_path, monkeypatch, "run", "--dry-run") == 0 and seen["mode"] == "dry-run"   # dry runs still run


def test_a_scheduled_send_goes_straight_to_the_pipeline_with_no_hold(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.timeguard, "skip_reason", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: calls.append((a[1], set(k))) or {"status": "ok"})
    assert _cli(tmp_path, monkeypatch, "run", "--send", "--scheduled", "--cron", "35 11 * * *",
                "--started", "2026-10-14T18:56:00Z") == 0
    assert calls == [("send", {"use_llm", "schedule"})]               # no hook that could wait before the email
    assert not hasattr(timeguard, "hold_seconds") and not hasattr(timeguard, "WINDOW")


def test_alert_command_sends_once_per_cairo_date(tmp_path, monkeypatch):
    for var in ("GMAIL_ADDRESS", "DIGEST_TO", "GMAIL_APP_PASSWORD"):
        monkeypatch.setenv(var, "me@gmail.com")
    sent = []
    monkeypatch.setattr(cli.mailer, "send", sent.append)
    assert _cli(tmp_path, monkeypatch, "alert", "The digest workflow failed. Log: https://x") == 0
    assert len(sent) == 1 and sent[0]["Subject"].startswith("Job digest alert ")
    assert "https://x" in sent[0].get_content()
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(TZ)).date().isoformat()
    (tmp_path / "runs.jsonl").write_text(json.dumps({"digest_date": today, "alert_sent": True}) + "\n", encoding="utf-8")
    assert _cli(tmp_path, monkeypatch, "alert", "again") == 0 and len(sent) == 1   # the run already alerted today


def test_cli_scheduled_skip_does_no_work_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: pytest.fail("pipeline must not run"))
    monkeypatch.setattr(cli.timeguard, "skip_reason", lambda *a: "a send run already finished for 2026-10-11 (test)")
    page = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    assert _cli(tmp_path, monkeypatch, "run", "--send", "--scheduled", "--cron", "35 11 * * *",
                "--started", "2026-10-11T15:02:25Z") == 0
    skip = (tmp_path / "out" / "skip.txt").read_text(encoding="utf-8").splitlines()
    assert skip == ["scheduled run skipped: a send run already finished for 2026-10-11 (test)", "Mode: send",
                    'Scheduled slot 2026-10-11 11:35 Cairo (cron "35 11 * * *", Africa/Cairo), started 2026-10-11 18:02 Cairo: '
                    '387 min late']
    assert page.read_text(encoding="utf-8").split("\n\n") == [*skip[1:], f"**{skip[0]}**", ""]
    assert not (tmp_path / "runs.jsonl").exists()                     # a skip writes no runs.jsonl row


def test_send_and_paused_skips_write_skip_txt_too(tmp_path, monkeypatch):
    today = datetime.now(timezone.utc).astimezone(ZoneInfo(TZ)).date().isoformat()
    (tmp_path / "sent.jsonl").write_text(json.dumps({"id": "x", "sent_on": today}) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: pytest.fail("pipeline must not run"))
    assert _cli(tmp_path, monkeypatch, "run", "--send") == 0
    assert (tmp_path / "out" / "skip.txt").read_text(encoding="utf-8").startswith(
        f"send skipped: a digest was already sent for {today}\nMode: send")
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: {"status": "paused"})
    assert _cli(tmp_path, monkeypatch, "run", "--dry-run") == 0
    assert "paused: true" in (tmp_path / "out" / "skip.txt").read_text(encoding="utf-8")


def test_scheduled_runs_pass_their_lateness_to_the_run_row(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli.timeguard, "skip_reason", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: seen.append(k["schedule"]) or {"status": "ok"})
    assert _cli(tmp_path, monkeypatch, "run", "--dry-run", "--scheduled", "--cron", "5 12 * * *",
                "--started", "2026-10-11T15:35:31+00:00") == 0
    assert _cli(tmp_path, monkeypatch, "run", "--dry-run") == 0
    assert seen[0]["late_minutes"] == 391 and seen[0]["slot"] == "2026-10-11T12:05:00+03:00" and seen[1] is None
    assert seen[0]["timezone"] == TZ
    assert not (tmp_path / "out" / "skip.txt").exists()


def test_a_utc_trigger_records_its_line_and_timezone(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli.timeguard, "skip_reason", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "run", lambda *a, **k: seen.append(k["schedule"]) or {"status": "ok"})
    page = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    assert _cli(tmp_path, monkeypatch, "run", "--dry-run", "--scheduled", "--cron", "5 9 * * *",
                "--started", "2026-10-13T09:12:00Z") == 0
    assert seen == [{"cron": "5 9 * * *", "timezone": "UTC", "slot": "2026-10-13T12:05:00+03:00",
                     "started": "2026-10-13T12:12:00+03:00", "late_minutes": 7}]
    assert 'Scheduled slot 2026-10-13 12:05 Cairo (cron "5 9 * * *", UTC), started 2026-10-13 12:12 Cairo: 7 min late' \
        in page.read_text(encoding="utf-8")


def test_utc_duplicate_trigger_skips_after_the_cairo_run():
    # The Cairo 11:35 line built today's digest; the UTC 08:35 line for the same day then skips.
    ok = {"digest_date": "2026-10-13", "mode": "dry-run", "status": "ok"}
    assert "already finished for 2026-10-13" in timeguard.skip_reason(utc(2026, 10, 13, 9, 0), TZ, "dry-run", [ok], [])


# ---- the workflow file itself ------------------------------------------------------

def _workflow(name):
    return yaml.safe_load((WORKFLOW / name).read_text(encoding="utf-8"))


def test_digest_workflow_sends_only_in_send_mode():
    wf = _workflow("digest.yml")
    triggers = wf[True]                                    # YAML 1.1 reads the "on" key as True
    assert set(triggers) == {"schedule", "workflow_dispatch"}   # no push trigger: bot commits cannot loop
    assert [(s["cron"], s.get("timezone")) for s in triggers["schedule"]] == [
        ("35 11 * * *", "Africa/Cairo"), ("5 12 * * *", "Africa/Cairo"),
        ("35 8 * * *", None), ("5 9 * * *", None)]                         # the UTC experiment lines
    manual = triggers["workflow_dispatch"]["inputs"]["mode"]
    assert manual["options"] == ["dry-run", "test-send"] and manual["default"] == "dry-run"
    assert wf["concurrency"]["group"] == "digest" and wf["jobs"]["digest"]["timeout-minutes"] == 75   # no hold
    steps = {s.get("name") or s.get("uses", s.get("run", "")).split("@")[0]: s for s in wf["jobs"]["digest"]["steps"]}
    assert steps["actions/checkout"]["with"]["ref"] == "${{ github.ref_name }}"   # branch tip, not the event's SHA
    choose = steps["Choose the mode"]["run"]
    assert "load_settings(Path('config')).schedule_mode" in choose and 'test-send" ]; then\n  mode=send' in choose
    build = steps["Build the digest (and send it in send mode)"]
    for secret in ("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "DIGEST_TO"):  # a dry run never receives Gmail secrets
        assert build["env"][secret] == f"${{{{ steps.mode.outputs.mode == 'send' && secrets.{secret} || '' }}}}"
    commands = [line.split("#")[0].strip() for line in build["run"].splitlines() if "jobdigest" in line]
    assert commands == ['python -m jobdigest run "--$MODE" --scheduled --cron "$SCHEDULE" --started "$RUN_STARTED"',
                        'python -m jobdigest run --dry-run --local',
                        'python -m jobdigest run "--$MODE"']
    # The local section can be turned on for a manual dry run only: never for a scheduled run or a test-send.
    assert 'elif [ "$MODE" = "dry-run" ] && [ "$LOCAL" = "true" ]; then' in build["run"]
    assert build["env"]["LOCAL"] == "${{ inputs.local }}"
    local = triggers["workflow_dispatch"]["inputs"]["local"]
    assert local["type"] == "boolean" and local["default"] is False
    assert build["env"]["SCHEDULE"] == "${{ github.event.schedule }}"           # the cron line that fired
    first = wf["jobs"]["digest"]["steps"][0]                                      # before setup, so setup is not lateness
    assert first["name"] == "Note the start time" and "RUN_STARTED=" in first["run"] and "GITHUB_ENV" in first["run"]
    assert "sent.jsonl" in steps["Commit state"]["run"]
    alert = steps["Email a failure alert"]
    assert alert["if"] == "failure() && steps.mode.outputs.mode == 'send'" and "jobdigest alert" in alert["run"]
    upload = steps["Upload the PDF and out/"]
    assert upload["with"]["path"] == "out/" and upload["with"]["retention-days"] == 7


@pytest.mark.parametrize("name", ["digest.yml", "tests.yml"])
def test_every_action_is_pinned_to_a_commit_sha(name):
    uses = re.findall(r"uses:\s*(\S+)", (WORKFLOW / name).read_text(encoding="utf-8"))
    assert uses and all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses), uses


def test_state_only_pushes_skip_the_test_workflow():
    assert _workflow("tests.yml")[True]["push"]["paths-ignore"] == ["state/**"]


def test_state_files_merge_by_union_and_downloaded_artifacts_are_ignored():
    root = WORKFLOW.parent.parent
    attributes = [l for l in (root / ".gitattributes").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    assert attributes == ["state/*.jsonl merge=union"]
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/digest-*/" in ignored and "/state-*/" in ignored and "state/" not in ignored
