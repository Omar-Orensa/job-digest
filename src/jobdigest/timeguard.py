"""Second check for scheduled runs (M8): GitHub's cron uses timezone "Africa/Cairo", and this guard re-checks
the Cairo time with zoneinfo + tzdata, so a wrong offset around Egypt's summer-time changes cannot double-run.

A scheduled run proceeds only if no earlier run of its mode finished its work for the Cairo date, so a
backup trigger covers a dropped or failed earlier one and does nothing after a good one. There is no time
window and no hold, in either mode: whenever GitHub starts the first trigger of the Cairo date (even hours
late, or after midnight for the previous day's slot), it builds that date's digest and a send emails it at
once. Manual runs (workflow_dispatch, local) skip this guard.
Every send-mode run, manual or scheduled, also checks sent_today: at most one digest email per Cairo date.
slot_lateness records how late GitHub started a scheduled run, from the slot of the cron line that fired, read
in that line's own timezone (cron_timezone: Africa/Cairo, or UTC for a line without a timezone key).
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

def finished(run: dict[str, Any]) -> bool:
    """The run did its job: a digest (or none) was decided; a failed weekly email does not undo a sent digest."""
    status = str(run.get("status", ""))
    return status == "ok" or status.startswith("failed: weekly email")


def skip_reason(now: datetime, tz: str, mode: str, runs: list[dict[str, Any]], sent: list[dict[str, Any]]) -> str | None:
    """Why a scheduled run should not proceed, or None to go ahead."""
    today = now.astimezone(ZoneInfo(tz)).date().isoformat()
    if any(r.get("digest_date") == today and r.get("mode") == mode and finished(r) for r in runs):
        return f"a {mode} run already finished for {today}"
    if mode == "send":
        return sent_today(now, tz, sent)
    return None


def sent_today(now: datetime, tz: str, sent: list[dict[str, Any]]) -> str | None:
    """Why a send-mode run must not email a digest today (one was already sent), or None."""
    today = now.astimezone(ZoneInfo(tz)).date().isoformat()
    if any(r.get("sent_on") == today for r in sent):
        return f"a digest was already sent for {today}"
    return None


def cron_timezone(cron: str, workflow: Path) -> str:
    """The timezone of the workflow's schedule line `cron`. GitHub reads a line without a timezone key (or one
    this file does not list) in UTC."""
    try:
        wf = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
    except OSError:
        return "UTC"
    triggers = wf.get("on", wf.get(True)) or {}            # YAML 1.1 reads the "on" key as True
    return next((s.get("timezone", "UTC") for s in triggers.get("schedule", []) if s.get("cron") == cron), "UTC")


def slot_lateness(cron: str, started: datetime, tz: str, cron_tz: str | None = None) -> dict[str, Any] | None:
    """How late a scheduled run started. `cron` is the line that fired (github.event.schedule), read in its own
    timezone `cron_tz` (default `tz`); the slot is its last occurrence at or before `started`, shown in `tz`.
    None unless the line is a daily "M H * * *"."""
    fields = cron.split()
    if len(fields) != 5 or fields[2:] != ["*", "*", "*"] or not (fields[0].isdigit() and fields[1].isdigit()):
        return None
    cron_tz = cron_tz or tz
    zone = ZoneInfo(cron_tz)
    local = started.astimezone(zone)
    at = time(int(fields[1]), int(fields[0]))
    day = local.date() if local.time() >= at else local.date() - timedelta(days=1)
    slot = datetime.combine(day, at, zone)
    # Subtract in UTC: aware datetimes sharing a tzinfo subtract by wall clock, wrong across a summer-time change.
    late = started.astimezone(timezone.utc) - slot.astimezone(timezone.utc)
    shown = ZoneInfo(tz)
    return {"cron": cron, "timezone": cron_tz, "slot": slot.astimezone(shown).isoformat(),
            "started": started.astimezone(shown).isoformat(timespec="seconds"),
            "late_minutes": round(late.total_seconds() / 60)}


def describe_lateness(timing: dict[str, Any]) -> str:
    slot, started = datetime.fromisoformat(timing["slot"]), datetime.fromisoformat(timing["started"])
    return (f'Scheduled slot {slot:%Y-%m-%d %H:%M} Cairo (cron "{timing["cron"]}", {timing["timezone"]}), '
            f'started {started:%Y-%m-%d %H:%M} Cairo: {timing["late_minutes"]} min late')
