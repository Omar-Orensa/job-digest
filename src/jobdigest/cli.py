from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from jobdigest import alerts, mailer, pipeline, state, timeguard
from jobdigest.config import load_dotenv, load_settings, require_env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobdigest", description="Daily junior remote job digest.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="build today's digest")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="mode", action="store_const", const="dry-run",
                      help="build PDF and candidates.csv only; no email, never writes sent.jsonl (default)")
    mode.add_argument("--send", dest="mode", action="store_const", const="send",
                      help="also email the PDF and record sent jobs")
    run.set_defaults(mode="dry-run")
    run.add_argument("--config", type=Path, default=Path("config"))
    run.add_argument("--out", type=Path, default=Path("out"))
    run.add_argument("--state", type=Path, default=Path("state"))
    run.add_argument("--no-llm", action="store_true", help="skip LLM scoring (no cost); picks are labeled Not AI-scored")
    run.add_argument("--local", action="store_true",
                     help="dry runs only: turn on the In Egypt section for this run (settings.yaml local.enabled)")
    run.add_argument("--scheduled", action="store_true",
                     help="scheduled trigger: at most one finished run per mode and Cairo date (M8)")
    run.add_argument("--cron", default="", help="scheduled trigger: the cron line that fired (github.event.schedule)")
    run.add_argument("--started", type=_utc, default=None,
                     help="scheduled trigger: when the workflow job started (ISO 8601), for the lateness")
    run.add_argument("-v", "--verbose", action="store_true")

    alert = sub.add_parser("alert", help="email a failure alert (once per Cairo date; used by the workflow)")
    alert.add_argument("message")
    alert.add_argument("--config", type=Path, default=Path("config"))
    alert.add_argument("--state", type=Path, default=Path("state"))

    args = parser.parse_args(argv)
    if getattr(args, "local", False) and args.mode != "dry-run":
        parser.error("--local works with --dry-run only; turn the local section on in settings.yaml to send it")
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # "anthropic" logs full request bodies (which contain the CV) at DEBUG: keep it at WARNING even with -v.
    for noisy in ("httpx", "httpcore", "anthropic", "fontTools", "weasyprint"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_dotenv(Path(".env"))

    settings = load_settings(args.config)
    log = logging.getLogger("jobdigest")
    if getattr(args, "local", False):   # a dry run never emails and never writes sent.jsonl
        settings.local.enabled = True
    if args.command == "alert":
        return _alert(settings, args.state, args.message)
    now = datetime.now(timezone.utc)
    sent = state.read_jsonl(args.state / state.SENT)
    timing, notes = None, [f"Mode: {args.mode}"]
    if args.scheduled:
        workflow = args.config.parent / ".github" / "workflows" / "digest.yml"   # which timezone the line uses
        timing = timeguard.slot_lateness(args.cron, args.started or now, settings.timezone,
                                         timeguard.cron_timezone(args.cron, workflow))
        notes.append(timeguard.describe_lateness(timing) if timing else f'Lateness unknown (cron "{args.cron}")')
        log.info(notes[-1])
        _step_summary(notes)
        reason = timeguard.skip_reason(now, settings.timezone, args.mode, state.read_jsonl(args.state / state.RUNS), sent)
        if reason:
            return _skipped(args.out, f"scheduled run skipped: {reason}", notes)
    if args.mode == "send" and (reason := timeguard.sent_today(now, settings.timezone, sent)):
        # one digest email per Cairo date, manual sends included
        return _skipped(args.out, f"send skipped: {reason}", notes)

    summary = pipeline.run(settings, args.mode, args.out, args.state, use_llm=not args.no_llm,
                           schedule=timing)
    if summary.get("status") == "paused":
        return _skipped(args.out, "run skipped: paused: true in config/settings.yaml", notes)
    log.info("run finished: %s", summary)
    return 0


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def _step_summary(lines: list[str]) -> None:
    """Append lines to the GitHub run summary page; does nothing outside a workflow."""
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as f:
            f.write("".join(f"{line}\n\n" for line in lines))


def _skipped(out: Path, reason: str, notes: list[str]) -> int:
    """Log a skip and show it on the run summary page and in out/skip.txt (so the run's artifact says why)."""
    logging.getLogger("jobdigest").info(reason)
    _step_summary([f"**{reason}**"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "skip.txt").write_text("\n".join([reason, *notes]) + "\n", encoding="utf-8")
    return 0


def _alert(settings, state_dir: Path, message: str) -> int:
    """Email a short alert unless one already went out today (the run itself may have sent it)."""
    today = datetime.now(ZoneInfo(settings.timezone)).date().isoformat()
    if alerts.already_alerted(state.read_jsonl(state_dir / state.RUNS), today):
        logging.getLogger("jobdigest").info("alert skipped: an alert was already sent for %s", today)
        return 0
    sender, to = require_env("GMAIL_ADDRESS"), require_env("DIGEST_TO")
    mailer.send(mailer.build_text_message(f"Job digest alert {today}: {message[:80]}", message + "\n", sender, to))
    return 0
