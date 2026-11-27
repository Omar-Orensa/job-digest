"""Gmail SMTP delivery (app password) with the PDF attached."""
from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from jobdigest import select
from jobdigest.config import require_env
from jobdigest.models import Candidate
from jobdigest.select import LOCAL

log = logging.getLogger(__name__)

SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465


def build_digest_message(
    picked: dict[str, list[Candidate]], pdf_path: Path, digest_date: str, sender: str, to: str
) -> EmailMessage:
    local = picked.get(LOCAL, [])
    jobs = [c for bucket, cands in picked.items() if bucket != LOCAL for c in cands]
    ai = sum(1 for c in jobs if c.category == "ai")
    noun = "job" if len(jobs) == 1 else "jobs"
    msg = EmailMessage()
    if LOCAL in picked:   # the local section is on
        msg["Subject"] = f"Job digest {digest_date}: {len(local)} in Egypt + {len(jobs)} remote"
    else:
        msg["Subject"] = f"Job digest {digest_date}: {len(jobs)} {noun} ({ai} AI, {len(jobs) - ai} backend)"
    msg["From"] = sender
    msg["To"] = to
    lines = [f"- [{'AI' if c.category == 'ai' else 'Backend'}] {c.job.title} at {c.job.company}: {c.job.apply_url}"
             for c in jobs]
    body = "\n".join(lines) if lines else "No matching jobs today."
    if LOCAL in picked:
        local_lines = [f"- [In Egypt] {c.job.title} at {c.job.company} ({select.local_label(c)}): {c.job.apply_url}"
                       for c in local]
        body = "\n".join([*(local_lines or ["No new roles in Egypt today."]),
                          *(lines or ["No remote picks today."])])
    msg.set_content(f"Today's picks (details in the attached PDF):\n\n{body}\n")
    msg.add_attachment(pdf_path.read_bytes(), maintype="application", subtype="pdf", filename=pdf_path.name)
    return msg


def alert_text(reasons: list[str], summary: dict) -> str:
    sources = "\n".join(
        f"- {label}: " + (f"{c.get('fresh', 0)} fresh, {c.get('passed_rules', 0)} passed, {c.get('selected', 0)} picked"
                          if c.get("ok") else f"FAILED ({c.get('error', '')})")
        for label, c in summary.get("sources", {}).items()
    )
    return "\n".join(["Job digest alert:", *[f"- {r}" for r in reasons], "", "Sources this run:", sources, ""])


def build_alert_message(reasons: list[str], summary: dict, digest_date: str, sender: str, to: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = f"Job digest alert {digest_date}: {reasons[0]}"
    msg["From"] = sender
    msg["To"] = to
    msg.set_content(alert_text(reasons, summary))
    return msg


def build_text_message(subject: str, text: str, sender: str, to: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, to
    msg.set_content(text)
    return msg


def send(msg: EmailMessage) -> None:
    _deliver(msg, require_env("GMAIL_ADDRESS"), require_env("GMAIL_APP_PASSWORD"))
    log.info("email sent to %s", msg["To"])


@retry(
    retry=retry_if_exception(lambda e: not isinstance(e, smtplib.SMTPAuthenticationError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=5, min=5, max=30),
    reraise=True,
)
def _deliver(msg: EmailMessage, address: str, password: str) -> None:
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context(), timeout=30) as smtp:
        smtp.login(address, password)
        smtp.send_message(msg)
