import smtplib
from datetime import timedelta
from unittest import mock

import pytest

from jobdigest import mailer
from jobdigest.models import Candidate, Job


def _cand(now, title):
    job = Job(source="Himalayas", source_job_id=title, title=title, company="Co", listing_url="https://h.test/1",
              apply_url="https://h.test/1", posted_at=now - timedelta(days=1))
    return Candidate(job=job, category="ai", selected=True)


def test_build_digest_message(tmp_path, now):
    pdf_path = tmp_path / "job-digest-2026-10-05.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    msg = mailer.build_digest_message(
        {"ai": [_cand(now, "ML Engineer")], "backend": []}, pdf_path, "2026-10-05", "me@gmail.com", "me@gmail.com"
    )
    assert msg["Subject"] == "Job digest 2026-10-05: 1 job (1 AI, 0 backend)"
    body = msg.get_body(preferencelist=("plain",)).get_content()
    assert "[AI] ML Engineer at Co: https://h.test/1" in body
    attachments = list(msg.iter_attachments())
    assert [a.get_filename() for a in attachments] == ["job-digest-2026-10-05.pdf"]
    assert attachments[0].get_content() == b"%PDF-1.7 test"


def test_send_uses_ssl_and_app_password(monkeypatch, tmp_path, now):
    monkeypatch.setenv("GMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-pass")
    with mock.patch("smtplib.SMTP_SSL") as smtp_cls:
        mailer.send(mailer.EmailMessage())
    smtp_cls.assert_called_once()
    assert smtp_cls.call_args.args[:2] == ("smtp.gmail.com", 465)
    smtp_cls.return_value.__enter__.return_value.login.assert_called_once_with("me@gmail.com", "app-pass")


def test_auth_error_is_not_retried(monkeypatch):
    monkeypatch.setenv("GMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "wrong")
    with mock.patch("smtplib.SMTP_SSL") as smtp_cls:
        smtp_cls.return_value.__enter__.return_value.login.side_effect = smtplib.SMTPAuthenticationError(535, b"bad")
        with pytest.raises(smtplib.SMTPAuthenticationError):
            mailer.send(mailer.EmailMessage())
    assert smtp_cls.call_count == 1


def test_missing_credentials_fail_fast(monkeypatch):
    monkeypatch.delenv("GMAIL_ADDRESS", raising=False)
    with pytest.raises(RuntimeError, match="GMAIL_ADDRESS"):
        mailer.send(mailer.EmailMessage())
