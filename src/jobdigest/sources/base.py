from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

import httpx

from jobdigest import http
from jobdigest.config import HttpSettings, SourceSettings
from jobdigest.models import Job

log = logging.getLogger(__name__)


class BaseSource:
    """Shared plumbing: polite pacing between requests, retries, malformed-item isolation."""

    name: str    # key in settings.yaml
    label: str   # shown in the PDF and in per-source counts

    def __init__(
        self,
        settings: SourceSettings,
        http_settings: HttpSettings,
        client: httpx.Client,
        max_age_days: int,
        now: datetime | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self.http = http_settings
        self.client = client
        self.cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=max_age_days)
        self.sleep = sleep
        self._requests = 0

    def fetch(self) -> list[Job]:
        raise NotImplementedError

    def _pause(self) -> None:
        if self._requests:
            self.sleep(self.settings.delay_seconds)
        self._requests += 1

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        self._pause()
        return http.get_json(self.client, url, params, attempts=self.http.attempts)

    def get_text(self, url: str) -> str:
        self._pause()
        return http.get_text(self.client, url, attempts=self.http.attempts)

    def parse_many(self, raws: Iterable[Any], parse: Callable[[Any], Job | None]) -> list[Job]:
        """Parse items, skipping malformed ones and duplicates within this source."""
        jobs: dict[str, Job] = {}
        for raw in raws:
            try:
                job = parse(raw)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                log.warning("%s: skipping malformed item: %s", self.name, exc)
                continue
            if job is not None:
                jobs.setdefault(job.source_job_id, job)
        return list(jobs.values())
