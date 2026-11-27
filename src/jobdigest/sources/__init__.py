from __future__ import annotations

import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx

from jobdigest.config import Settings
from jobdigest.filters import cooldown_until
from jobdigest.sources.arbeitnow import ArbeitnowSource
from jobdigest.sources.ats import AshbySource, GreenhouseSource, LeverSource, WorkableSource
from jobdigest.sources.base import BaseSource
from jobdigest.sources.himalayas import HimalayasSource
from jobdigest.sources.jobicy import JobicySource
from jobdigest.sources.remoteok import RemoteOKSource
from jobdigest.sources.remotive import RemotiveSource
from jobdigest.sources.weworkremotely import WeWorkRemotelySource
from jobdigest.sources.workingnomads import WorkingNomadsSource

REGISTRY: dict[str, type[BaseSource]] = {
    cls.name: cls
    for cls in (
        HimalayasSource, RemotiveSource, RemoteOKSource, JobicySource,
        WeWorkRemotelySource, WorkingNomadsSource, ArbeitnowSource,
    )
}
BOARD_REGISTRY = {"greenhouse": GreenhouseSource, "ashby": AshbySource, "lever": LeverSource,
                  "workable": WorkableSource}   # one source per listed board
log = logging.getLogger(__name__)


def build_sources(settings: Settings, client: httpx.Client, now: datetime | None = None) -> list[BaseSource]:
    unknown = set(settings.sources) - set(REGISTRY) - set(BOARD_REGISTRY)
    if unknown:
        raise ValueError(f"Unknown sources in settings.yaml: {sorted(unknown)}")
    sources: list[BaseSource] = []
    today = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(settings.timezone)).date()
    for name, cfg in settings.sources.items():
        if not cfg.enabled or cfg.apply_gate == "paid":   # paid: applying needs a paid plan, never shown
            continue
        if name in BOARD_REGISTRY:
            # Local-only boards (settings.yaml `local.boards`) are added only while the local section is on.
            local_boards = settings.local.boards.get(name, {}) if settings.local.enabled else {}
            boards = [(b, c, False) for b, c in cfg.boards.items()]
            boards += [(b, c, True) for b, c in local_boards.items() if b not in cfg.boards]
            for board, company, local in boards:
                if until := cooldown_until(settings.company_cooldowns, company, today):
                    log.info("%s board %s not fetched: company cooldown until %s", name, board, until)
                    continue
                sources.append(BOARD_REGISTRY[name](cfg, settings.http, client, settings.max_age_days, now=now,
                                                    board=board, company=company, local=local))
        else:
            sources.append(REGISTRY[name](cfg, settings.http, client, settings.max_age_days, now=now))
    return sources
