"""Settings (config/*.yaml) and secrets (environment, optionally from a local .env)."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel


class SourceSettings(BaseModel):
    enabled: bool = True
    base_url: str = ""
    urls: list[str] = []                 # for feed-style sources (one request per URL)
    queries: list[dict[str, str]] = []   # for API sources (one request per query)
    boards: dict[str, str] = {}          # company boards: {board token or name: company display name}
    max_pages: int = 25
    delay_seconds: float = 1.0
    # What the board's own Apply button asks for: "paid" sources are never fetched; "free_account" jobs are
    # shown with a board link only when no employer link can be found, labeled and ranked below the rest.
    apply_gate: Literal["none", "free_account", "paid"] = "none"


class HttpSettings(BaseModel):
    timeout_seconds: float = 20
    attempts: int = 3


class SelectionSettings(BaseModel):
    strict_max_age_days: int = 14
    strict_min_fit: int = 60
    relaxed_min_fit: int = 50
    entry_fit_floor: int = 40
    max_relaxations: int = 2
    allow_mid_stretch: bool = False   # off: a mid-level role is rejected, never a "Stretch: mid level" pick


class LLMSettings(BaseModel):
    enabled: bool = True
    model: str = "claude-haiku-4-5"
    batch_size: int = 1
    max_calls_per_run: int = 30
    max_jobs_per_bucket: dict[str, int] = {"ai": 15, "backend": 10}
    max_generic_swe_per_day: int = 5     # aggregator sources only
    max_board_llm_per_day: int = 15     # company-board jobs, any title
    borderline_margin: int = 5          # re-score picks whose fit is this close to 50 or 60
    high_salary_usd: int = 100000
    max_description_chars: int = 3500
    max_tokens: int = 3000
    price_per_mtok: dict[str, float] = {"input": 1.0, "output": 5.0}


class LinkSettings(BaseModel):
    enabled: bool = True
    timeout_seconds: float = 8.0     # per link
    budget_seconds: float = 45.0     # for all link checks in a run: a slow site cannot block the run
    resolve: bool = True                   # read public listing pages of picks for an employer link
    resolve_budget_seconds: float = 40.0   # reading public listing pages for employer links (picks only)
    resolve_delay_seconds: float = 2.0     # pause between requests to the same host


class LocalSettings(BaseModel):
    """The "In Egypt" section: on-site or hybrid jobs in Egypt, on top of the remote quotas. The code default is off; config/settings.yaml turns it on."""
    enabled: bool = False
    max_per_day: int = 2                # picks in the section, added to the remote quotas
    max_llm_per_day: int = 5            # local jobs scored per Cairo day (separate from the board cap)
    max_age_days: int = 60              # local jobs and jobs from local-only boards older than this are dropped
    allow_mid_stretch: bool = True      # mid-level local roles become "Stretch: mid level" picks
    fit_floor: int = 40                 # local jobs only; below 60 they carry "Lower match" as usual
    boards: dict[str, dict[str, str]] = {}   # fetched only when enabled: {ats: {board token: company}}


class CompanyCooldown(BaseModel):
    """No jobs from this company (any source) and no fetch of its board through `until` (Cairo date)."""
    company: str
    until: date
    reason: str = ""


class Settings(BaseModel):
    paused: bool = False
    schedule_mode: Literal["dry-run", "send"] = "dry-run"
    timezone: str = "Africa/Cairo"
    quotas: dict[str, int] = {"ai": 3, "backend": 2}
    max_age_days: int = 30
    company_cooldowns: list[CompanyCooldown] = []
    sources: dict[str, SourceSettings] = {}
    http: HttpSettings = HttpSettings()
    selection: SelectionSettings = SelectionSettings()
    llm: LLMSettings = LLMSettings()
    links: LinkSettings = LinkSettings()
    local: LocalSettings = LocalSettings()
    keywords: dict[str, Any] = {}


def load_settings(config_dir: Path) -> Settings:
    data = yaml.safe_load((config_dir / "settings.yaml").read_text(encoding="utf-8")) or {}
    data["keywords"] = yaml.safe_load((config_dir / "keywords.yaml").read_text(encoding="utf-8")) or {}
    return Settings.model_validate(data)


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_cv() -> str | None:
    """CV text from CV_MD (GitHub secret) or the file at CV_PATH (local). Never log the result."""
    text = os.environ.get("CV_MD", "").strip()
    if text:
        return text
    path = os.environ.get("CV_PATH", "").strip()
    if path and Path(path).is_file():
        return Path(path).read_text(encoding="utf-8").strip() or None
    return None


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value
