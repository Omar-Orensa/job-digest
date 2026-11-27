"""JSONL state files under state/.

sent.jsonl        jobs ever emailed (written only by real sends, never by dry runs); kept forever.
                  "section" is "local" (In Egypt) or "remote"; rows written before 2026-11-21 have none: remote.
score_cache.jsonl LLM assessments (M5); pruned after 35 days
runs.jsonl        one summary line per run (dry runs included); pruned after 120 days.
                  Per-source success history here also drives source-health alerts (M6).
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SENT = "sent.jsonl"
SCORE_CACHE = "score_cache.jsonl"
APPLY_LINKS = "apply_links.jsonl"   # employer apply links found on public listing pages (cache)
RUNS = "runs.jsonl"
RUNS_KEEP_DAYS = 120


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _line(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n"


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(_line(row))


def prune_jsonl(path: Path, date_field: str, keep_days: int, today: date) -> int:
    """Drop rows whose ISO date in `date_field` is older than keep_days. Returns rows removed."""
    rows = read_jsonl(path)
    cutoff = (today - timedelta(days=keep_days)).isoformat()
    kept = [r for r in rows if str(r.get(date_field, "")) >= cutoff]
    if len(kept) != len(rows):
        path.write_text("".join(_line(r) for r in kept), encoding="utf-8")
    return len(rows) - len(kept)
