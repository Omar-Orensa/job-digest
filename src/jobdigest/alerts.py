"""Failure alerts (immediate, at most one per Cairo date) and the weekly status email (Mondays).

Immediate alerts are only for real failures: all sources failing and email failing are raised where they
happen (pipeline.py); this module adds the LLM failing. A thin day is not a failure: it shows up in the
weekly status instead (short and empty days, and a funnel with the top rejection reasons).
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta
from typing import Any

# Rejection reasons by category, matched at the start of a reason (the texts come from filters.py, select.py
# and pipeline.py). Notes such as "AI title" or "missing skills ... dropped" match none of them.
_REJECTION_CATEGORIES = [
    ("company cooldown", r"company cooldown until"),
    ("duplicate", r"duplicate of "),
    ("already sent", r"already "),
    ("absence rule", r"not on company board"),
    ("excluded word", r"excluded title word|blocked company"),
    ("seniority", r"senior title word|senior \(salary\)|asks for \d|LLM: asks for|LLM: senior role|"
                  r"mid level \(allow_mid_stretch off\)"),
    ("location", r"location excludes Egypt|LLM: location excludes|another listing of this job|\w+ role outside Egypt"),
    ("title not AI/backend", r"title is not an AI or backend role|LLM: not an AI or backend role|"
                             r"LLM: full-stack role is not backend-heavy|generic SWE title, no bucket"),
    ("employment type", r"employment type|unpaid:|LLM: (part time|internship unpaid|freelance)"),
    ("low fit", r"below the ladder"),
    ("dead link", r"apply link dead"),
    ("stale", r"local posting older than"),
]


def rejection_category(reasons: list[str]) -> str:
    """Category of a rejected job: the latest reason that is a rejection decides."""
    for reason in reversed(reasons):
        for name, pattern in _REJECTION_CATEGORIES:
            if re.match(pattern, reason):
                return name
    return "other"


def rejection_counts(rejected_reasons: list[list[str]], stale: int) -> dict[str, int]:
    """Per-run counts for runs.jsonl; `stale` listings were dropped at fetch (older than max_age_days)."""
    counts = Counter(rejection_category(reasons) for reasons in rejected_reasons)
    if stale:
        counts["stale"] = stale
    return dict(counts.most_common())


def failure_reasons(summary: dict[str, Any]) -> list[str]:
    llm = summary.get("llm", {})
    if llm.get("status") == "fallback" and summary.get("mode") == "send":
        return [f"No digest sent: LLM scoring failed ({llm.get('reason', 'unknown error')}). Jobs stay unsent "
                "and will be scored on the next run."]
    if llm.get("status") == "fallback":
        return [f"LLM scoring failed, digest used rules only: {llm.get('reason', 'unknown error')}"]
    return []


def already_alerted(history: list[dict[str, Any]], digest_date: str) -> bool:
    return any(r.get("digest_date") == digest_date and r.get("alert_sent") for r in history)


def weekly_already_sent(history: list[dict[str, Any]], digest_date: str) -> bool:
    return any(r.get("digest_date") == digest_date and r.get("weekly_sent") for r in history)


def _streak(runs: list[dict[str, Any]], label: str) -> int:
    """Consecutive most recent runs in which the source failed."""
    streak = 0
    for run in reversed(runs):
        counts = run.get("sources", {}).get(label)
        if counts is None:
            continue
        if counts.get("ok"):
            break
        streak += 1
    return streak


def _funnel(day_runs: list[dict[str, Any]]) -> str:
    """One line: the week's funnel (last run of each day, summed) and the top rejection reasons."""
    def total(key: str) -> int:
        return sum(r.get(key, 0) or 0 for r in day_runs)
    digest = sum(len(ids) for r in day_runs for ids in r.get("selected", {}).values())
    rejections: Counter[str] = Counter()
    for r in day_runs:
        rejections.update(r.get("rejections", {}))
    counted = sum(1 for r in day_runs if "rejections" in r)
    if rejections:
        top = ", ".join(f"{name} {n}" for name, n in rejections.most_common(5))
        if counted < len(day_runs):
            top += f" ({counted} of {len(day_runs)} days recorded)"
    else:
        top = "not recorded yet"
    return (f"- funnel: {total('fetched_fresh')} fetched, {total('unique')} unique, {total('passed_rules')} passed "
            f"rules, {total('qualifying')} qualifying, {digest} in the digest; top rejections: {top}")


def _remote_picks(run: dict[str, Any]) -> int:
    return sum(len(ids) for bucket, ids in run.get("selected", {}).items() if bucket != "local")


def weekly_text(runs: list[dict[str, Any]], today: date, full: int = 5) -> str:
    """Status for the 7 days ending today, from runs.jsonl plus the current run (last in `runs`).
    `full` is a full digest's size (the sum of the quotas)."""
    # A union merge of runs.jsonl (local runs plus the workflow's commits) can interleave lines, so order by
    # run_id, a UTC timestamp; the current run has the newest one.
    runs = sorted(runs, key=lambda r: r.get("run_id", ""))
    start = (today - timedelta(days=6)).isoformat()
    week = [r for r in runs if start <= r.get("digest_date", "") <= today.isoformat()]
    lines = [f"Job digest weekly status, {start} to {today.isoformat()}", "", "Source health (runs ok / runs):"]
    labels = sorted({label for r in week for label in r.get("sources", {})})
    for label in labels:
        seen = [r["sources"][label] for r in week if label in r.get("sources", {})]
        ok = sum(1 for c in seen if c.get("ok"))
        streak = _streak(week, label)
        tail = f", failing {streak} runs in a row" if streak else ""
        lines.append(f"- {label}: {ok}/{len(seen)}{tail}")

    lines += ["", "Qualifying jobs and digest size per day:"]
    by_day: dict[str, dict[str, Any]] = {}
    for r in week:
        by_day[r["digest_date"]] = r   # the last run of each day
    for day, r in sorted(by_day.items()):
        picked = sum(len(ids) for ids in r.get("selected", {}).values())
        split = (f" ({len(r['selected']['local'])} in Egypt + {_remote_picks(r)} remote)"
                 if "local" in r.get("selected", {}) else "")
        lines.append(f"- {day}: {r.get('qualifying', 0)} qualifying, {picked} in the digest{split} ({r.get('mode')})")
    total = sum(r.get("qualifying", 0) for r in by_day.values())
    lines.append(f"- week total (sum of daily counts): {total}")
    # A day without a run sent no digest: it counts as short and empty. Short and empty count remote picks only
    # (the local section is extra).
    picks = [_remote_picks(by_day.get((today - timedelta(days=n)).isoformat(), {})) for n in range(7)]
    lines.append(f"- short days: {sum(p < full for p in picks)} of 7 (fewer than {full} jobs), "
                 f"empty days: {sum(p == 0 for p in picks)}")
    lines.append(_funnel(list(by_day.values())))
    local_days = [r for r in by_day.values() if "local" in r]
    if local_days:   # the local section was on for at least one day this week
        def local_total(key: str) -> int:
            return sum(r["local"].get(key, 0) for r in local_days)
        remote = sum(_remote_picks(r) for r in local_days)
        lines.append(f"- in Egypt ({len(local_days)} days with the local section on): "
                     f"{local_total('passed_rules')} passed rules, {local_total('qualifying')} qualifying, "
                     f"{local_total('selected')} in the digest")
        lines.append(f"- remote (same days): {sum(r.get('qualifying', 0) for r in local_days) - local_total('qualifying')}"
                     f" qualifying, {remote} in the digest")

    latest = week[-1] if week else {}
    lines += ["", f"Backlog remaining: {latest.get('backlog', 0)} jobs "
                  f"({len(latest.get('deferred', []))} still waiting for LLM scoring)"]
    month = today.strftime("%Y-%m")
    spend = sum(r.get("llm", {}).get("cost_usd", 0) or 0 for r in runs if r.get("digest_date", "").startswith(month))
    lines += [f"LLM spend this month: ${spend:.2f}", ""]
    return "\n".join(lines)
