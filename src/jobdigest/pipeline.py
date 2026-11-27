"""One digest run: fetch -> fresh -> dedupe -> history -> rules -> LLM -> ladder -> PDF -> (send) -> state."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from zoneinfo import ZoneInfo

import httpx
import pydantic

from jobdigest import alerts, dedupe, filters, links, mailer, normalize, pdf, select, skills, state
from jobdigest import apply as apply_links
from jobdigest.config import LLMSettings, Settings, load_cv, require_env
from jobdigest.http import make_client
from jobdigest.llm import RUBRIC_VERSION, Scorer
from jobdigest.models import Assessment, Candidate, Job
from jobdigest.sources import build_sources
from jobdigest.sources.ats import BoardSource

log = logging.getLogger(__name__)

Mode = Literal["dry-run", "send"]
ScorerFactory = Callable[[LLMSettings, str], Any]
_JUNIOR_MARKER = re.compile(r"\b(junior|jr\.?|graduate|associate|intern(ship)?|entry[\s-]?level)\b", re.IGNORECASE)
_ATS_HOSTS = ("greenhouse.io", "ashbyhq.com")
SCORE_CACHE_KEEP_DAYS = 35
HELD = "held: LLM scoring failed"   # a send run's status and digest when no job could be scored

_CSV_FIELDS = [
    "selected", "category", "relax_level", "relaxations_needed", "final_score", "fit_score", "model_fit", "rule_score", "rejected", "reasons",
    "labels", "title", "company", "posted_at", "eligibility", "location_class", "location", "location_evidence",
    "eligibility_quote", "min_years", "employment_type", "seniority", "timezones", "salary", "matched_skills", "source", "id",
    "apply_url", "apply_link", "listing_url", "llm_status", "llm_json",
]


def _write_candidates_csv(path: Path, candidates: list[Candidate]) -> None:
    ordered = sorted(candidates, key=lambda c: (not c.selected, c.rejected, c.category or "", -c.final_score,
                                                -c.rule_score))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for c in ordered:
            j = c.job
            writer.writerow({
                "selected": "yes" if c.selected else "", "category": c.category or "",
                "relax_level": "" if c.relax_level is None else f"L{c.relax_level}",
                "relaxations_needed": "" if c.relaxations_needed is None else c.relaxations_needed,
                "final_score": c.final_score or "", "fit_score": "" if c.fit_score is None else c.fit_score,
                "model_fit": c.assessment.fit_score if c.assessment else "",
                "rule_score": c.rule_score, "rejected": "yes" if c.rejected else "",
                "reasons": "; ".join(c.reasons), "labels": "; ".join(c.labels), "title": j.title,
                "company": j.company, "posted_at": j.posted_at.strftime("%Y-%m-%d"), "eligibility": c.eligibility,
                "location_class": c.location_class, "location": j.location_raw,
                "location_evidence": c.location_evidence, "eligibility_quote": c.eligibility_quote,
                "min_years": "" if c.min_years is None else c.min_years,
                "employment_type": j.employment_type_raw, "seniority": j.seniority_raw, "timezones": j.timezone_raw,
                "salary": j.salary_text, "matched_skills": ", ".join(c.matched_skills), "source": j.source,
                "id": j.id, "apply_url": j.apply_url, "apply_link": _apply_link_status(j),
                "listing_url": j.listing_url, "llm_status": c.llm_status,
                "llm_json": c.assessment.model_dump_json() if c.assessment else "",
            })


def _fetch_all(settings: Settings, client: httpx.Client, now: datetime) -> tuple[list[Job], dict[str, dict], set[str]]:
    """Returns (fresh jobs, per-source counts, company keys of boards that were fetched successfully)."""
    jobs: list[Job] = []
    per_source: dict[str, dict] = {}
    boards_ok: set[str] = set()
    cutoff = now - timedelta(days=settings.max_age_days)
    local_cutoff = now - timedelta(days=settings.local.max_age_days)
    for source in build_sources(settings, client, now=now):
        try:
            fetched = source.fetch()
        except Exception as exc:  # one broken source must not stop the digest
            log.exception("source %s failed", source.name)
            per_source[source.label] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        # A job on the employer's own board is open now, whatever its first-published date, except on local-only
        # boards (some Egyptian boards keep postings listed for years): those keep local.max_age_days.
        if getattr(source, "local", False):
            fresh = [j for j in fetched if j.posted_at >= local_cutoff]
        else:
            fresh = [j for j in fetched if j.direct_apply or j.posted_at >= cutoff]
        for job in fresh:   # employer apply links from the source's own fields (no network)
            job.apply_gate = "none" if isinstance(source, BoardSource) else source.settings.apply_gate
            apply_links.from_fields(job)
        if isinstance(source, BoardSource):
            boards_ok.add(normalize.company_key(source.company))
        per_source[source.label] = {"ok": True, "fetched": len(fetched), "fresh": len(fresh)}
        jobs.extend(fresh)
        log.info("%s: %d fetched, %d fresh", source.label, len(fetched), len(fresh))
    return jobs, per_source, boards_ok


def _apply_link_status(job: Job) -> str:
    if job.apply_resolved:
        return f"direct ({job.apply_detail or 'source field'})" if not job.direct_apply else "direct (company board)"
    if job.needs_account:
        return f"board link, free account may be required ({job.apply_detail})"
    return f"board link ({job.apply_detail})" if job.apply_detail else "board link (not resolved yet)"


def _apply_link_counts(cands: list[Candidate]) -> dict[str, dict[str, int]]:
    """Per source: how many jobs have a direct employer link and how many do not."""
    counts: dict[str, dict[str, int]] = {}
    for cand in cands:
        row = counts.setdefault(cand.job.source, {"direct": 0, "board_link": 0})
        row["direct" if cand.job.apply_resolved else "board_link"] += 1
    return counts


def _rejected(job: Job, reason: str) -> Candidate:
    return Candidate(job=job, rejected=True, reasons=[reason])


def _passed_rules(cand: Candidate) -> bool:
    """Passed the free rule stage (it may still be rejected later by the LLM or the ladder)."""
    return bool(cand.llm_status) or not cand.rejected


@dataclass
class LLMContext:
    """What later steps (borderline re-scores) need from the LLM stage."""
    cfg: LLMSettings
    cv: str | None
    cache_key: Callable[[str], str]
    cache_path: Path
    today: str
    factory: ScorerFactory
    enabled: bool
    scorer: Any = None


def _llm_stage(
    settings: Settings, candidates: list[Candidate], state_dir: Path, today: str, use_llm: bool,
    scorer_factory: ScorerFactory,
) -> tuple[dict[str, Any], LLMContext]:
    """Attach LLM assessments (cached or new) to candidates that passed the rules. Returns a run summary."""
    cfg = settings.llm
    cache_path = state_dir / state.SCORE_CACHE
    cache_rows = state.read_jsonl(cache_path)
    cv = load_cv()
    # Scores are reused only for the same rubric version, model and CV text. Only the combined key is
    # stored; the CV and its hash are never logged or written anywhere.
    cv_digest = hashlib.sha256(cv.encode("utf-8")).hexdigest() if cv else None

    def cache_key(job_id: str) -> str:
        return hashlib.sha256(f"{job_id}|{RUBRIC_VERSION}|{cfg.model}|{cv_digest}".encode("utf-8")).hexdigest()[:32]

    cache = {row["key"]: row for row in cache_rows if row.get("key")} if cv_digest else {}
    ctx = LLMContext(cfg, cv, cache_key, cache_path, today, scorer_factory,
                     enabled=bool(use_llm and cfg.enabled and cv and os.environ.get("ANTHROPIC_API_KEY")))
    pending = [c for c in candidates if not c.rejected]
    info: dict[str, Any] = {"status": "off", "model": cfg.model, "rubric_version": RUBRIC_VERSION, "calls": 0,
                            "jobs_sent": 0, "jobs_scored": 0, "cached": 0, "capped": 0, "input_tokens": 0,
                            "output_tokens": 0, "cost_usd": 0.0}

    uncached = []
    for cand in pending:
        row = cache.get(cache_key(cand.job.id))
        if row:
            try:
                cand.assessment, cand.llm_status = Assessment.model_validate(row["assessment"]), "cached"
                cand.fit_checks = row.get("fit_checks", [])
                info["cached"] += 1
                continue
            except pydantic.ValidationError:
                pass  # schema changed since it was cached: score again
        uncached.append(cand)

    if not (use_llm and cfg.enabled):
        for cand in uncached:
            cand.llm_status = "off"
        return info, ctx

    # Choose what to send (item 1). Every cap orders jobs the same way: junior markers in the title first,
    # then the newest published. Jobs a cap leaves out are deferred, not rejected: they stay out of today's
    # digest and, being uncached, come back and are scored on a later day.
    def priority(cand: Candidate) -> tuple:
        return (not _JUNIOR_MARKER.search(cand.job.title), -cand.job.posted_at.timestamp())

    def defer(cand: Candidate, why: str) -> None:
        cand.llm_status = "deferred"
        cand.reasons.append(f"deferred: {why}; will be scored on a later day")

    def is_board_row(row: dict) -> bool:   # local rows have their own cap
        return row.get("board", any(h in row.get("url_key", "") for h in _ATS_HOSTS)) and not row.get("local")

    def daily(pool: list[Candidate], counted_today: set[str], limit: int, label: str) -> tuple[list[Candidate], int]:
        """Up to `limit` distinct jobs per Cairo day; re-scoring one already counted today is free."""
        budget, chosen, new = max(limit - len(counted_today), 0), [], 0
        for cand in sorted(pool, key=priority):
            if cand.job.id in counted_today:
                chosen.append(cand)
            elif budget:
                chosen.append(cand)
                budget, new = budget - 1, new + 1
            else:
                defer(cand, f"over the daily {label} LLM cap ({limit})")
        return chosen, new

    today_rows = [r for r in cache_rows if r.get("scored_on") == today]
    local_on = settings.local.enabled
    local_jobs = [c for c in uncached if local_on and c.local]
    board_jobs = [c for c in uncached if c.job.direct_apply and not (local_on and c.local)]
    aggregator_jobs = [c for c in uncached if not c.job.direct_apply and not (local_on and c.local)]
    to_send: list[Candidate] = []
    for bucket, limit in cfg.max_jobs_per_bucket.items():       # aggregator jobs with an AI or backend title
        bucket_cands = sorted((c for c in aggregator_jobs if c.category == bucket), key=priority)
        to_send += bucket_cands[:limit]
        for cand in bucket_cands[limit:]:
            defer(cand, f"outside the top {limit} {bucket} jobs today")
    generic, generic_sent = daily(
        [c for c in aggregator_jobs if c.generic_swe],
        {r["id"] for r in today_rows if r.get("generic_swe") and not is_board_row(r)},
        cfg.max_generic_swe_per_day, "generic-title")
    board, board_sent = daily(
        board_jobs, {r["id"] for r in today_rows if is_board_row(r)}, cfg.max_board_llm_per_day, "company-board")
    local, local_sent = daily(local_jobs, {r["id"] for r in today_rows if r.get("local")},
                              settings.local.max_llm_per_day, "local")
    to_send = sorted(to_send + generic + board + local, key=priority)   # the per-run call cap cuts the lowest priority
    info.update(jobs_sent=len(to_send), generic_sent=generic_sent, board_sent=board_sent)
    if local_on:
        info["local_sent"] = local_sent
    if not to_send:
        info["status"] = "ok"
        return info, ctx

    missing = [name for name, ok in (("ANTHROPIC_API_KEY", os.environ.get("ANTHROPIC_API_KEY")),
                                      ("CV_PATH or CV_MD", cv)) if not ok]
    if missing:
        for cand in to_send:
            cand.llm_status = "failed"
        return {**info, "status": "fallback", "reason": f"missing {', '.join(missing)}"}, ctx

    scorer = None
    try:
        scorer = ctx.scorer = scorer_factory(cfg, cv)
        results = scorer.score(to_send)
    except Exception as exc:  # the digest must still go out on rules only
        log.exception("LLM stage failed")
        results = {}
        info["reason"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    usage = scorer.usage if scorer else None
    capped = set(usage.capped_ids) if usage else set()

    new_rows = []
    for cand in to_send:
        assessment = results.get(cand.job.id)
        if assessment:
            cand.assessment, cand.llm_status = assessment, "scored"
            new_rows.append({"key": cache_key(cand.job.id), "id": cand.job.id, "rubric_version": RUBRIC_VERSION,
                             "board": cand.job.direct_apply, "local": local_on and cand.local,
                             "model": cfg.model, "url_key": cand.job.url_key, "content_key": cand.job.content_key,
                             "posted_at": cand.job.posted_at.isoformat(), "scored_on": today,
                             "generic_swe": cand.generic_swe, "assessment": assessment.model_dump()})
        elif cand.job.id in capped:
            defer(cand, f"LLM call cap ({cfg.max_calls_per_run} calls per run) reached")
        else:
            cand.llm_status = "failed"   # falls back to rules only, labeled "Not AI-scored"
    state.append_jsonl(cache_path, new_rows)
    state.prune_jsonl(cache_path, "scored_on", SCORE_CACHE_KEEP_DAYS, datetime.fromisoformat(today).date())

    if usage:
        info.update(calls=usage.calls, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                    cost_usd=usage.cost_usd(cfg.price_per_mtok), capped=len(capped), errors=usage.errors[:5],
                    unverified_skills_dropped=usage.unverified_skills,
                    unverified_skill_names=dict(Counter(usage.unverified_names).most_common()))
    info["jobs_scored"] = len(new_rows)
    if not new_rows and (info.get("reason") or (usage and usage.errors)):
        info["status"] = "fallback"
        info.setdefault("reason", usage.errors[0] if usage and usage.errors else "no results")
    else:
        unscored = any(c.llm_status == "failed" for c in to_send)
        info["status"] = "partial" if unscored else "ok"   # notes such as a successful retry stay in "errors"
    return info, ctx


def run(
    settings: Settings,
    mode: Mode,
    out_root: Path,
    state_dir: Path,
    client: httpx.Client | None = None,
    now: datetime | None = None,
    send_fn: Callable = mailer.send,
    use_llm: bool = True,
    scorer_factory: ScorerFactory = Scorer,
    schedule: dict | None = None,
) -> dict:
    """Build today's digest; in send mode email it (and the Monday weekly status) as soon as it is built.
    `schedule` (timeguard.slot_lateness of a scheduled run) goes into the runs.jsonl row."""
    now = now or datetime.now(timezone.utc)
    digest_date = now.astimezone(ZoneInfo(settings.timezone)).date()
    today = digest_date.isoformat()
    summary: dict = {"run_id": now.strftime("%Y%m%dT%H%M%SZ"), "digest_date": today, "mode": mode}
    if schedule:
        summary["schedule"] = schedule

    if settings.paused:
        log.info("paused: true in settings.yaml, exiting without fetching or sending")
        return {**summary, "status": "paused"}

    if mode == "send":  # fail fast before any work if credentials are missing
        sender, to = require_env("GMAIL_ADDRESS"), require_env("DIGEST_TO")
        require_env("GMAIL_APP_PASSWORD")

    owns_client = client is None
    client = client or make_client(timeout=settings.http.timeout_seconds)
    try:
        jobs, per_source, boards_ok = _fetch_all(settings, client, now)
    finally:
        if owns_client:
            client.close()
    summary["sources"] = per_source
    history = state.read_jsonl(state_dir / state.RUNS)

    if per_source and not any(s["ok"] for s in per_source.values()):
        summary["status"] = "failed: all sources failed"
        _alert(summary, history, ["All job sources failed this run; no digest was built."], out_root / today, mode,
               send_fn, sender if mode == "send" else "", to if mode == "send" else "", today)
        state.append_jsonl(state_dir / state.RUNS, [summary])
        raise RuntimeError(summary["status"])

    # M2: collapse cross-source duplicates, then drop anything already sent or applied to.
    unique, duplicates = dedupe.merge(jobs)
    boilerplate = dedupe.company_boilerplate(jobs)   # shared intro/benefits text, ignored when comparing jobs
    siblings = dedupe.sibling_listings(jobs, boilerplate)   # item 7: location evidence from every copy of a job
    candidates = [_rejected(dup, f"duplicate of {kept.source} listing {kept.id}") for dup, kept in duplicates]
    sent_history = dedupe.history_index(state.read_jsonl(state_dir / state.SENT))
    board_jobs: dict[str, list[Job]] = {}
    for job in jobs:
        if job.direct_apply:
            board_jobs.setdefault(normalize.company_key(job.company), []).append(job)
    rules = filters.Rules(settings.keywords, settings.llm.high_salary_usd)
    local_cutoff = now - timedelta(days=settings.local.max_age_days)
    for job in unique:
        seen = dedupe.seen_before(job, sent_history)
        company = normalize.company_key(job.company)
        if until := filters.cooldown_until(settings.company_cooldowns, job.company, digest_date):
            candidates.append(_rejected(job, f"company cooldown until {until}"))   # first: no LLM, not deferred
        elif seen:
            candidates.append(_rejected(job, f"already {seen.get('status', 'sent')} (sent on {seen.get('sent_on')})"))
        elif (not job.direct_apply and company in boards_ok
              and not dedupe.on_company_board(job, board_jobs.get(company, []), boilerplate.get(company, frozenset()))):
            candidates.append(_rejected(job, "not on company board"))   # item 4: the board was read, the job is gone
        else:
            cand = filters.evaluate(rules, job, now, siblings.get(id(job), []))
            if settings.local.enabled and cand.local and not cand.rejected and job.posted_at < local_cutoff:
                cand.rejected = True
                cand.reasons.append(f"local posting older than {settings.local.max_age_days} days")
            candidates.append(cand)

    # M5: LLM scoring, then M6/M7: ladder, borderline re-scores and apply-link checks until stable.
    summary["llm"], ctx = _llm_stage(settings, candidates, state_dir, today, use_llm, scorer_factory)
    # Send mode never emails a job the LLM failed to score: it waits for a later run. When no job could be
    # scored at all, the run is held: no digest, nothing marked sent, and it does not count as finished, so a
    # later trigger the same day retries. Rules-only ("Not AI-scored") picks remain for dry runs and --no-llm.
    held = mode == "send" and summary["llm"].get("status") == "fallback"
    if mode == "send":
        for cand in candidates:
            if cand.llm_status == "failed":
                cand.llm_status = "deferred"
                cand.reasons.append("deferred: LLM scoring failed; will be scored on a later run")
    for cand in candidates:   # cached and new scores alike: drop "missing" skills the CV or matched list covers
        if cand.assessment is not None and ctx.cv:
            _clean_missing(cand, cand.assessment, ctx.cv)
    link_client = client if not owns_client else make_client(timeout=settings.http.timeout_seconds)
    resolver = apply_links.Resolver(
        link_client, settings.links.resolve_delay_seconds, settings.links.resolve_budget_seconds,
        apply_links.load_cache(state.read_jsonl(state_dir / state.APPLY_LINKS), digest_date), today)
    try:
        picked = _select(settings, candidates, ctx, link_client, now, resolver)
    finally:
        if owns_client:
            link_client.close()
    if held:
        for cand in (c for cands in picked.values() for c in cands):
            cand.selected = False
        picked = {bucket: [] for bucket in picked}
    state.append_jsonl(state_dir / state.APPLY_LINKS, resolver.new_rows)
    state.prune_jsonl(state_dir / state.APPLY_LINKS, "checked_on", SCORE_CACHE_KEEP_DAYS, digest_date)
    if ctx.scorer is not None:   # include borderline re-scores in the run's LLM totals
        usage = ctx.scorer.usage
        summary["llm"].update(calls=usage.calls, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                              cost_usd=usage.cost_usd(settings.llm.price_per_mtok),
                              unverified_skills_dropped=usage.unverified_skills,
                              unverified_skill_names=dict(Counter(usage.unverified_names).most_common()))
        if usage.calls:
            summary["llm"].update(ctx.scorer.versions())

    for label, counts in per_source.items():
        if counts["ok"]:
            mine = [c for c in candidates if c.job.source == label]
            counts["duplicates"] = sum(1 for c in mine if c.reasons[0].startswith("duplicate of"))
            counts["already_sent"] = sum(1 for c in mine if c.reasons[0].startswith("already "))
            counts["passed_rules"] = sum(1 for c in mine if _passed_rules(c))
            counts["llm_scored"] = sum(1 for c in mine if c.assessment is not None)
            counts["deferred"] = sum(1 for c in mine if c.llm_status == "deferred")
            counts["selected"] = sum(1 for c in mine if c.selected)

    chosen = [c for cands in picked.values() for c in cands]
    qualifying = [c for c in candidates if not c.rejected and c.relaxations_needed is not None
                  and c.relaxations_needed <= settings.selection.max_relaxations]
    out_dir = out_root / today
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_candidates_csv(out_dir / "candidates.csv", candidates)
    pdf_path = None
    if chosen:   # send policy: a digest whenever 1 to 5 jobs pass every gate; none when 0 qualify
        pdf_path = pdf.write_pdf(
            pdf.render_html(picked, settings.quotas, digest_date, now, settings.timezone),
            out_dir / f"job-digest-{digest_date}.pdf",
        )
    summary.update({
        "fetched_fresh": len(jobs),
        "unique": len(unique),
        "passed_rules": sum(1 for c in candidates if _passed_rules(c)),
        "qualifying": len(qualifying),
        "selected": {bucket: [c.job.id for c in cands] for bucket, cands in picked.items()},
        "relax_levels": {bucket: [c.relax_level for c in cands] for bucket, cands in picked.items()},
        "deferred": sorted(c.job.id for c in candidates if c.llm_status == "deferred"),
        **({"local": {"passed_rules": sum(1 for c in candidates if c.local and _passed_rules(c)),
                      "qualifying": sum(1 for c in qualifying if c.local),
                      "selected": len(picked.get(select.LOCAL, []))}} if settings.local.enabled else {}),
        "backlog": len(qualifying) - len(chosen) + sum(1 for c in candidates if c.llm_status == "deferred"),
        "links": {s: sum(1 for c in candidates if c.link_status == s) for s in ("ok", "dead", "unverified")},
        "apply_links": {"picks": _apply_link_counts(chosen),
                        "passed_rules": _apply_link_counts([c for c in candidates if _passed_rules(c)])},
        "digest": HELD if held else f"{len(chosen)} jobs" if chosen else "none: 0 qualifying jobs",
        "pdf": str(pdf_path) if pdf_path else None,
        "rejections": alerts.rejection_counts(
            [c.reasons for c in candidates if c.rejected],
            sum(max(s.get("fetched", 0) - s.get("fresh", 0), 0) for s in per_source.values())),
    })

    if mode == "send" and chosen:
        try:
            send_fn(mailer.build_digest_message(picked, pdf_path, today, sender, to))
        except Exception as exc:   # real failure: record it, try one alert, fail the run
            summary["status"] = f"failed: email: {type(exc).__name__}"
            _alert(summary, history, [f"Sending the digest failed: {type(exc).__name__}: {exc}"[:300]],
                   out_dir, mode, send_fn, sender, to, today)
            state.append_jsonl(state_dir / state.RUNS, [summary])
            raise
        state.append_jsonl(state_dir / state.SENT, [
            {
                "id": c.job.id, "url_key": c.job.url_key, "content_key": c.job.content_key, "title": c.job.title,
                "company": c.job.company, "source": c.job.source, "apply_url": c.job.apply_url,
                "category": c.category if bucket == select.LOCAL else bucket, "relax_level": c.relax_level,
                "sent_on": today, "status": "sent", "applied_at": None,
                "section": "local" if bucket == select.LOCAL else "remote",
            }
            for bucket, cands in picked.items()
            for c in cands
        ])

    # Immediate alerts only for real failures, at most one per Cairo date; a weekly status on Mondays.
    _alert(summary, history, alerts.failure_reasons(summary), out_dir, mode, send_fn,
           sender if mode == "send" else "", to if mode == "send" else "", today)
    if digest_date.weekday() == 0 and not held:   # a held run leaves the weekly status to the retry
        weekly = alerts.weekly_text(history + [summary], digest_date, sum(settings.quotas.values()))
        (out_dir / "weekly-preview.txt").write_text(weekly, encoding="utf-8")
        if mode == "send" and not alerts.weekly_already_sent(history, today):
            try:
                send_fn(mailer.build_text_message(f"Job digest weekly status {today}", weekly, sender, to))
                summary["weekly_sent"] = True
            except Exception as exc:   # the digest is already sent and recorded: log the run, then fail it
                summary["status"] = f"failed: weekly email: {type(exc).__name__}"
                summary["weekly_error"] = f"{type(exc).__name__}: {exc}"[:300]
                (out_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
                state.append_jsonl(state_dir / state.RUNS, [summary])
                raise

    summary["status"] = HELD if held else "ok"   # timeguard.finished: a held run is not finished
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    state.append_jsonl(state_dir / state.RUNS, [summary])
    state.prune_jsonl(state_dir / state.RUNS, "digest_date", state.RUNS_KEEP_DAYS, digest_date)
    log.info("per-source contribution: %s", {k: (v.get("selected"), v.get("passed_rules")) if v["ok"] else "failed"
                                             for k, v in per_source.items()})
    log.info("LLM: %s", {k: summary["llm"].get(k) for k in ("status", "calls", "jobs_scored", "cached",
                                                             "input_tokens", "output_tokens", "cost_usd")})
    log.info("digest: %s | qualifying %d | backlog %d | links %s", summary["digest"], summary["qualifying"],
             summary["backlog"], summary["links"])
    return summary


def _alert(summary: dict, history: list[dict], reasons: list[str], out_dir: Path, mode: Mode,
           send_fn: Callable, sender: str, to: str, today: str) -> None:
    """Record failure reasons; dry runs write a preview only, send mode emails at most once per Cairo date."""
    summary["alert_reasons"] = reasons
    if not reasons:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "alert-preview.txt").write_text(mailer.alert_text(reasons, summary), encoding="utf-8")
    if mode == "send" and not alerts.already_alerted(history, today):
        try:
            send_fn(mailer.build_alert_message(reasons, summary, today, sender, to))
            summary["alert_sent"] = True
        except Exception:   # the mail server itself may be the failure; the workflow failure is the backstop
            log.exception("alert email failed")


def _select(settings: Settings, candidates: list[Candidate], ctx: LLMContext, link_client: httpx.Client,
            now: datetime, resolver: apply_links.Resolver | None = None) -> dict[str, list[Candidate]]:
    """Choose picks, re-score borderline picks, find employer apply links and check them until nothing changes."""
    sel = settings.selection
    local = settings.local
    local_cap = local.max_per_day if local.enabled else 0
    admissible = select.prepare(candidates, settings.quotas, now, sel, local_mid=local.enabled and local.allow_mid_stretch,
                                local_floor=local.fit_floor if local.enabled else None)
    deadline = time.monotonic() + settings.links.budget_seconds
    picked, too_many = select.choose(admissible, settings.quotas, now, sel, local_cap)
    for _ in range(10):
        chosen = [c for cands in picked.values() for c in cands]
        border = [c for c in chosen if c.assessment is not None and not c.fit_checks
                  and select.borderline(c, settings.llm.borderline_margin, (sel.relaxed_min_fit, sel.strict_min_fit))]
        unresolved = [c for c in chosen if not c.job.apply_resolved and not c.job.resolve_tried]
        if border and ctx.enabled:
            _recheck_borderline(border, ctx, now, sel)
        elif settings.links.resolve and resolver is not None and unresolved:
            for cand in unresolved:   # free_account jobs left without an employer link drop below the rest
                resolver.resolve(cand.job)
                if cand.job.needs_account:
                    cand.reasons.append(f"board link, free account may be required ({cand.job.apply_detail})")
        elif settings.links.enabled and (unchecked := [c for c in chosen if not c.link_status]):
            for cand in [c for c in unchecked if links.never_fetch(c.job.apply_url)]:
                cand.link_status = "ok"   # listed in the board's API this run; its job pages are never fetched
            unchecked = [c for c in unchecked if not links.never_fetch(c.job.apply_url)]
            remaining = max(deadline - time.monotonic(), 0.0)
            results = links.check_many(link_client, [c.job.apply_url for c in unchecked],
                                       settings.links.timeout_seconds, remaining)
            for cand in unchecked:
                cand.link_status, detail = results[cand.job.apply_url]
                if cand.link_status == "dead":
                    select.reject(cand, f"apply link dead ({detail}); replaced by the next candidate")
            if not any(c.link_status == "dead" for c in unchecked):
                break
        else:
            break
        # The whole pool, rejected jobs included: choose() clears every earlier pick (so a job replaced after a
        # dead link is no longer marked selected) and only picks from jobs that are not rejected.
        picked, too_many = select.choose(admissible, settings.quotas, now, sel, local_cap)
    select.note_too_many(admissible, too_many, sel)
    return picked


def _clean_missing(cand: Candidate, assessment, cv: str) -> None:
    cand.assessment, dropped = skills.clean_missing(assessment, cv)
    if dropped:
        cand.reasons.append(f"missing skills already covered, dropped: {', '.join(dropped)}")


def _recheck_borderline(cands: list[Candidate], ctx: LLMContext, now: datetime, sel) -> None:
    """Score borderline picks once more (within the per-run call cap) and keep the assessment with the lower fit."""
    try:
        ctx.scorer = ctx.scorer or ctx.factory(ctx.cfg, ctx.cv)
        results = ctx.scorer.score(cands)
    except Exception:
        log.exception("borderline re-score failed")
        results = {}
    rows = []
    for cand in cands:
        second = results.get(cand.job.id)
        if second is None:   # call cap reached or the call failed: keep the first score, do not retry today
            cand.fit_checks = [cand.fit_score]
            cand.reasons.append("borderline recheck skipped (call cap or error)")
            continue
        second, _ = skills.clean_missing(second, ctx.cv or "")
        first, (again, _) = cand.fit_score, select.fit_from_skills(second)
        cand.fit_checks = [first, again]
        if again < first:
            cand.assessment = second
        cand.reasons.append(f"borderline recheck: fit {first} then {again}, using {min(first, again)}")
        rows.append({"key": ctx.cache_key(cand.job.id), "id": cand.job.id, "rubric_version": RUBRIC_VERSION,
                     "board": cand.job.direct_apply, "model": ctx.cfg.model, "url_key": cand.job.url_key,
                     "content_key": cand.job.content_key, "posted_at": cand.job.posted_at.isoformat(),
                     "scored_on": ctx.today, "generic_swe": cand.generic_swe, "fit_checks": cand.fit_checks,
                     "assessment": cand.assessment.model_dump()})
        select.refresh(cand, now, sel)
    state.append_jsonl(ctx.cache_path, rows)
