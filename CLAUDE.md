# CLAUDE.md

Personal daily remote-job digest: one email at 12:00 Cairo time with a PDF of up to 5 new junior remote jobs
(target 3 AI/ML and 2 backend) open to candidates in Egypt. Python package `jobdigest` (src layout), Python 3.10+.

## Pipeline (`src/jobdigest/pipeline.py`)

1. Fetch sources (`sources/`: aggregator APIs and RSS, Greenhouse and Ashby company boards), each isolated.
2. Normalize (`normalize.py`), dedupe across sources and against history (`dedupe.py`).
3. Rule filters (`filters.py`, `config/keywords.yaml`): category, seniority, years, location, job type.
4. Per-job scoring with Claude Haiku against the CV (`llm.py`), cached in `state/score_cache.jsonl`.
5. Fit computed in code from the skill lists, then the selection ladder L0 to L5 with labels (`select.py`).
6. Apply-link resolution and live checks (`apply.py`, `links.py`), PDF (`pdf.py`, `templates/`).
7. Gmail SMTP (`mailer.py`), alerts and weekly status (`alerts.py`), state in `state/*.jsonl`.
8. GitHub Actions (`.github/workflows/digest.yml`) runs it on a Cairo schedule and commits `state/` back.
   `timeguard.py` holds the once-per-Cairo-date guards (no time window, no hold) and the lateness record.

Settings: `config/settings.yaml` (`paused`, `schedule_mode`, sources, quotas, LLM caps).

## Commands

```bash
.venv/bin/python -m pytest -q                     # all tests (never call the real API or SMTP)
.venv/bin/python -m jobdigest run --dry-run       # local dry run: out/<date>/ PDF, candidates.csv, run.json
.venv/bin/python -m jobdigest run --dry-run --no-llm   # same, no LLM cost
gh workflow run digest.yml -f mode=dry-run        # manual workflow run (mode test-send emails for real)
gh run download --name digest-<run id>            # the run's PDF and candidates.csv
```

## Rules

- Never push, create GitHub secrets, or turn on send mode (`schedule_mode: send`) without explicit approval.
- Never print, log or commit secrets, the CV text, the API key, or the user's personal email address.
  Commits use the GitHub noreply address (repo-local `user.email`).
- Dry run is the default. Local dry runs must never write `state/sent.jsonl`.
- Respect source limits: Jobicy at most one poll per hour, Remotive stays off, no scraping around sign-in or
  paywalls, robots.txt honored. Prefer official APIs and RSS.
- When the rubric or the CV scoring logic changes, bump `RUBRIC_VERSION` in `llm.py` so the cache re-scores.
- State files under `state/` are append-only JSONL (`merge=union` in `.gitattributes`). Do not rewrite them.
- All tests must pass before every commit.
- Do not use em dashes in any text written for the user.
- When scanning for secrets or private data, report counts only, never values.
