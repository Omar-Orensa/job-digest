# jobdigest

An automated pipeline that emails me a daily PDF of up to 5 new junior remote jobs (3 AI/ML and 2 backend) that are open to candidates in Egypt, each scored against my CV by an LLM and linked straight to the employer's apply page.

I built it to replace hours of scrolling job boards: it runs every day on GitHub Actions, is designed to stay under $2 a month in API calls, and only shows jobs I can actually apply to.

> This is a public showcase copy. My CV, API key, email credentials and personal run history stay in a private repository, and this copy's `config/settings.yaml` defaults to `dry-run`.

## How it works

```mermaid
flowchart LR
    A[Job board APIs and RSS<br/>+ company ATS boards] --> B[Normalize + dedupe<br/>across sources and history]
    B --> C[Rule filters<br/>seniority, years, location, job type]
    C --> D[LLM scoring vs CV<br/>Claude Haiku 4.5, cached]
    D --> E[Fit computed in code<br/>+ selection ladder L0 to L5]
    E --> F[Apply-link resolution<br/>+ live link checks]
    F --> G[PDF digest<br/>Jinja2 + WeasyPrint]
    G --> H[Gmail SMTP email<br/>+ alerts + weekly status]
```

1. **Collect:** fetches postings from aggregator APIs and RSS feeds plus companies' own applicant-tracking boards. Each source is isolated, so one failing source never breaks the run.
2. **Clean:** normalizes every posting, merges the same job listed on several boards, and drops anything already sent.
3. **Filter:** rule-based filters remove senior roles, 3+ years requirements, location exclusions, unpaid and part-time jobs.
4. **Score with an LLM:** Claude Haiku reads each remaining job with my CV and returns structured output (matched skills, missing required and preferred skills, red flags, eligibility evidence). Scores are cached so each job is scored once.
5. **Decide in code, not in the model:** the fit score is computed from the model's skill lists with a fixed formula, matched skills are verified against the CV text, and eligibility claims count only if the model's quote appears word for word in the posting. This keeps the LLM from inflating matches or inventing eligibility.
6. **Select:** a fallback ladder fills the quotas strictly first, then relaxes one rule at a time, and labels every relaxed pick so I know why it is there.
7. **Deliver:** resolves direct employer apply links, checks they are live, renders a PDF, and emails it. Failures trigger one alert per day, and Mondays add a weekly status email with source health and LLM spend.

## Engineering highlights

- **LLM output is treated as untrusted:** strict tool-call schema, no tools given to the model, quotes verified against the source text, skills verified against the CV.
- **Cost control:** per-day caps on LLM calls, a hard cap of 30 calls per run, a score cache keyed by job, rubric version, model and CV, and token and cost logging per run.
- **Reliability:** isolated sources, retries with budgets and timeouts, a once-per-day send guard, backup cron triggers, and lateness tracking for delayed GitHub scheduled runs.
- **Respectful scraping:** official APIs and RSS preferred, robots.txt honored, rate limits per host, no logins or paywalls.
- **Tested:** 500+ tests with fixtures for every source; the test suite never calls the real API or SMTP, and runs in CI on every push.

## Tech stack

Python 3.10+ · httpx · Pydantic · Anthropic SDK (Claude Haiku 4.5) · Jinja2 · WeasyPrint · pytest · GitHub Actions

## Details

Behavior guarantees and operating notes are below. Status: daily scheduled runs with email delivery in the private copy (HN Who is Hiring planned).

## Setup (WSL / Linux)

```bash
sudo apt install python3-venv libpango-1.0-0 libpangoft2-1.0-0   # WeasyPrint needs Pango
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env    # fill in only when you want to send email
```

Python 3.10+ works locally; CI uses 3.12.

## Usage

```bash
.venv/bin/python -m jobdigest run --dry-run   # default: PDF + candidates.csv, no email
.venv/bin/python -m jobdigest run --send      # also emails the PDF and records state/sent.jsonl
.venv/bin/python -m jobdigest run --dry-run --no-llm   # rules only, no API cost
.venv/bin/python -m pytest -q
```

Output goes to `out/<date>/`:
- `job-digest-<date>.pdf`: the digest
- `candidates.csv`: every fetched job with its bucket, score, and the reason it was kept or rejected
- `run.json`: run summary, including per-source counts and LLM tokens and cost
- `alert-preview.txt`: what the failure alert would say, when something failed
- `weekly-preview.txt`: on Mondays, the weekly status email

## Behavior guarantees

- Dry run never sends email and never writes `state/sent.jsonl`. It appends to `state/runs.jsonl` (pruned after 120 days),
  `state/score_cache.jsonl` and `state/apply_links.jsonl` (both caches, pruned after 35 days).
- A job already sent or applied to is never shown again (matched by normalized apply URL or by company + title).
- The same job on several boards is shown once, preferring a direct apply link.
- Jobs whose eligibility for Egypt is unverified only fill slots that would otherwise stay empty, and are labeled.
- Picks fill each bucket through the fallback ladder (L0 strict to L5 cross-bucket), and every relaxed pick is labeled.
- Senior roles (including pay above `high_salary_usd`, or an LLM "salary suggests senior" flag), 3+ years,
  explicit location exclusions, unpaid and part-time roles, and blocked companies are never shown.
- An LLM eligibility claim counts only if its quote appears word for word in the posting and actually names a
  region, Egypt, worldwide or a timezone; vague lines such as "fully remote" mean "Eligibility unverified".
- At most one job per company, relaxed (and labeled) only when the digest would otherwise be short.
- Fit is computed in code, not taken from the model's own number: the weighted share of the role's skills
  that the CV covers, `100 * matched / max(matched + required_missing + 0.5 * preferred_missing, 4)`, from the
  model's `skills_matched` (only skills found in your CV text), `skills_missing_required` (required skills
  and required experience) and `skills_missing_preferred` (nice to have), at most 3 each; an either-or
  requirement ("Rust, Go, Python or C/C++") met by one CV skill is not missing. With no preferred gaps, fit 60
  means at least 1.5 matched skills per missing one, and fit 50 means at least as many matched as missing. Fit is capped at 59 (so the job is
  labeled "Lower match") when a red flag says the role requires experience or expertise the CV lacks, or
  when the model rates the role above junior.
  `candidates.csv` keeps the model's own number as `model_fit` for comparison.
- Before fit is computed (for cached scores too), code drops "missing" skills that the matched list or the CV
  text already covers, and preferred skills that repeat a required one, through a small alias map (Go and
  Golang, K8s and Kubernetes, Postgres and PostgreSQL, ...). Words such as "Go" or "REST" count in the CV only
  in their usual case, and "C++" does not count as "C".
- Fit below the floor is never shown: 40 (`entry_fit_floor`) for intern, entry or junior roles that ask at most
  1 year (or none) and have no red flag naming years or a proven or professional track record, 50 for every
  other job. Jobs at 40 to 59
  carry "Lower match". A pick may use at most 2 relaxations; on thin days the digest is shorter.
- The model's matched skills go through the same alias map and case rule: "Postgres" counts for a CV with
  "PostgreSQL", while "Go" needs "Go" (or "Golang") in the CV, not "go beyond" (rubric-v11). Matched skills the
  CV check drops are logged by name (job skill names only) in `runs.jsonl` under `llm.unverified_skill_names`.
- "Why" shows only skills the code found in your CV text, plus the role's gaps; no project names.
- If any copy of a job (same company, same core title) lists countries that exclude Egypt, the job is dropped.
- European-timezone restrictions that cover Cairo are labeled "Timezone fits, residency unverified" (L4).
- A "worldwide" or "anywhere" claim counts as verified only on the company's own board. On an aggregator
  (We Work Remotely, Himalayas, Jobicy and the rest), from its location field or a quote in the posting, the
  job is "Eligibility unverified" (L4): two such claims (Tailscale and Dremio) were wrong. A job listed on
  both is kept as the board copy, so a board-confirmed job never carries the aggregator's claim.
- LLM caps per Cairo day: 5 generic-title jobs from aggregators, 15 company-board jobs; junior titles and newest
  first. Jobs a cap leaves out are deferred (not rejected) and scored on a later day.
- An aggregator listing for a company whose board was read, but which is not on that board, is treated as closed.
  Company boilerplate (intro, benefits) is ignored when comparing descriptions.
- Company-board jobs open more than a year show an informational "Long-open posting" tag (not a relaxation).
- Send policy: a digest goes out whenever at least 1 unsent job passes every gate (fit at or above its floor),
  at most 5.
  The subject says how many jobs it holds. With 0 qualifying jobs no digest is sent and the run is only logged.
- Failure alerts, at most one per Cairo date, only for real failures: every source failing, the LLM failing,
  or the digest email failing. Dry runs only write `alert-preview.txt`.
- Weekly status email on Mondays (right after the digest): source health and failure streaks, qualifying jobs and digest
  size per day, backlog left, LLM spend this month. Dry runs only write `weekly-preview.txt`.
- Every job has a `listing_url` (the board page, shown as "via <board>") and an `apply_url`. The apply link is
  "Direct employer link" when it is the employer's own page or its ATS board (Greenhouse, Lever, Ashby, Workable
  and others). Aggregator jobs get one from the source's API fields or the posting text; for picks only, the
  public listing page is read once (robots.txt respected, 2 s between requests to a host, 40 s budget, cached
  in `state/apply_links.jsonl`, unresolved results retried after a week). No login, no sign-up, and a page that
  blocks the client (403) is left alone.
- `apply_gate` per source in `settings.yaml`: `paid` sources are never fetched; on `free_account` sources a job
  without an employer link is tagged "Board link, free account may be required" and ranked below every job
  that has one; `none` sources may show the board link.
- Apply links of picks are checked live (HEAD, then GET). A dead link (404/410, or a job board redirecting
  away from the job) drops the job and the next candidate takes its place. Sites that block bots (403/429)
  or time out are kept and tagged "Link not verified". Each link has an 8 s timeout and all checks share a
  45 s budget, so a slow site cannot block the run.
- Each job is scored in its own call with a forced, strict tool call (in a batch, the other jobs moved one
  job's fit by up to 14 points). No sampling parameters are sent: API version 2026-10-21 (the `anthropic`
  SDK 2.x, pinned to `>=2.1,<3`) rejects `temperature`, `top_p` and `top_k` on every model.
- Seniority comes from the stated years when there are any (0 to 1 entry, 2 a "Stretch: asks ~2 yrs", 3 or
  more rejected); the model's seniority label is used only when no years are stated.
- `allow_mid_stretch` (`selection` in `config/settings.yaml`, default false): a role the model assesses as
  mid level, or an "II" / "Mid" title that does not ask about 2 years, is rejected ("mid level
  (allow_mid_stretch off)") instead of being picked as "Stretch: mid level".
- Borderline guard: a pick whose fit is within 5 points of 50 or 60 is scored once more and the assessment
  with the lower fit is kept (within the per-run call cap). A fit set by the cap is not re-scored.
- LLM scores are cached in `state/score_cache.jsonl` (35 days), keyed by job, rubric version, model and CV,
  so a job is scored once and re-scored when the rubric or the CV changes. Each run has a hard
  cap of 30 LLM calls, and tokens and estimated cost are logged in `state/runs.jsonl`.
- LLM failures: two consecutive API errors of the same class stop the run's remaining calls (an auth,
  permission or not-found error stops them at once). In send mode a job that failed scoring is never picked;
  it waits for a later run. If no job could be scored, the send run is held: no digest, nothing marked sent,
  status `held: LLM scoring failed`, and the next trigger that day retries (the alert still goes out at most
  once per date). Dry runs and `--no-llm` still pick unscored jobs, labeled "Not AI-scored".
- `paused: true` in `config/settings.yaml` exits before fetching anything.
- One failing source is logged and skipped. The run fails only if every source fails.

## Operating the digest

**Schedule.** `.github/workflows/digest.yml` runs every day at 11:35 Cairo time, with a backup at 12:05
(`timezone: "Africa/Cairo"` on the cron lines). As an experiment the same two slots also run as plain UTC
lines, 08:35 and 09:05 UTC (11:35 and 12:05 Cairo in summer time, 10:35 and 11:05 in winter). `--scheduled`
makes the run skip if a run of the same mode already finished for the Cairo date, so the backups only work
when an earlier trigger was dropped or failed. The mode of scheduled runs is `schedule_mode` in
`config/settings.yaml`:

- `dry-run`: builds the PDF and `candidates.csv`, sends nothing. The Gmail secrets are
  not even passed to the run. There is no time window: a trigger that GitHub starts hours late still builds
  that day's PDF.
- `send`: no time window and no hold. The first trigger of the Cairo date builds the
  digest and emails it as soon as it is built (plus the Monday status), whenever GitHub starts it: at about
  11:37 for an on-time 11:35 trigger, in the evening if GitHub is hours late. A trigger that starts after
  midnight counts as the new date's digest. Later triggers that day skip, because a send run already finished
  or a digest already went out. Failure alerts have no window either and stay at most one per Cairo date.
  `sent.jsonl` is committed with the other state files.

**Lateness.** GitHub can start scheduled runs late (on 2026-10-11 both triggers started about 6.5 hours late).
Each scheduled run records which cron line fired (`github.event.schedule`) and how many minutes after that
slot the job started, timed from the job's first step. The slot is read in the line's own timezone
(`Africa/Cairo`, or UTC for a line without a timezone key, looked up in `digest.yml`). It is shown on the run's summary page and stored as
`schedule` (`cron`, `timezone`, `slot`, `started`, `late_minutes`) in the run's `runs.jsonl` row and `run.json`.

**Skips.** A skipped run (a scheduled run after a finished one, a send after today's digest went out, or
`paused: true`) does no work and writes no state. It puts the reason on the run's summary page and in
`out/skip.txt`, so its `digest-<run id>` artifact holds the reason instead of a PDF. The lateness of
a skipped scheduled run is only on its summary page and in `skip.txt`, never in `runs.jsonl`.

Each run uploads `out/` (PDF, `candidates.csv`, `run.json`) and `state/` as artifacts kept 7 days, then
commits `state/*.jsonl` (with `[skip ci]`, 3 push attempts). Commits pushed with the workflow's `GITHUB_TOKEN`
never start new runs, so there is no loop. The job checks out the branch tip, not the commit that triggered it,
so a queued backup run sees the `sent.jsonl` that the main run pushed.

Safety in send mode:

- At most one digest email per Cairo date. Every send-mode run, scheduled or manual, first checks
  `sent.jsonl` and exits if a digest already went out today.
- Failure alerts: the run itself emails at most one alert per Cairo date when every source fails, the LLM
  fails or the digest email fails. If any workflow step fails in send mode (including the state push), a last
  step emails an alert with the link to the run, unless an alert already went out today. GitHub also emails
  you about every failed run.
- If the state push fails after a send, `sent.jsonl` for that day is only in the run's `state-<run id>`
  artifact: the alert says the run failed, and the next day could repeat some of those jobs.

**Company cooldowns.** To leave a company out for a while (for example after a rejection that limits how
often you can re-apply), add an entry under `company_cooldowns` in `config/settings.yaml`, commit and push:

```yaml
company_cooldowns:
  - company: Example Corp
    until: 2027-01-31
    reason: example entry, a company with a re-apply limit
```

`until` is the last Cairo date of the cooldown, inclusive. Through that date the company's board is not
fetched, and any listing of the company from any source is rejected before the LLM is called, with the reason
"company cooldown until <date>" in `candidates.csv`. From the next day on, the board is fetched again and its
jobs can come back; nothing needs to be removed (delete old entries whenever convenient). The name matches
ignoring case, punctuation and legal endings ("Acme Ltd"), and also catches longer names that start
with it as whole words ("Acme Robotics", not "Acmeville"), so use the company's shortest usual name.

**In Egypt section (on).** `local:` in `config/settings.yaml` adds a section for on-site or hybrid
jobs in Egypt (Cairo, Giza, Alexandria with Egypt named, and known districts), shown first, on top of the
3 AI + 2 backend remote picks. A remote job open to Egypt stays in the remote section.

- Up to `max_per_day` (2) local picks, one job per company across both sections, labeled like "Local: Cairo, hybrid".
- Local jobs count as verified Egypt eligibility. Mid-level ("II") local roles are allowed with
  "Stretch: mid level" (remote jobs keep `selection.allow_mid_stretch: false`); senior roles and 3+ years
  are still rejected.
- Own LLM cap per Cairo day (`max_llm_per_day`, 5), separate from the company-board cap.
- Own fit floor (`fit_floor`, 40) for local jobs; remote jobs keep 50 (40 for entry level). A local pick under
  60 is labeled "Lower match", and the limit of 2 relaxations per pick still applies.
- Local jobs, and every job on a local-only board, older than `max_age_days` (60) are dropped.
- Local-only boards (`local.boards`) are fetched only while `enabled: true`. Staffing agencies are left out.
- The subject reads "Job digest <date>: N in Egypt + M remote"; the weekly status gets local and remote rows;
  `sent.jsonl` rows carry `"section": "local"` or `"remote"` (rows without it are remote).
- It is on in `config/settings.yaml` (`enabled: true`, since 2026-11-21). With `enabled: false` the digest is
  remote only, and one run can still try it: `python -m jobdigest run --dry-run --local`, or in Actions run the workflow
  with mode `dry-run` and `local` checked (`gh workflow run digest.yml -f mode=dry-run -f local=true`).
  `--local` is refused with `--send`, and a dry run never emails, never writes `sent.jsonl` and never makes
  the day's scheduled send skip.

**Turn sending on (once).**

1. Add the repository secrets `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` (a Gmail app password) and `DIGEST_TO`
   (Settings > Secrets and variables > Actions, or `gh secret set GMAIL_APP_PASSWORD`).
2. Test one real send: Actions > digest > Run workflow > mode `test-send` (or
   `gh workflow run digest.yml -f mode=test-send`). It emails today's digest at once, records
   it in `sent.jsonl` and commits it. Once a digest has gone out, another send the same Cairo date does nothing. A test send counts
   as that day's digest, so do it on a day you don't mind skipping the scheduled send.
3. Set `schedule_mode: send` in `config/settings.yaml`, commit and push. From the next trigger on, the
   digest arrives a few minutes after GitHub starts the day's first run.

**Turn sending off.** Set `schedule_mode: dry-run` and push: scheduled runs go back to building the PDF only.
To stop everything (no fetching, no email), set `paused: true` instead. To stop for sure even before a push
lands, disable the workflow: Actions > digest > ... > Disable workflow (`gh workflow disable digest.yml`;
`gh workflow enable digest.yml` turns it back on).

**Run it by hand.**

```bash
# locally (same as the workflow, without the time guard)
.venv/bin/python -m jobdigest run --dry-run
# on GitHub: Actions tab > digest > Run workflow, or with the GitHub CLI:
gh workflow run digest.yml
gh run watch                       # follow the run
gh run download --name digest-<run id>   # the PDF and candidates.csv (run id from `gh run list`)
```

**Pause it.** Set `paused: true` in `config/settings.yaml` and push: runs exit before fetching anything.

**Local runs and the bot's commits.** The workflow commits `state/*.jsonl` after every run, and local runs
append to the same files. `.gitattributes` gives them `merge=union`: on a merge or rebase git keeps the lines
from both sides instead of reporting a conflict. That is safe because the files are append-only and every
reader keys rows by job id or date (the weekly status orders runs by `run_id`, a UTC timestamp). Routine:

```bash
git pull --rebase --autostash      # before a local run: fetch the bot's state; local edits are kept
.venv/bin/python -m jobdigest run --dry-run
git add state/*.jsonl && git commit -m "state: local dry run"   # keep the new scores (saves LLM cost) ...
git checkout -- state/             # ... or throw the local run's state away instead
git pull --rebase && git push      # if the bot pushed meanwhile, the union merge combines both
```

A local dry run never writes `sent.jsonl` and never blocks a real send (the time guard compares runs of the
same mode). Only the workflow should ever use `--send`, so the send record has a single writer. A local
dry run pushed before 11:35 does count as that day's scheduled dry run, so the scheduled one would skip.

**Read `state/runs.jsonl`.** One JSON object per run, kept 120 days; newest last, except that after a union
merge a local run's line can sit among the workflow's lines (sort by `run_id` for strict order). Useful fields:

| Field | Meaning |
|---|---|
| `digest_date`, `mode`, `status` | Cairo date, `dry-run` or `send`, and `ok`, `held: LLM scoring failed` or `failed: <reason>` |
| `digest` | `N jobs`, or `none: 0 qualifying jobs` |
| `qualifying`, `backlog` | jobs that passed every gate today; qualifying jobs left for later days (incl. deferred) |
| `sources.<name>` | `ok`, `fetched`, `fresh`, `passed_rules`, `llm_scored`, `selected`, or `error` when it failed |
| `llm` | `status` (`ok`, `partial`, `off`, `fallback`), `calls`, `jobs_scored`, `cached`, `cost_usd`, `errors`, and `sdk_version`, `api_version` (the `anthropic-version` header) when the API was called |
| `links` | live apply-link check: `ok`, `dead`, `unverified` |
| `apply_links` | per source, `direct` employer links vs `board_link`, for `picks` and for jobs that `passed_rules` |
| `alert_reasons`, `alert_sent`, `weekly_sent`, `weekly_error` | failure alerts and the Monday status email |

```bash
# last 7 runs: date, status, digest size, LLM cost
python3 -c "import json; [print(r['digest_date'], r['mode'], r['status'], r.get('digest'), r.get('llm', {}).get('cost_usd')) for r in map(json.loads, open('state/runs.jsonl').readlines()[-7:])]"
# sources that failed in the last run
python3 -c "import json; r = json.loads(open('state/runs.jsonl').readlines()[-1]); print({k: v['error'] for k, v in r['sources'].items() if not v['ok']})"
```

## Tuning

- `config/keywords.yaml`: title include/exclude patterns, your skills list.
- `config/settings.yaml`: quotas, max posting age, source queries.

## Secrets

Never commit `.env` or your CV. Locally, `.env` holds `ANTHROPIC_API_KEY`, `CV_PATH` (a Markdown CV outside the repo) and the Gmail settings.
On GitHub, use repository secrets: `ANTHROPIC_API_KEY`, `CV_MD` (the CV text), `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`, `DIGEST_TO`.
The CV and the key are never logged. `state/score_cache.jsonl` stores only skill names the code found in your CV; rows from rubric v3 and older also hold short "why it fits you" notes, which can name your projects, and are pruned after 35 days.

## Sources and attribution

All free, official APIs or RSS feeds. Every listing links back to its original board page.

| Source | Endpoint | Notes |
|---|---|---|
| [Himalayas](https://himalayas.app/api) | search API | Entry-level, worldwide or Egypt; `free_account` (Apply opens a sign-up page) |
| [Remotive](https://github.com/remotive-com/remote-jobs-api) | public API | off by default (0 picks so far); free set is ~17 jobs; max ~4 calls/day |
| [RemoteOK](https://remoteok.com/api) | public API | `apply_gate: paid` (Apply opens a Premium upsell), so not fetched |
| [Jobicy](https://jobicy.com/jobs-rss-feed) | API v2 | engineering + data-science industries; max once/hour; `free_account` (Apply asks to sign in) |
| [We Work Remotely](https://weworkremotely.com/remote-job-rss-feed) | RSS | 4 programming feeds; `free_account`; its "Anywhere in the World" region is often wrong |
| [Working Nomads](https://www.workingnomads.com) | JSON feed | undocumented, polled once per run; `none` (job link redirects to the employer) |
| [Arbeitnow](https://www.arbeitnow.com/blog/job-board-api) | public API | on trial until 2026-10-19; capped at L4 unless its location says worldwide or EMEA/Egypt; `none` |
| Company boards | [Greenhouse](https://docs.greenhouse.io/job-board.html), [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api) | 27 curated companies in `settings.yaml`; one request per board; direct apply links; a listed job is open now: no "older posting" relaxation, shown as "Open on the company site since <date>", mild ranking penalty after 90 days |
| Local boards (In Egypt section, on) | [Lever](https://github.com/lever/postings-api), [Workable](https://help.workable.com/hc/en-us/articles/115012771647-Using-the-Workable-API), Greenhouse, Ashby | `local.boards` in `settings.yaml`, fetched only while `local.enabled`; one request per board; 60-day age cap. Workable: only `www.workable.com/api/accounts/<name>?details=true` (it redirects once to `apply.workable.com/api/v1/widget`); job pages (`/j/`) and Workable's cross-company search are never requested, so Workable apply links are not live-checked (the job was in the API response that run) |

Per-source counts (fetched, fresh, duplicates, already sent, passed rules, picked) are in `out/<date>/run.json` and `state/runs.jsonl`.
