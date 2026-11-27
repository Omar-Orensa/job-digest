from datetime import date

from jobdigest import alerts


def summary(llm_status="ok", **extra):
    return {"llm": {"status": llm_status, "reason": "boom"}, **extra}


def test_only_real_failures_alert():
    assert alerts.failure_reasons(summary()) == []
    assert alerts.failure_reasons(summary(selected={"ai": [], "backend": []})) == []   # a thin day is no failure
    assert alerts.failure_reasons(summary("fallback", mode="dry-run"))[0].startswith("LLM scoring failed")
    assert alerts.failure_reasons(summary("fallback", mode="send")) == [
        "No digest sent: LLM scoring failed (boom). Jobs stay unsent and will be scored on the next run."]


def test_once_per_cairo_date():
    history = [{"digest_date": "2026-10-05", "alert_sent": True, "weekly_sent": True}]
    assert alerts.already_alerted(history, "2026-10-05") and not alerts.already_alerted(history, "2026-10-06")
    assert alerts.weekly_already_sent(history, "2026-10-05") and not alerts.weekly_already_sent(history, "2026-10-12")


def test_weekly_status_text():
    def run(day, ok_jobicy, qualifying, picked, cost, mode="send"):
        return {"digest_date": day, "mode": mode, "qualifying": qualifying, "backlog": 7, "deferred": ["a", "b"],
                "selected": {"ai": ["x"] * picked, "backend": []}, "llm": {"cost_usd": cost},
                "sources": {"Himalayas": {"ok": True}, "Jobicy": {"ok": ok_jobicy}}}
    runs = [run("2026-09-30", True, 9, 3, 0.50),                 # last month: not in this month's spend
            run("2026-10-06", True, 4, 4, 0.02), run("2026-10-07", False, 2, 2, 0.03),
            run("2026-10-08", False, 3, 3, 0.01), run("2026-10-12", False, 1, 1, 0.04)]
    text = alerts.weekly_text(runs, date(2026, 10, 12))
    assert "- Jobicy: 1/4, failing 3 runs in a row" in text and "- Himalayas: 4/4" in text
    assert "- 2026-10-07: 2 qualifying, 2 in the digest (send)" in text and "2026-09-30" not in text.split("Qualifying")[1]
    assert "Backlog remaining: 7 jobs (2 still waiting for LLM scoring)" in text
    assert "LLM spend this month: $0.10" in text


def test_weekly_status_orders_runs_by_time_not_file_order():
    # After a union merge, a local run's line can follow the workflow's later lines.
    def run(run_id, day, ok, backlog, qualifying):
        return {"run_id": run_id, "digest_date": day, "mode": "dry-run", "qualifying": qualifying, "backlog": backlog,
                "selected": {}, "llm": {}, "sources": {"Jobicy": {"ok": ok}}}
    runs = [run("20261008T083500Z", "2026-10-08", False, 5, 2), run("20261009T083500Z", "2026-10-09", False, 4, 3),
            run("20261008T070000Z", "2026-10-08", True, 9, 7)]       # merged in last, ran first
    current = run("20261010T083500Z", "2026-10-10", False, 3, 1)
    text = alerts.weekly_text(runs + [current], date(2026, 10, 10))
    assert "- Jobicy: 1/4, failing 3 runs in a row" in text          # file order would say 1 in a row
    assert "- 2026-10-08: 2 qualifying" in text                      # the later of that day's two runs
    assert "Backlog remaining: 3 jobs" in text


def _day(run_id, day, picked, **extra):
    return {"run_id": run_id, "digest_date": day, "mode": "dry-run", "selected": {"ai": ["x"] * picked, "backend": []},
            "llm": {}, "sources": {}, **extra}


def test_weekly_status_counts_short_and_empty_days():
    # Week 2026-10-06 to 10-12: runs on 5 days (one full, one with 0 picks), no run on 10-09 and 10-11.
    runs = [_day("20261006T0835Z", "2026-10-06", 5), _day("20261007T0835Z", "2026-10-07", 3),
            _day("20261008T0835Z", "2026-10-08", 0), _day("20261010T0835Z", "2026-10-10", 0),
            _day("20261010T0700Z", "2026-10-10", 4),                     # earlier run that day: the later one counts
            _day("20261012T0835Z", "2026-10-12", 2)]
    text = alerts.weekly_text(runs, date(2026, 10, 12))
    assert "- short days: 6 of 7 (fewer than 5 jobs), empty days: 4" in text
    assert "- short days: 7 of 7 (fewer than 6 jobs)" in alerts.weekly_text(runs, date(2026, 10, 12), full=6)


def test_weekly_funnel_sums_the_last_run_of_each_day_and_names_the_top_rejections():
    def day(run_id, d, picked, rejections=None):
        extra = {"fetched_fresh": 100, "unique": 80, "passed_rules": 6, "qualifying": 2}
        return _day(run_id, d, picked, **extra, **({"rejections": rejections} if rejections else {}))
    runs = [day("20261008T0835Z", "2026-10-08", 1),                      # before rejection counts existed
            day("20261009T0700Z", "2026-10-09", 1, {"seniority": 99}),   # replaced by the later run that day
            day("20261009T0835Z", "2026-10-09", 2, {"seniority": 40, "location": 30, "duplicate": 10}),
            day("20261010T0835Z", "2026-10-10", 0, {"seniority": 41, "title not AI/backend": 25, "location": 5,
                                                    "stale": 3, "excluded word": 2, "low fit": 1})]
    funnel = next(l for l in alerts.weekly_text(runs, date(2026, 10, 10)).splitlines() if l.startswith("- funnel"))
    assert funnel == ("- funnel: 300 fetched, 240 unique, 18 passed rules, 6 qualifying, 3 in the digest; "
                      "top rejections: seniority 81, location 35, title not AI/backend 25, duplicate 10, stale 3 "
                      "(2 of 3 days recorded)")
    old = alerts.weekly_text(runs[:1], date(2026, 10, 10))
    assert "top rejections: not recorded yet" in old


def test_rejection_category_uses_the_latest_rejecting_reason():
    cat = alerts.rejection_category
    assert cat(["backend title", "senior title word 'Senior'"]) == "seniority"
    assert cat(["AI title", "LLM: senior role (no years stated)"]) == "seniority"
    assert cat(["AI title", "mid level (allow_mid_stretch off)"]) == "seniority"
    assert cat(["AI title", "LLM: location excludes Egypt: 'US only'"]) == "location"
    assert cat(["backend title", "onsite role outside Egypt: 'Berlin'"]) == "location"
    assert cat(["title is not an AI or backend role"]) == "title not AI/backend"
    assert cat(["excluded title word 'Data Engineer'"]) == "excluded word"
    assert cat(["company cooldown until 2027-04-15"]) == "company cooldown"
    assert cat(["duplicate of Jobicy listing 0123456789ab"]) == "duplicate"
    assert cat(["not on company board"]) == "absence rule"
    assert cat(["AI title", "below the ladder (fit 43, eligibility worldwide, floor 50)",
                "missing skills already covered, dropped: Go"]) == "low fit"     # a later note does not count
    assert cat(["AI title", "apply link dead (HTTP 404); replaced by the next candidate"]) == "dead link"
    assert cat(["employment type 'part-time'"]) == "employment type"
    assert cat(["something new"]) == "other"
    assert alerts.rejection_counts([["not on company board"], ["senior title word 'Staff'"],
                                    ["senior title word 'Lead'"]], stale=4) == \
        {"seniority": 2, "stale": 4, "absence rule": 1}
