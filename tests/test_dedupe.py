from datetime import date, datetime, timezone

from jobdigest import dedupe, state
from jobdigest.models import Job

NOW = datetime(2026, 10, 5, tzinfo=timezone.utc)


def job(source, title, company, listing, apply=None, salary="", description=""):
    return Job(source=source, source_job_id=listing, title=title, company=company, listing_url=listing,
               apply_url=apply or listing, posted_at=NOW, salary_text=salary, description_text=description)


def test_same_job_on_two_boards_collapses_by_company_and_title():
    a = job("Himalayas", "Junior Backend Engineer (Remote)", "Beta Corp", "https://himalayas.app/j/1", salary="USD 40k")
    b = job("Remotive", "Junior Backend Engineer", "Beta Corp, Inc.", "https://remotive.com/j/1")
    kept, dups = dedupe.merge([b, a])
    assert kept == [a] and dups == [(b, a)]          # the richer listing (with salary) wins


def test_direct_apply_link_beats_board_page():
    board = job("Remotive", "ML Engineer", "Acme", "https://remotive.com/j/9", salary="USD 50k", description="x" * 500)
    direct = job("RemoteOK", "ML Engineer", "Acme", "https://remoteok.com/j/9", apply="https://jobs.lever.co/acme/9")
    kept, dups = dedupe.merge([board, direct])
    assert kept == [direct] and dups[0][0] is board


def test_same_apply_url_with_different_titles_collapses():
    a = job("RemoteOK", "AI Engineer", "Acme", "https://remoteok.com/j/1", apply="https://jobs.lever.co/acme/1?utm_source=x")
    b = job("Jobicy", "AI Engineer (LLM)", "Acme Labs", "https://jobicy.com/j/1", apply="https://jobs.lever.co/acme/1/")
    kept, dups = dedupe.merge([a, b])
    assert len(kept) == 1 and len(dups) == 1


def test_different_jobs_are_kept():
    a = job("Himalayas", "Backend Engineer", "Acme", "https://himalayas.app/j/1")
    b = job("Himalayas", "ML Engineer", "Acme", "https://himalayas.app/j/2")
    assert dedupe.merge([a, b])[0] == [a, b]


def test_history_matches_sent_and_applied_by_either_key():
    sent = job("Himalayas", "ML Engineer", "Acme", "https://himalayas.app/j/1")
    applied = job("Remotive", "Backend Engineer", "Beta", "https://remotive.com/j/2")
    index = dedupe.history_index([
        {"url_key": sent.url_key, "content_key": sent.content_key, "status": "sent", "sent_on": "2026-10-01"},
        {"url_key": applied.url_key, "content_key": applied.content_key, "status": "applied", "sent_on": "2026-10-02"},
    ])
    repost_elsewhere = job("Jobicy", "ML Engineer (Remote)", "Acme Inc.", "https://jobicy.com/j/77")
    new = job("Jobicy", "Data Platform Engineer", "Acme", "https://jobicy.com/j/78")
    assert dedupe.seen_before(repost_elsewhere, index)["sent_on"] == "2026-10-01"
    assert dedupe.seen_before(applied, index)["status"] == "applied"
    assert dedupe.seen_before(new, index) is None


def test_prune_runs_keeps_recent_rows(tmp_path):
    path = tmp_path / "runs.jsonl"
    state.append_jsonl(path, [{"digest_date": "2026-05-01"}, {"digest_date": "2026-06-10"}, {"digest_date": "2026-10-05"}])
    removed = state.prune_jsonl(path, "digest_date", 120, date(2026, 10, 5))
    assert removed == 1
    assert [r["digest_date"] for r in state.read_jsonl(path)] == ["2026-06-10", "2026-10-05"]


def test_company_boilerplate_does_not_make_different_roles_look_the_same():
    intro = ("At Voiceco we build voice AI for creators. We offer remote work, learning budget, "
             "health cover and equity. We are an equal opportunity employer and welcome everyone. ")
    def j(title, role_text, source="Ashby", sid=None):
        return Job(source=source, source_job_id=sid or title, title=title, company="Voiceco",
                   listing_url=f"https://x.test/{sid or title}", apply_url=f"https://x.test/{sid or title}",
                   posted_at=NOW, description_text=intro + role_text, direct_apply=source == "Ashby")
    board = [j("Data Engineer", "You will build Spark pipelines and own the warehouse models in dbt."),
             j("Fullstack Engineer - Studio", "You will build React editors for the creative studio product."),
             j("Developer Experience Engineer", "You will write SDK docs, samples and run developer events.")]
    stale = j("Applied AI Engineer", "You will ship agent orchestration for go to market teams with LLM APIs.",
              source="Arbeitnow", sid="arb-1")
    copy = j("Data Engineer (Remote)", "You will build Spark pipelines and own the warehouse models in dbt.",
             source="Arbeitnow", sid="arb-2")
    boilerplate = dedupe.company_boilerplate(board + [stale, copy])["voiceco"]
    assert dedupe.same_description(stale, board[0]) is True          # raw text: boilerplate alone matches
    assert not dedupe.on_company_board(stale, board, boilerplate)     # role text differs: not on the board
    assert dedupe.on_company_board(copy, board, boilerplate)          # same role text: on the board
