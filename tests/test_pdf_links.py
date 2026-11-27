from pypdf import PdfReader

from conftest import make_assessment

from jobdigest import pdf, select
from jobdigest.filters import Rules, evaluate
from jobdigest.sources.himalayas import parse_job


def _link_uris(path):
    uris = set()
    for page in PdfReader(path).pages:
        for annot in page.get("/Annots") or []:
            action = annot.get_object().get("/A")
            if action and action.get("/URI"):
                uris.add(str(action["/URI"]))
    return uris


def test_pdf_has_clickable_apply_links(tmp_path, settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    jobs = [parse_job(raw) for page in himalayas_pages.values() for raw in page["jobs"]]
    picked = select.pick([evaluate(rules, j, now) for j in jobs], settings.quotas, now, settings.selection)
    html = pdf.render_html(picked, settings.quotas, now.date(), now)
    assert '"DejaVu Sans"' in html  # CSS must not be HTML-escaped
    path = pdf.write_pdf(html, tmp_path / "digest.pdf")

    expected = {c.job.apply_url for cands in picked.values() for c in cands}
    assert expected, "fixture should produce picks"
    assert expected <= _link_uris(path)
    assert len(PdfReader(path).pages) <= 2


def test_empty_digest_still_renders(tmp_path, settings, now):
    html = pdf.render_html({"ai": [], "backend": []}, settings.quotas, now.date(), now)
    assert "No matching AI / ML jobs today." in html
    assert pdf.write_pdf(html, tmp_path / "empty.pdf").stat().st_size > 0


def test_llm_fields_render_escaped_with_labels(settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    job = parse_job(himalayas_pages["worldwide"]["jobs"][0])
    job = job.model_copy(update={"description_text": job.description_text + "\nOpen to candidates anywhere."})
    cand = evaluate(rules, job, now)
    cand.assessment = make_assessment(
        cand.job.id, cand.job.title, fit_score=55,
        skills_matched=["<script>alert(1)</script>", "PyTorch"],
        eligibility="worldwide", eligibility_evidence="Open to candidates anywhere",
        skills_missing_required=["Airflow"], skills_missing_preferred=["dbt"])
    picked = select.pick([cand], {"ai": 1}, now, settings.selection)
    html = pdf.render_html(picked, {"ai": 1}, now.date(), now)
    assert "&lt;script&gt;" in html and "<script>" not in html
    # Fit comes from the lists, not the model's 55: 2 matched, 1 + 0.5 missing, over the 4-skill minimum = 50.
    assert "Open to candidates anywhere" in html and "Fit 50/100" in html
    assert "<th>Gaps</th><td>Required: Airflow. Nice to have: dbt.</td>" in html
    assert "Matches your CV: &lt;script&gt;alert(1)&lt;/script&gt;, PyTorch." in html
    assert "Lower match" in html                       # fit 50 is below the strict 60


def test_posted_age_uses_calendar_days_in_cairo():
    from datetime import date, datetime, timezone
    d = date(2026, 10, 9)
    assert pdf.posted_age(datetime(2026, 10, 9, 5, 0, tzinfo=timezone.utc), d, "Africa/Cairo") == "today"
    # 22:30 UTC on Oct 7 is 01:30 on Oct 8 in Cairo (UTC+3 in October 2026): yesterday, not 2 days.
    assert pdf.posted_age(datetime(2026, 10, 7, 22, 30, tzinfo=timezone.utc), d, "Africa/Cairo") == "yesterday"
    assert pdf.posted_age(datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc), d, "Africa/Cairo") == "8 days ago"


def test_sections_follow_real_category_and_watch_out_shows_two_flags(settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    jobs = [parse_job(raw) for raw in himalayas_pages["worldwide"]["jobs"][:2]]   # ML intern + junior backend
    ai, backend = (evaluate(rules, j, now) for j in jobs)
    ai.assessment = make_assessment(ai.job.id, ai.job.title, red_flags=["flag one", "flag two", "flag three"])
    backend.assessment = make_assessment(backend.job.id, backend.job.title, category="backend")
    picked = select.pick([ai, backend], {"ai": 0, "backend": 2}, now, settings.selection)
    assert [c.job.title for c in picked["backend"]][0] == "Junior Backend Engineer (Remote)"
    html = pdf.render_html(picked, {"ai": 0, "backend": 2}, now.date(), now)
    ai_section, backend_section = html.split("<h2>")[1:3]
    assert "Machine Learning Engineer Intern" in ai_section and "fills a backend slot" in ai_section
    assert "Machine Learning Engineer Intern" not in backend_section
    assert "flag one; flag two" in ai_section and "flag three" not in ai_section


def test_pdf_shows_only_verified_quotes(settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    job = parse_job(himalayas_pages["worldwide"]["jobs"][1])          # junior backend, description mentions FastAPI
    invented = evaluate(rules, job, now)
    invented.assessment = make_assessment(job.id, job.title, category="backend", eligibility="timezone_only_compatible",
                                          eligibility_evidence="Cairo overlaps with typical US business hours.")
    picked = select.pick([invented], {"ai": 0, "backend": 1}, now, settings.selection)
    html = pdf.render_html(picked, {"ai": 0, "backend": 1}, now.date(), now)
    assert "Cairo overlaps" not in html and invented.eligibility_quote == ""


def test_model_text_has_no_em_dashes(settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    cand = evaluate(rules, parse_job(himalayas_pages["worldwide"]["jobs"][0]), now)
    cand.assessment = make_assessment(cand.job.id, cand.job.title,
                                      red_flags=["needs Go\u2014not listed"], skills_missing_required=["Go \u2014 backend"])
    html = pdf.render_html(select.pick([cand], {"ai": 1}, now, settings.selection), {"ai": 1}, now.date(), now)
    assert "\u2014" not in html and "needs Go, not listed" in html and "Go, backend" in html


def test_wording_long_open_tag_and_region_quote(settings, himalayas_pages, now):
    from datetime import timedelta
    rules = Rules(settings.keywords)
    job = parse_job(himalayas_pages["worldwide"]["jobs"][1])
    job = job.model_copy(update={"direct_apply": True, "posted_at": now - timedelta(days=400),
                                 "description_text": job.description_text + "\nHome based in EMEA (Europe, Middle East and Africa)."})
    cand = evaluate(rules, job, now)
    cand.assessment = make_assessment(job.id, job.title, category="backend", min_years_required=0,
                                      eligibility="region_includes_egypt",
                                      eligibility_evidence="EMEA (Europe, Middle East and Africa)")
    picked = select.pick([cand], {"ai": 0, "backend": 1}, now, settings.selection)
    html = pdf.render_html(picked, {"ai": 0, "backend": 1}, now.date(), now)
    assert "no experience required" in html and "asks 0 years" not in html
    assert '<span class="tag">Long-open posting</span>' in html and cand.labels == []   # not a relaxation
    assert "Open worldwide" not in html and "EMEA (Europe, Middle East and Africa)" in html


def test_contents_short_location_and_link_tag(settings, himalayas_pages, now):
    rules = Rules(settings.keywords)
    job = parse_job(himalayas_pages["worldwide"]["jobs"][1]).model_copy(update={
        "location_raw": "Home Based - Americas; Home Based - APAC; Home based - EMEA; Home Based - Worldwide"})
    cand = evaluate(rules, job, now)
    cand.assessment = make_assessment(job.id, job.title, category="backend")
    picked = select.pick([cand], {"ai": 0, "backend": 1}, now, settings.selection)
    cand.link_status = "unverified"
    html = pdf.render_html(picked, {"ai": 0, "backend": 1}, now.date(), now)
    assert '<a href="#job1">Junior Backend Engineer (Remote)</a>' in html and 'id="job1"' in html
    assert "Home Based - Americas; Home Based - APAC; Home based - EMEA and 1 more" in html
    assert '<span class="tag">Link not verified</span>' in html and "1 job today" in html
