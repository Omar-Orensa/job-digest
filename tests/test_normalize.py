from jobdigest import normalize


def test_url_key_strips_tracking_www_fragment_and_slash():
    a = normalize.url_key("https://www.Example.com/jobs/123/?utm_source=x&ref=board&id=7#apply")
    b = normalize.url_key("http://example.com/jobs/123?id=7")
    assert a == b == "example.com/jobs/123?id=7"


def test_content_key_ignores_legal_suffix_and_location_noise():
    assert normalize.content_key("Acme, Inc.", "Junior Backend Engineer (Remote)") == normalize.content_key(
        "ACME", "Junior Backend Engineer - Remote, EMEA"
    )


def test_html_to_text():
    assert normalize.html_to_text("<p>Hello <b>world</b></p><ul><li>Python</li><li>SQL</li></ul>") == (
        "Hello world\nPython\nSQL"
    )
    assert normalize.html_to_text("<p>About <a href='#'>Ritual</a> and AI.<br>Next line</p>") == (
        "About Ritual and AI.\nNext line"
    )
    assert normalize.html_to_text(None) == ""


def test_job_id_is_stable():
    assert normalize.job_id("example.com/a") == normalize.job_id("example.com/a")
    assert len(normalize.job_id("example.com/a")) == 12


def test_company_key_ignores_trailing_suffixes_only():
    assert normalize.company_key("Growe Talents") == normalize.company_key("Growe") == "growe"
    assert normalize.company_key("Acme, Inc.") == normalize.company_key("ACME") == "acme"
    assert normalize.company_key("Talent Journey") == "talent journey"
    assert normalize.company_key("Grafana Labs") == "grafana"


def test_annual_usd_min():
    f = normalize.annual_usd_min
    assert f("USD 150,000-250,000 / year") == 150_000
    assert f("$40k - $60k") == 40_000
    assert f("USD 20-30 / hourly") == 20 * 2080
    assert f("USD 8,000 / month") == 96_000
    assert f("CA$ 120,000") is None and f("EUR 90,000") is None and f("USD 20-30") is None and f("") is None


def test_only_location_style_brackets_are_ignored_in_the_duplicate_key():
    key = lambda title: normalize.content_key("ElevenLabs", title)
    assert key("Backend Engineer (Remote)") == key("Backend Engineer (EMEA)") == key("Backend Engineer")
    assert key("Backend Engineer (m/w/d)") == key("Backend Engineer (Remote - US)") == key("Backend Engineer")
    assert key("Full-Stack Engineer (Front-End Leaning)") != key("Full-Stack Engineer (Back-End Leaning)")
    assert key("Full-Stack Engineer (Back-End Leaning)") != key("Full-Stack Engineer")
    assert key("Backend Developer (Go)") != key("Backend Developer (PHP)")
