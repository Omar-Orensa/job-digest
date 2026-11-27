import httpx
import pytest

from jobdigest import links
from jobdigest.http import make_client


@pytest.mark.parametrize("url, status, final, expected", [
    ("https://jobs.lever.co/acme/1234-abcd", 200, "https://jobs.lever.co/acme/1234-abcd", "ok"),
    ("https://weworkremotely.com/remote-jobs/acme-backend", 404, "https://weworkremotely.com/remote-jobs/acme-backend", "dead"),
    ("https://acme.com/jobs/9", 410, "https://acme.com/jobs/9", "dead"),
    # a closed Greenhouse job redirects to the board without the job id
    ("https://job-boards.greenhouse.io/canonical/jobs/5703396", 200, "https://job-boards.greenhouse.io/canonical?error=true", "dead"),
    ("https://acme.com/careers/backend", 200, "https://acme.com/careers", "ok"),     # not an ATS: no guessing
    ("https://acme.com/jobs/9", 403, "https://acme.com/jobs/9", "unverified"),          # bot protection
    ("https://acme.com/jobs/9", 503, "https://acme.com/jobs/9", "unverified"),
])
def test_classify(url, status, final, expected):
    assert links.classify(url, status, final)[0] == expected


def test_check_head_then_get_and_timeouts():
    def handler(request):
        if "slow" in request.url.path:
            raise httpx.ReadTimeout("slow", request=request)
        if request.method == "HEAD" and "nohead" in request.url.path:
            return httpx.Response(405)
        return httpx.Response(404 if "gone" in request.url.path else 200)
    client = make_client(transport=httpx.MockTransport(handler))
    urls = ["https://x.test/nohead/1234", "https://x.test/gone/1234", "https://x.test/slow/1234", "https://x.test/ok/1234"]
    results = links.check_many(client, urls, timeout=1, budget=30)
    assert {u: r[0] for u, r in results.items()} == {
        urls[0]: "ok", urls[1]: "dead", urls[2]: "unverified", urls[3]: "ok"}


def test_spent_budget_marks_the_rest_unverified():
    ticks = iter([0, 0, 100, 100, 100])
    client = make_client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    results = links.check_many(client, ["https://x.test/a", "https://x.test/b"], timeout=5, budget=10,
                               clock=lambda: next(ticks))
    assert results["https://x.test/a"][0] == "ok"
    assert results["https://x.test/b"] == ("unverified", "time budget spent")
