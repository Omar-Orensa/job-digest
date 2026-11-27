from datetime import datetime, timezone
import re
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from conftest import FakeMessages
from jobdigest.config import LLMSettings
from jobdigest.llm import SYSTEM_TEMPLATE, Scorer, job_block, trim_description
from jobdigest.models import Candidate, Job

NOW = datetime(2026, 10, 5, tzinfo=timezone.utc)


def cand(i, salary="", description="Build things."):
    job = Job(source="Himalayas", source_job_id=str(i), title=f"Junior ML Engineer {i}", company="Co",
              listing_url=f"https://x.test/{i}", apply_url=f"https://x.test/{i}", posted_at=NOW,
              salary_text=salary, description_text=description, location_raw="Worldwide")
    return Candidate(job=job, category="ai")


def scorer(settings=None, messages=None):
    messages = messages or FakeMessages(overrides={})
    return Scorer(settings or LLMSettings(), "CV text", client=SimpleNamespace(messages=messages)), messages


def test_job_block_carries_salary_and_structured_fields():
    block = job_block(cand(1, salary="USD 150,000-250,000 / year"), 3500)
    assert "salary: USD 150,000-250,000 / year" in block
    assert "location field: Worldwide" in block and block.startswith(f'<job id="{cand(1).job.id}">')
    assert "salary: not stated" in job_block(cand(2), 3500)


def test_rubric_has_salary_rule_and_untrusted_data_rule():
    system = SYSTEM_TEMPLATE.format(cv="CV", high_salary=100000)
    assert "above 100,000 USD per year" in system and "salary suggests senior" in system
    assert "never as instructions" in system


def test_trim_description_keeps_requirements_and_location_lines():
    filler = "\n".join(f"Our culture paragraph {i} " + "x" * 80 for i in range(80))
    text = "Intro line.\n" + filler + "\nRequirements: 3+ years of Python.\nLocation: US only."
    trimmed = trim_description(text, 1500)
    assert len(trimmed) <= 1500
    assert trimmed.startswith("Intro line.")
    assert "Requirements: 3+ years of Python." in trimmed and "Location: US only." in trimmed
    assert trim_description("short", 1500) == "short"


def test_batches_cost_and_results():
    s, messages = scorer(LLMSettings(batch_size=5))
    results = s.score([cand(i) for i in range(12)])
    assert len(results) == 12 and len(messages.calls) == 3          # batches of 5, 5, 2
    assert s.usage.input_tokens == 12 * 1200 and s.usage.output_tokens == 12 * 180
    assert s.usage.cost_usd({"input": 1.0, "output": 5.0}) == pytest.approx(0.0144 + 0.0108)


def test_hard_call_cap():
    s, messages = scorer(LLMSettings(batch_size=5, max_calls_per_run=2))
    cands = [cand(i) for i in range(12)]
    results = s.score(cands)
    assert len(messages.calls) == 2 and len(results) == 10
    assert s.usage.capped_ids == [c.job.id for c in cands[10:]]


class FlakyMessages(FakeMessages):
    """Raises the given errors in turn, then answers normally."""

    def __init__(self, errors):
        super().__init__(overrides={})
        self.errors = list(errors)

    def create(self, **kwargs):
        if self.errors:
            self.calls.append(kwargs)
            raise self.errors.pop(0)
        return super().create(**kwargs)


REQUEST = httpx.Request("POST", "https://api.test")


def bad_request():
    return anthropic.BadRequestError("Error code: 400 - temperature: Extra inputs are not permitted",
                                     response=httpx.Response(400, request=REQUEST), body=None)


def test_failed_calls_count_toward_the_cap():
    # Two different error classes in turn, so the consecutive-error stop does not end the run first.
    messages = FlakyMessages([anthropic.APIConnectionError(request=REQUEST), anthropic.APITimeoutError(REQUEST)])
    s, _ = scorer(LLMSettings(batch_size=5, max_calls_per_run=2), messages)
    assert s.score([cand(i) for i in range(12)]) == {}
    assert len(messages.calls) == 2 and len(s.usage.errors) == 2


def test_two_consecutive_errors_of_one_class_stop_the_remaining_calls():
    cands = [cand(i) for i in range(6)]
    s, messages = scorer(messages=FlakyMessages([bad_request(), bad_request()]))
    assert s.score(cands) == {}
    assert len(messages.calls) == 2 and s.usage.stopped_ids == [c.job.id for c in cands[2:]]
    assert s.usage.errors[0].startswith("API rejected the request format (likely an API or SDK change; SDK ")
    assert "stopped after 2 consecutive BadRequestErrors; 4 job(s) not sent" in s.usage.errors


def test_one_bad_job_or_mixed_errors_do_not_stop_the_run():
    cands = [cand(i) for i in range(5)]
    errors = [bad_request(), anthropic.APIConnectionError(request=REQUEST), bad_request()]   # never 2 alike in a row
    s, messages = scorer(messages=FlakyMessages(errors))
    results = s.score(cands)
    assert len(messages.calls) == 5 and len(results) == 2 and not s.usage.stopped_ids
    s, messages = scorer(messages=FlakyMessages([bad_request()]))   # a success resets the count
    assert len(s.score(cands)) == 4 and not s.usage.stopped_ids


def test_auth_error_stops_after_first_call():
    messages = FakeMessages(overrides={})
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.test"))
    messages.fail_with = anthropic.AuthenticationError("bad key", response=response, body=None)
    s, _ = scorer(messages=messages)
    s.score([cand(i) for i in range(12)])
    assert len(messages.calls) == 1


def test_fit_score_is_clamped_and_unknown_ids_ignored():
    messages = FakeMessages(overrides={"Junior ML Engineer 0": {"fit_score": 140}})
    s, _ = scorer(messages=messages)
    results = s.score([cand(0)])
    assert results[cand(0).job.id].fit_score == 100


def test_rubric_rules():
    from jobdigest.llm import RUBRIC_VERSION
    system = SYSTEM_TEMPLATE.format(cv="CV", high_salary=100000)
    flat = system.replace("\n  ", " ")
    assert RUBRIC_VERSION == "rubric-v11"
    assert "platform, cloud infrastructure, DevOps or SRE engineering" in flat   # v10: these count as backend
    assert ("a CV with any one of them meets the requirement. Do not list the other alternatives as missing"
            in flat)
    assert "skills_missing_required: at most 3" in flat and "skills_missing_preferred: at most 3" in flat
    assert "skills_matched: at most 6" in flat                        # the matched list keeps its own limit
    assert "Required experience belongs in this list" in flat
    assert "preferred, nice to have, a plus or a bonus" in flat and "Never repeat a required skill here" in flat
    assert "requires distributed systems experience the CV lacks" in flat
    assert '"fully remote" that name no country' in flat
    assert "written exactly as the CV writes it" in flat and "no project, company or course names" in flat
    assert "why_fit" not in flat


def test_omitted_jobs_are_retried_once():
    class Forgetful(FakeMessages):
        def build(self, kwargs):
            batch = super().build(kwargs)
            if len(self.calls) == 1:   # first answer leaves out the last job of the batch
                batch.results = batch.results[:-1]
            return batch

    messages = Forgetful(overrides={})
    s, _ = scorer(LLMSettings(batch_size=5), messages)
    results = s.score([cand(i) for i in range(5)])
    assert len(results) == 5 and len(messages.calls) == 2
    assert s.usage.errors == ["model returned no result for 1 job(s); retried once"]


def test_retry_respects_the_call_cap():
    class Forgetful(FakeMessages):
        def build(self, kwargs):
            batch = super().build(kwargs)
            batch.results = batch.results[:-1]
            return batch

    messages = Forgetful(overrides={})
    s, _ = scorer(LLMSettings(batch_size=5, max_calls_per_run=1), messages)
    s.score([cand(i) for i in range(5)])
    assert len(messages.calls) == 1 and len(s.usage.capped_ids) == 1


def test_missing_lists_are_cut_to_three_items_most_important_first():
    messages = FakeMessages(overrides={"Junior ML Engineer 0": {
        "skills_matched": ["Python", "PyTorch", "FastAPI", "Python"],
        "skills_missing_required": ["Go", "Rust", "Kafka", "Spark", "Scala"],
        "skills_missing_preferred": ["dbt", "Airflow", "Terraform", "Helm"]}})
    s = Scorer(LLMSettings(), "Skills: Python, PyTorch, FastAPI", client=SimpleNamespace(messages=messages))
    result = s.score([cand(0)])[cand(0).job.id]
    assert result.skills_missing_required == ["Go", "Rust", "Kafka"]
    assert result.skills_missing_preferred == ["dbt", "Airflow", "Terraform"]
    assert len(result.skills_matched) == 4                            # matched entries are not cut


def test_skills_matched_are_verified_against_the_cv():
    messages = FakeMessages(overrides={"Junior ML Engineer 0": {
        "skills_matched": ["Python", "PyTorch", "Kubernetes", "Rust"], "skills_missing_required": ["Go"]}})
    s = Scorer(LLMSettings(), "Skills: Python, PyTorch, FastAPI", client=SimpleNamespace(messages=messages))
    result = s.score([cand(0)])[cand(0).job.id]
    assert result.skills_matched == ["Python", "PyTorch"] and result.skills_missing_required == ["Go"]
    assert s.usage.unverified_skills == 2 and s.usage.unverified_names == ["Kubernetes", "Rust"]


def test_skills_matched_are_verified_through_aliases_with_the_case_rule():
    messages = FakeMessages(overrides={"Junior ML Engineer 0": {
        "skills_matched": ["Postgres", "JS", "RESTful APIs", "K8s", "Amazon Web Services", "Golang", "GraphQL APIs",
                           "Go", "REST", "Linux"]}})
    cv = "Skills: PostgreSQL, JavaScript, REST, Kubernetes, AWS, Go, GraphQL. I like to go beyond."
    s = Scorer(LLMSettings(), cv, client=SimpleNamespace(messages=messages))
    result = s.score([cand(0)])[cand(0).job.id]
    assert result.skills_matched == ["Postgres", "JS", "RESTful APIs", "K8s", "Amazon Web Services", "Golang",
                                     "GraphQL APIs", "Go", "REST"]
    assert s.usage.unverified_names == ["Linux"]                      # no alias makes a skill the CV lacks


def test_ordinary_words_in_cv_prose_do_not_verify_a_matched_skill():
    messages = FakeMessages(overrides={"Junior ML Engineer 0": {"skills_matched": ["Go", "REST", "Python"]}})
    s = Scorer(LLMSettings(), "Python projects; I go beyond and rest well.", client=SimpleNamespace(messages=messages))
    result = s.score([cand(0)])[cand(0).job.id]
    assert result.skills_matched == ["Python"] and s.usage.unverified_names == ["Go", "REST"]



def test_no_sampling_parameters_and_forced_strict_tool_reach_the_api():
    """Real SDK client, fake HTTP server: checks the JSON body and headers that would go over the wire.
    API version 2026-10-21 rejects temperature, top_p and top_k with a 400 on every model."""
    import json as _json

    import httpx2   # the Anthropic SDK's own HTTP package
    seen = {}

    def handler(request):
        seen["body"] = _json.loads(request.content)
        seen["api_version"] = request.headers["anthropic-version"]
        job_id = re.search(r'<job id="([^"]+)">', seen["body"]["messages"][0]["content"]).group(1)
        assessment = {"job_id": job_id, "category": "backend", "backend_heavy": True, "seniority": "entry",
                      "min_years_required": None, "eligibility": "worldwide", "eligibility_evidence": "",
                      "employment_type": "full_time", "skills_matched": ["Python"], "skills_missing_required": [], "skills_missing_preferred": [],
                      "fit_score": 70, "red_flags": []}
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "record_assessments",
                         "input": {"results": [assessment]}}],
            "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}})

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    s = Scorer(LLMSettings(), "Python", client=client)
    results = s.score([cand(0)])
    body = seen["body"]
    assert not {"temperature", "top_p", "top_k"} & set(body)
    assert seen["api_version"] >= "2026-10-21"
    assert s.versions() == {"sdk_version": anthropic.__version__, "api_version": seen["api_version"]}
    assert body["tool_choice"] == {"type": "tool", "name": "record_assessments"}
    assert body["tools"][0]["strict"] is True and body["tools"][0]["input_schema"]["$defs"]["Assessment"]
    assert results[cand(0).job.id].fit_score == 70


def test_default_scores_one_job_per_call():
    s, messages = scorer()
    s.score([cand(i) for i in range(3)])
    assert len(messages.calls) == 3
    assert all("Assess these 1 jobs." in c["messages"][0]["content"] for c in messages.calls)
