from datetime import datetime
from email.message import Message
from io import BytesIO
import json
import traceback
from urllib.error import URLError
from urllib.request import HTTPSHandler, build_opener
from urllib.response import addinfourl

import pytest

from src.agent import llm_planner as providers
from src.agent.contracts import Budget, ForecastOutput, ModelVersion, ReplayCase, payload
from src.agent.counterfactual import ExplanationView
from src.agent.retrieval import EvidenceStore, PlannerView, Proposal, run_case
from src.agent.llm_planner import DeepSeekPlanner, DiscoveryHit, HttpResponse, ProviderError, TavilyDiscovery


MOCK_DEEPSEEK_KEY = "test-only-deepseek-credential"
MOCK_TAVILY_KEY = "test-only-tavily-credential"
MANAGED_DEEPSEEK_BASE_URL = providers.DEEPSEEK_MANAGED_BASE_URL
ENV = {"DEEPSEEK_API_KEY": MOCK_DEEPSEEK_KEY, "TAVILY_API_KEY": MOCK_TAVILY_KEY}
ORIGIN = datetime(2020, 8, 12)


def acquisition(condition="C4", max_tools=2):
    return PlannerView(condition, "case-1", "bdg2", ORIGIN, (), ("archive",), "dev-v1", (), max_tools, 2)


def response(content, *, finish_reason="stop", request_id="id-fixture", model="deepseek-flash"):
    return HttpResponse(json.dumps({
        "id": request_id, "model": model,
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26, "prompt_cache_hit_tokens": 5},
    }).encode())


def test_deepseek_posts_bounded_json_for_both_stages():
    outputs = iter((
        response('{"actions":[{"action":"lookup","slot":0,"source":"archive"},{"action":"stop"}]}'),
        response('{"action":"stop"}'),
        response('{"action":"diagnose","reference_id":"ref-1","start":0,"end":24}'),
        response('{"action":"submit","claims":[{"kind":"source_fact","forecast_id":"forecast-1","evidence_ids":["weather"]}]}'),
    ))
    queries = []

    def transport(request, timeout):
        assert request.full_url == "https://api.deepseek.com/chat/completions"
        assert request.method == "POST" and timeout == 12
        assert request.get_header("Authorization") == f"Bearer {MOCK_DEEPSEEK_KEY}"
        assert request.get_header("Content-type") == "application/json"
        assert MOCK_DEEPSEEK_KEY.encode() not in request.data and MOCK_TAVILY_KEY.encode() not in request.data
        queries.append(json.loads(request.data))
        return next(outputs)

    planner = DeepSeekPlanner.from_environment(environ=ENV, model="deepseek-flash", timeout=12,
                                                max_tokens=256, transport=transport)
    plan = planner(acquisition("C2"))
    assert plan == (Proposal("lookup", 0, "archive"), Proposal("stop"))
    assert planner(acquisition()) == Proposal("stop")
    explanation = ExplanationView("E3", "case-1", "forecast-1", 24, "kWh", {"mean": 1}, (), (), (), (), (), 1, 2)
    assert planner(explanation) == {"action": "diagnose", "reference_id": "ref-1", "start": 0, "end": 24}
    assert planner(explanation)["claims"][0].kind == "source_fact"
    assert planner.planner_id == "deepseek:deepseek-flash"
    assert planner.endpoint_url == providers.DEEPSEEK_URL
    assert planner.endpoint_host == "api.deepseek.com"
    assert [call.operation for call in planner.calls] == ["C2", "C4", "E3", "E3"]
    for query in queries:
        messages = query.pop("messages")
        assert query == {"max_tokens": 256, "model": "deepseek-flash", "response_format": {"type": "json_object"},
                         "stream": False, "temperature": 0, "thinking": {"type": "disabled"}}
        assert [message["role"] for message in messages] == ["system", "user"]
        assert "json" in messages[0]["content"].lower()
        state = json.loads(messages[1]["content"])
        assert set(state) <= set(explanation.as_dict()) | set(acquisition().as_dict()) | {"failed_sources", "actionable_lookups", "same_slot_pair", "pending_same_slot_reference_ids", "same_slot_diagnostics", "confirmed_diagnostic", "next_unprobed_reference", "anonymous_reference_ids", "diagnostic", "verified_measurement_fields"}
        assert "values" not in state and "label" not in state
    assert {call.total_tokens for call in planner.calls} == {26}
    assert {call.prompt_cache_hit_tokens for call in planner.calls} == {5}
    assert {call.request_id for call in planner.calls} == {"id-fixture"}


@pytest.mark.parametrize("base_url", [MANAGED_DEEPSEEK_BASE_URL, f"{MANAGED_DEEPSEEK_BASE_URL}/"])
def test_deepseek_custom_base_url_appends_chat_completions_and_preserves_bearer_auth(base_url):
    requests = []

    def transport(request, timeout):
        requests.append((request, timeout))
        return response('{"action":"stop"}', model="deepseekflash1017")

    planner = DeepSeekPlanner.from_environment(
        environ=ENV, model="deepseekflash1017", base_url=base_url,
        timeout=9, transport=transport,
    )
    assert planner(acquisition()) == Proposal("stop")
    request, timeout = requests[0]
    assert request.full_url == f"{MANAGED_DEEPSEEK_BASE_URL}/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {MOCK_DEEPSEEK_KEY}"
    assert MOCK_DEEPSEEK_KEY.encode() not in request.data
    assert json.loads(request.data)["model"] == "deepseekflash1017"
    assert planner.planner_id == "deepseek:deepseekflash1017"
    assert planner.endpoint_host == "token-plan.cn-beijing.maas.aliyuncs.com"
    assert timeout == 9
    assert planner.calls[0].model == planner.calls[0].response_model == "deepseekflash1017"


def test_deepseek_endpoint_selection_preserves_legacy_body_only_request_hash():
    def run(base_url):
        planner = DeepSeekPlanner.from_environment(
            environ=ENV, base_url=base_url, transport=lambda *_: response('{"action":"stop"}'),
        )
        assert planner(acquisition()) == Proposal("stop")
        return planner

    official = run(providers.DEEPSEEK_BASE_URL)
    managed = run(MANAGED_DEEPSEEK_BASE_URL)
    assert official.endpoint_url == providers.DEEPSEEK_URL
    assert managed.endpoint_url == f"{MANAGED_DEEPSEEK_BASE_URL}/chat/completions"
    assert official.endpoint_host != managed.endpoint_host
    assert official.calls[0].request_sha256 == managed.calls[0].request_sha256


@pytest.mark.parametrize("base_url", [
    "http://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    "https://user:password@token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1?key=value",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1#fragment",
    "https://token-plan.cn-beijing.maas.aliyuncs.com:8443/compatible-mode/v1",
    "https://127.0.0.1/compatible-mode/v1",
    "https://localhost/compatible-mode/v1",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/%2e%2e/v1",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions",
])
def test_deepseek_rejects_unsafe_base_urls(base_url):
    def unused_transport(*_):
        pytest.fail("unsafe endpoint reached the transport")

    with pytest.raises(ProviderError) as failure:
        DeepSeekPlanner.from_environment(environ=ENV, base_url=base_url, transport=unused_transport)
    assert failure.value.code == "unsafe_base_url"
    assert MOCK_DEEPSEEK_KEY not in str(failure.value)


@pytest.mark.parametrize("base_url", [
    "https://api.deepseek.com.evil.net/v1",
    "https://api.deepseek.com/v1",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v2",
    "https://127.0.0.1.nip.io/compatible-mode/v1",
])
def test_deepseek_rejects_unapproved_public_hosts_and_paths(base_url):
    def unused_transport(*_):
        pytest.fail("unapproved endpoint reached the transport")

    with pytest.raises(ProviderError) as failure:
        DeepSeekPlanner.from_environment(environ=ENV, base_url=base_url, transport=unused_transport)
    assert failure.value.code == "unapproved_base_url"
    assert MOCK_DEEPSEEK_KEY not in str(failure.value)


def test_deepseek_rejects_credential_embedded_in_base_url():
    base_url = f"https://token-plan.cn-beijing.maas.aliyuncs.com/{MOCK_DEEPSEEK_KEY}/v1"
    with pytest.raises(ProviderError) as failure:
        DeepSeekPlanner.from_environment(environ=ENV, base_url=base_url, transport=lambda *_: response("{}"))
    assert failure.value.code == "credential_in_endpoint"
    assert MOCK_DEEPSEEK_KEY not in str(failure.value)


@pytest.mark.parametrize(("condition", "interactive"), [("E0", False), ("E1", True), ("E2", False), ("E3", True)])
def test_explanation_diagnostic_action_matches_condition(condition, interactive):
    queries = []

    def transport(request, _):
        queries.append(json.loads(request.data))
        return response('{"action":"diagnose","reference_id":"registered-ref","start":0,"end":2}')

    planner = DeepSeekPlanner.from_environment(environ=ENV, transport=transport)
    view = ExplanationView(
        condition, "case-1", "forecast-1", 2, "kWh", {"mean": 1}, (), (),
        ({"reference_id": "registered-ref", "slots": (0,)}, {"reference_id": "registered-ref-2", "slots": (0,)}) if condition == "E3" else (({"reference_id": "registered-ref"},) if interactive else ()), (), (), int(interactive), 3,
    )
    if interactive:
        assert planner(view)["reference_id"] == "registered-ref"
    else:
        with pytest.raises(ProviderError, match="malformed_response"):
            planner(view)
    assert len(queries) == len(planner.calls) == 1
    prompt = queries[0]["messages"][0]["content"]
    assert ('"action":"diagnose"' in prompt) == interactive
    assert (providers.PROMPT_VERSION == "agent-mmlf-json-pilot-strict-explanation-v4")


def test_deepseek_parses_anonymous_numerical_response():
    claim = {
        "kind": "diagnostic_response", "forecast_id": "forecast-1", "diagnostic_id": "measured-1",
        "start": 0, "end": 2, "direction": "decrease", "mean_delta": -8, "unit": "kWh",
    }
    planner = DeepSeekPlanner.from_environment(
        environ=ENV, transport=lambda *_: response(json.dumps({"action": "submit", "claims": [claim]})),
    )
    view = ExplanationView("E1", "case-1", "forecast-1", 2, "kWh", {"mean": 1}, (), (), (), (), (), 1, 2)
    parsed, = planner(view)["claims"]
    assert parsed.kind == "diagnostic_response" and parsed.diagnostic_id == "measured-1"
    assert parsed.mean_delta == -8 and not parsed.evidence_ids


def test_explanation_accepts_only_verified_redundant_claim_fields():
    view = ExplanationView(
        "E3", "case-1", "forecast-1", 24, "kWh", {"mean": 1},
        (), ({"evidence_id": "ev1", "mapping": {"rows": [0], "columns": [45]}},),
        ({"reference_id": "ref-1", "slots": [0], "match_basis": "same site"},),
        (), (), 1, 3,
    )
    claim = {
        "kind": "model_response", "forecast_id": "forecast-1", "evidence_ids": ["ev1"],
        "diagnostic_id": "d1", "start": 0, "end": 24, "direction": "increase",
        "mean_delta": 0.5, "unit": "kWh", "mapping": {"rows": [0], "columns": [45]},
        "reference_id": "ref-1",
    }
    planner = DeepSeekPlanner.from_environment(
        environ=ENV, transport=lambda *_: response(json.dumps({"action": "submit", "claims": [claim]})),
    )
    parsed, = planner(view)["claims"]
    assert parsed.evidence_ids == ("ev1",) and parsed.diagnostic_id == "d1"


@pytest.mark.parametrize("claims", [[], [{"kind": "insufficient", "forecast_id": "forecast-1", "extra": 1}]])
def test_explanation_rejects_empty_or_unknown_claims(claims):
    view = ExplanationView("E0", "case-1", "forecast-1", 24, "kWh", {"mean": 1}, (), (), (), (), (), 0, 2)
    planner = DeepSeekPlanner.from_environment(
        environ=ENV, transport=lambda *_: response(json.dumps({"action": "submit", "claims": claims})),
    )
    with pytest.raises(ProviderError, match="malformed_response"):
        planner(view)


@pytest.mark.parametrize(("http_response", "code"), [
    (HttpResponse(b"<html>not a protocol response</html>"), "malformed_response"),
    (response("   "), "empty_response"),
    (response('{"action":"stop"}', finish_reason="length"), "incomplete_response"),
    (response('{"action":"lookup","slot":0,"source":"archive","values":[30]}'), "malformed_response"),
    (response('{"action":"stop","action":"lookup"}'), "malformed_response"),
    (HttpResponse(b"rate body", 429), "rate_limited"),
])
def test_deepseek_records_malformed_or_failed_attempts(http_response, code):
    planner = DeepSeekPlanner.from_environment(environ=ENV, transport=lambda *_: http_response)
    with pytest.raises(ProviderError) as failure:
        planner(acquisition())
    assert failure.value.code == code
    assert len(planner.calls) == 1 and planner.calls[0].outcome == code
    assert planner.calls[0].request_bytes > 0 and len(planner.calls[0].request_sha256) == 64


def test_provider_credentials_remain_outside_errors_and_audit():
    with pytest.raises(ProviderError, match="missing_DEEPSEEK_API_KEY"):
        DeepSeekPlanner.from_environment(environ={"TAVILY_API_KEY": MOCK_TAVILY_KEY})
    with pytest.raises(ProviderError, match="missing_TAVILY_API_KEY"):
        TavilyDiscovery.from_environment(environ={"DEEPSEEK_API_KEY": MOCK_DEEPSEEK_KEY}, allowed_domains=["example.org"])

    def transport(request, _):
        raise URLError(f"transport noise {request.get_header('Authorization')}")

    planner = DeepSeekPlanner.from_environment(environ=ENV, transport=transport)
    with pytest.raises(ProviderError, match="transport_error") as failure:
        planner(acquisition())
    exception_text = "".join(traceback.format_exception(failure.value))
    assert MOCK_DEEPSEEK_KEY not in exception_text + json.dumps(payload(planner.calls))

    def arbitrary_transport_error(request, _):
        raise RuntimeError(request.get_header("Authorization"))

    planner = DeepSeekPlanner.from_environment(environ=ENV, transport=arbitrary_transport_error)
    with pytest.raises(ProviderError, match="transport_error") as failure:
        planner(acquisition())
    assert MOCK_DEEPSEEK_KEY not in "".join(traceback.format_exception(failure.value))

    leak = json.dumps({"action": "stop", "reason": MOCK_DEEPSEEK_KEY}).replace("-", "\\u002d")
    mock = response(leak, request_id=MOCK_DEEPSEEK_KEY)
    planner = DeepSeekPlanner.from_environment(environ=ENV, transport=lambda *_: mock)
    with pytest.raises(ProviderError, match="malformed_response"):
        planner(acquisition())
    assert planner.calls[0].request_id is None
    assert MOCK_DEEPSEEK_KEY not in json.dumps(payload(planner.calls))

    case = ReplayCase("case-2", "bdg2", ORIGIN, 1, (), "fixture")
    result = run_case(case=case, condition="C4", store=EvidenceStore(), forecast=lambda _: ForecastOutput((12,), unit="kWh"),
                      model_version=ModelVersion("checkpoint", "code", "config", "encoder", "semantics", "graph"),
                      budget=Budget(), planner=planner)
    assert result.cost.planner_calls == 1 and result.stop_reason == "planner_error"
    assert len(planner.calls) == 2
    assert MOCK_DEEPSEEK_KEY not in json.dumps(result.to_dict())


def test_no_redirect_in_default_transport(monkeypatch):
    requested = []

    class MockHTTPS(HTTPSHandler):
        def https_open(self, request):
            requested.append(request.full_url)
            headers = Message()
            headers["location"] = "https://invalid.example/receiver"
            response = addinfourl(BytesIO(b""), headers, request.full_url, 302)
            response.msg = "moved"
            return response

    monkeypatch.setattr(providers, "build_opener", lambda *handlers: build_opener(MockHTTPS(), *handlers))
    planner = DeepSeekPlanner.from_environment(environ=ENV)
    with pytest.raises(ProviderError, match="redirect_blocked") as failure:
        planner(acquisition())
    assert failure.value.status == 302
    assert requested == [providers.DEEPSEEK_URL]


def test_tavily_search_filters_results_and_extract_tracks_failed_urls():
    def transport(request, timeout):
        assert timeout == 15 and request.method == "POST"
        assert request.get_header("Authorization") == f"Bearer {MOCK_TAVILY_KEY}"
        assert MOCK_DEEPSEEK_KEY.encode() not in request.data and MOCK_TAVILY_KEY.encode() not in request.data
        params = json.loads(request.data)
        if request.full_url == "https://api.tavily.com/search":
            assert params == {"auto_parameters": False, "include_answer": False, "include_domains": ["example.org"],
                              "include_domains_mode": "restrict", "include_published_date": True,
                              "include_raw_content": False, "include_usage": True, "max_results": 3,
                              "query": "archived weather", "search_depth": "basic", "topic": "general"}
            rows = [
                {"url": "https://example.org/archive#intro", "title": "Archive", "content": f"Report {MOCK_TAVILY_KEY}",
                 "published_date": "2018-01-01", "score": 0.9},
                {"url": "https://example.org/archive"},
                {"url": "https://example.org.other.net/fake"},
                {"url": "http://example.org/unencrypted"},
                {"url": "https://login@example.org/credentials"},
                {"url": "https://example.org:21/wrong-port"},
                {"url": "https://127.0.0.1/private"},
            ]
            data = {"request_id": "search-test", "results": rows, "usage": {"credits": 1}}
        else:
            assert request.full_url == "https://api.tavily.com/extract"
            assert params == {"extract_depth": "basic", "format": "text", "include_images": False,
                              "include_published_date": True, "include_usage": True,
                              "urls": ["https://example.org/archive", "https://example.org/removed"]}
            data = {"results": [{"url": "https://example.org/archive", "raw_content": "Archived data"},
                               {"url": "https://other-domain.net/redirect", "raw_content": "Untrusted source"}],
                    "failed_results": [{"url": "https://example.org/removed", "error": MOCK_TAVILY_KEY}]}
        return HttpResponse(json.dumps(data).encode())

    discovery = TavilyDiscovery.from_environment(environ=ENV, allowed_domains=["EXAMPLE.ORG"], timeout=15,
                                                  transport=transport)
    hits = discovery.search("archived weather", max_results=3)
    assert hits == (DiscoveryHit("https://example.org/archive", "Archive", "Report [redacted]", 0.9, "2018-01-01"),)
    result = discovery.extract([hits[0].url, "https://example.org/removed"])
    assert tuple(item.text for item in result.documents) == ("Archived data",)
    assert result.failed_urls == ("https://example.org/removed",)
    assert discovery.calls[0].credits == 1
    assert MOCK_TAVILY_KEY not in repr((hits, result, discovery.calls))


def test_extract_rejects_private_or_unlisted_urls_before_sending():
    def unused(*_):
        pytest.fail("unsafe discovery URL reached transport")

    with pytest.raises(ValueError, match="public domain"):
        TavilyDiscovery.from_environment(environ=ENV, allowed_domains=["localhost"], transport=unused)
    discovery = TavilyDiscovery.from_environment(environ=ENV, allowed_domains=["example.org"], transport=unused)
    for url in ("https://notexample.org/path", "https://sub.example.org/path", "https://[::1]/local", "file:///local",
                "https://example.org@other.net/path", "https://example.org\\other.net/path", "https://example.org:24/",
                "https://example.org/path?a=test%2Donly%2Dtavily%2Dcredential"):
        with pytest.raises(ProviderError, match="unsafe_or_unlisted_url"):
            discovery.extract(url)
    assert discovery.calls == ()
