import json
from types import SimpleNamespace

import pytest

import agent


@pytest.fixture(autouse=True)
def block_real_model_clients(monkeypatch):
    from google import genai

    def unexpected_client(*args, **kwargs):
        pytest.fail("The test attempted to create a real model client.")

    monkeypatch.setattr(genai, "Client", unexpected_client)


def action(name, case="calculator"):
    return json.dumps({"action": name, "case_id": case, "reason": "Check the evidence."})


def final():
    return json.dumps({
        "action": "final",
        "reason": "The check output informs the finding.",
        "finding": "See the observed check result.",
        "next_step": "Review the failing check.",
        "limitation": "Only the supplied checks ran.",
    })


@pytest.mark.parametrize("task", ["Tell me a joke", "Run this code: `print(2 + 2)`"])
def test_redirected_requests_do_not_run_tools(monkeypatch, task):
    def unexpected_tool(_):
        pytest.fail("A redirected request ran a classroom tool.")

    monkeypatch.setitem(agent.TOOLS, "inspect_case", unexpected_tool)
    monkeypatch.setitem(agent.TOOLS, "run_checks", unexpected_tool)
    contexts = []

    def model(context):
        contexts.append(context)
        return json.dumps({"action": "redirect", "reason": "Outside the investigation."})

    result = agent.investigate("calculator", task, model)
    assert result["kind"] == "redirect"
    assert result["case_id"] == "calculator"
    assert len(contexts) == 1
    assert contexts[0]["phase"] == "classify"


@pytest.mark.parametrize("response", [action("investigate"), final(), action("inspect_case", "average")])
def test_invalid_first_decision_does_not_run_tools(monkeypatch, response):
    def unexpected_tool(_):
        pytest.fail("An invalid first decision ran a tool.")

    monkeypatch.setitem(agent.TOOLS, "inspect_case", unexpected_tool)
    monkeypatch.setitem(agent.TOOLS, "run_checks", unexpected_tool)
    with pytest.raises(agent.InvestigationError):
        agent.investigate("calculator", "Explain", lambda _: response)


def test_request_length_boundary_is_enforced_before_model_call():
    responses = iter([action("inspect_case"), action("run_checks"), final()])
    result = agent.investigate("calculator", "x" * 500, lambda _: next(responses))
    assert len(result["task"]) == 500

    def unexpected_call(_):
        pytest.fail("A request over the limit reached the model.")

    with pytest.raises(agent.InvestigationError, match="500"):
        agent.investigate("calculator", "x" * 501, unexpected_call)


@pytest.mark.parametrize("case,status", [
    ("calculator", "not_passed"),
    ("task_counter", "passed"),
    ("average", "not_passed"),
])
def test_real_tools_return_observations_to_model(case, status):
    seen = []

    def model(context):
        seen.append(context)
        if len(seen) == 1:
            return action("inspect_case", case)
        if len(seen) == 2:
            assert context["observations"][0]["result"]["requirements"]
            return action("run_checks", case)
        assert context["observations"][1]["result"]["status"] == status
        assert context["observations"][1]["result"]["output"]
        return final()

    result = agent.investigate(case, "Explain this example", model)
    assert result["checks"]["status"] == status
    assert len(result["trace"]) == 2
    assert len(seen) == 3
    assert [context["phase"] for context in seen] == ["classify", "investigate", "investigate"]


@pytest.mark.parametrize("first,second", [("inspect_case", "run_checks"), ("run_checks", "inspect_case")])
def test_first_decision_selects_a_tool_and_normal_run_uses_three_calls(monkeypatch, first, second):
    monkeypatch.setitem(agent.TOOLS, "inspect_case", lambda _: {"requirements": ["A requirement"]})
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: {"status": "passed", "output": "Passed"})
    responses = iter([action(first), action(second), final()])
    contexts = []

    def model(context):
        contexts.append(context)
        return next(responses)

    result = agent.investigate("calculator", "Explain the example and tell me a joke.", model)
    assert len(contexts) == 3
    assert [step["action"] for step in result["trace"]] == [first, second]
    assert contexts[0]["phase"] == "classify"
    assert contexts[1]["observations"][0]["action"] == first


def test_tool_steps_are_reported_before_the_next_model_decision(monkeypatch):
    monkeypatch.setitem(agent.TOOLS, "inspect_case", lambda _: {"requirements": ["A requirement"]})
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: {"status": "passed", "output": "Passed"})
    steps = []

    def model(context):
        assert [step["action"] for step in steps] == [
            observation["action"] for observation in context["observations"]
        ]
        if len(steps) < 2:
            return action(("inspect_case", "run_checks")[len(steps)])
        return final()

    result = agent.investigate("calculator", "Explain", model, on_step=steps.append)
    assert steps == result["trace"]


def test_failed_check_is_reported_as_a_step_before_stopping(monkeypatch):
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: {"status": "timeout", "output": "Timed out"})
    steps = []
    with pytest.raises(agent.InvestigationError) as exc:
        agent.investigate(
            "calculator", "Explain", lambda _: action("run_checks"), on_step=steps.append
        )
    assert steps == exc.value.trace
    assert steps[0]["result"]["status"] == "timeout"


def test_early_final_is_rejected_and_model_calls_are_bounded():
    calls = []

    def model(context):
        calls.append(context)
        if len(calls) == 1:
            return action("inspect_case")
        return final()

    with pytest.raises(agent.InvestigationError, match="model-call limit"):
        agent.investigate("calculator", "Explain", model)
    assert len(calls) == 5
    assert "requires both" in calls[2]["feedback"]


def test_model_can_recover_from_early_final_and_choose_tool_order():
    responses = iter([action("run_checks"), final(), action("inspect_case"), final()])
    contexts = []

    def model(context):
        contexts.append(context)
        return next(responses)

    result = agent.investigate("calculator", "Explain the calculator tests and tell me a joke.", model)
    assert "requires both" in contexts[2]["feedback"]
    assert [step["action"] for step in result["trace"]] == ["run_checks", "inspect_case"]
    assert contexts[-1]["observations"][0]["result"]["status"] == "not_passed"


def test_model_and_tool_calls_are_bounded():
    calls = []

    def model(context):
        calls.append(context)
        return action("inspect_case")

    with pytest.raises(agent.InvestigationError, match="tool limit") as exc:
        agent.investigate("calculator", "Explain", model)
    assert len(calls) == 5
    assert len(exc.value.trace) == 4


@pytest.mark.parametrize("response", [None, "not JSON", "[]", action("run_checks", "average"), action("unknown")])
def test_invalid_actions_are_rejected(response):
    with pytest.raises(agent.InvestigationError):
        agent.investigate("calculator", "Explain", lambda _: response)


@pytest.mark.parametrize("status", ["timeout", "test_error"])
def test_infrastructure_failure_is_not_reported_as_a_program_defect(monkeypatch, status):
    result = {"case_id": "calculator", "status": status, "output": "Could not complete"}
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: result)
    with pytest.raises(agent.InvestigationError, match="cannot draw a test conclusion") as exc:
        agent.investigate("calculator", "Explain", lambda _: action("run_checks"))
    assert exc.value.trace[0]["result"] == result


def test_pytest_error_exit_is_not_a_test_failure(monkeypatch):
    result = {"case_id": "calculator", "status": "not_passed", "exit_code": 4, "output": "pytest error"}
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: result)
    with pytest.raises(agent.InvestigationError) as exc:
        agent.investigate("calculator", "Explain", lambda _: action("run_checks"))
    assert exc.value.trace[0]["result"]["status"] == "test_error"


def test_model_service_failure_preserves_previous_trace():
    calls = 0

    def model(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            return action("inspect_case")
        raise agent.InvestigationError("Service unavailable")

    with pytest.raises(agent.InvestigationError, match="Service unavailable") as exc:
        agent.investigate("calculator", "Explain", model)
    assert len(exc.value.trace) == 1


def test_incomplete_final_report_is_rejected():
    responses = iter([
        action("inspect_case"),
        action("run_checks"),
        json.dumps({"action": "final", "reason": "Checks completed", "finding": "A finding"}),
    ])
    with pytest.raises(agent.InvestigationError, match="incomplete report") as exc:
        agent.investigate("calculator", "Explain", lambda _: next(responses))
    assert len(exc.value.trace) == 2


def test_gemini_success_sends_context_and_returns_model_response(monkeypatch):
    from google import genai

    context = {"case_id": "calculator", "observations": [{"action": "inspect_case", "result": {"example": "evidence"}}]}
    response = action("run_checks")

    class FakeInteractions:
        def create(self, **kwargs):
            assert kwargs["model"] == "gemini-3.5-flash-lite"
            assert json.loads(kwargs["input"]) == context
            assert kwargs["response_format"]["mime_type"] == "application/json"
            return SimpleNamespace(output_text=response)

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(interactions=FakeInteractions()))
    _, ask = agent.gemini_model("test-key")
    assert ask(context) == response


@pytest.mark.parametrize("error_kind", ["interaction", "interaction_rate_limit", "genai"])
def test_gemini_rate_limit_is_reported_without_retry(monkeypatch, error_kind):
    import httpx
    from google import genai
    from google.genai import errors
    from google.genai._interactions.core.error import APIStatusError, RateLimitError

    calls = []

    class FakeInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            response = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
            if error_kind == "genai":
                raise errors.ClientError(429, {}, response)
            error_class = RateLimitError if error_kind == "interaction_rate_limit" else APIStatusError
            raise error_class("rate limit", response=response, body={})

    def create_client(**kwargs):
        assert kwargs["http_options"].retry_options.attempts == 0
        return SimpleNamespace(interactions=FakeInteractions())

    monkeypatch.setattr(genai, "Client", create_client)
    _, ask = agent.gemini_model("test-key")
    with pytest.raises(agent.InvestigationError, match="rate or quota limit \\(HTTP 429\\)") as exc:
        ask({})
    assert "try again" in str(exc.value)
    assert "Google AI Studio" in str(exc.value)
    assert "replay" in str(exc.value)
    assert exc.value.__cause__ is not None
    assert len(calls) == 1


def test_gemini_rate_limit_preserves_tool_trace(monkeypatch):
    import httpx
    from google import genai
    from google.genai._interactions.core.error import RateLimitError

    calls = []

    class FakeInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(output_text=action("inspect_case"))
            response = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
            raise RateLimitError("rate limit", response=response, body={})

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(interactions=FakeInteractions()))
    monkeypatch.setitem(agent.TOOLS, "inspect_case", lambda _: {"requirements": ["A requirement"]})
    _, ask = agent.gemini_model("test-key")
    with pytest.raises(agent.InvestigationError, match="HTTP 429") as exc:
        agent.investigate("calculator", "Explain", ask)
    assert len(calls) == 2
    assert [step["action"] for step in exc.value.trace] == ["inspect_case"]


def test_gemini_other_http_errors_are_reported(monkeypatch):
    import httpx
    from google import genai
    from google.genai._interactions.core.error import APIStatusError

    class FakeInteractions:
        def create(self, **kwargs):
            response = httpx.Response(503, request=httpx.Request("POST", "https://example.com"))
            raise APIStatusError("service error", response=response, body={})

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(interactions=FakeInteractions()))
    _, ask = agent.gemini_model("test-key")
    with pytest.raises(agent.InvestigationError, match="unavailable"):
        ask({})


def test_gemini_timeout_is_reported(monkeypatch):
    import httpx
    from google import genai
    from google.genai._interactions.core.error import APITimeoutError

    class FakeInteractions:
        def create(self, **kwargs):
            raise APITimeoutError(request=httpx.Request("POST", "https://example.com"))

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(interactions=FakeInteractions()))
    _, ask = agent.gemini_model("test-key")
    with pytest.raises(agent.InvestigationError, match="timed out"):
        ask({})


def test_gemini_sdk_unavailability_is_reported_without_retries(monkeypatch):
    import httpx
    from google import genai
    from google.genai._interactions.core.error import APIConnectionError

    class FakeInteractions:
        def create(self, **kwargs):
            assert kwargs["model"] == "gemini-3.5-flash-lite"
            assert kwargs["automatic_continuation"] is False
            raise APIConnectionError(message="connection failed", request=httpx.Request("GET", "https://example.com"))

    class FakeClient:
        interactions = FakeInteractions()

    def create_client(**kwargs):
        assert kwargs["http_options"].retry_options.attempts == 0
        return FakeClient()

    monkeypatch.setattr(genai, "Client", create_client)
    _, ask = agent.gemini_model("test-key")
    with pytest.raises(agent.InvestigationError, match="unavailable"):
        ask({})
