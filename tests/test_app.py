import json
import shutil
import time
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent
import mock_model as mock_model_module


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolate_model_configuration(monkeypatch):
    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("PATCHPAL_DEBUG", raising=False)
    monkeypatch.delenv("PATCHPAL_MOCK", raising=False)

    def unexpected_model_call(_):
        pytest.fail("The UI test attempted to create a real model client.")

    monkeypatch.setattr(agent, "gemini_model", unexpected_model_call)


def fake_model():
    def ask(context):
        case = context["case_id"]
        count = len(context["observations"])
        if count < 2:
            return json.dumps({
                "action": ("inspect_case", "run_checks")[count],
                "case_id": case,
                "reason": "Look at the evidence.",
            })
        return json.dumps({
            "action": "final",
            "reason": "The checks are complete.",
            "finding": "See the check output.",
            "next_step": "Review the evidence.",
            "limitation": "Only supplied checks were run.",
        })

    return ask


class FakeClient:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()


def assert_report_layout(app, mock=False, tab_name="Live"):
    tab = next(item for item in app.tabs if item.label == tab_name)
    expanders = tab.get("expander")
    assert [item.label for item in expanders] == ["Activity", "Results", "Response"]
    assert [item.proto.expanded for item in expanders] == [False, False, True]
    assert len(expanders[0].get("json")) == 2
    assert expanders[1].get("text")
    assert any("Finding:" in item.value for item in expanders[2].get("markdown"))
    page = list(tab)
    title = "Start an investigation" if tab_name == "Live" else "Replay a saved run"
    heading = next(item for item in tab.subheader if item.value == title)
    assert page.index(heading) < page.index(expanders[0]) < page.index(expanders[1]) < page.index(expanders[2])
    if tab_name == "Live":
        example = next(widget for widget in tab.selectbox if widget.label == "Choose a classroom example")
        assert example.disabled == mock
        assert tab.text_area[0].disabled == mock
        assert not next(button for button in tab.button if button.label == "Run my buddy").disabled
    else:
        assert tab.text_input[0].disabled
        assert tab.text_area[0].disabled


def test_mock_investigation_uses_real_tools_without_gemini(monkeypatch):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "unused-test-key")
    pauses = []
    monkeypatch.setattr(mock_model_module, "sleep", pauses.append)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    press(app, "Run my buddy")
    assert not app.exception
    mode, result = app.session_state["display"]
    assert mode == "mock"
    assert result["checks"]["status"] == "not_passed"
    assert result["inspection"]["requirements"]
    assert result["model"].startswith("Mock")
    assert any("no requests are sent to Gemini" in item.value for item in app.info)
    assert any(item.value == ":green-badge[Status: Completed]" for item in app.markdown)
    assert not app.get("download_button")
    assert_report_layout(app, mock=True)
    assert pauses == [1, 1, 1]

    press(app, "Run my buddy")
    assert app.session_state["display"][0] == "mock"
    assert len(pauses) == 6


@pytest.mark.parametrize("scenario,message,trace_count,call_count", [
    ("Redirect", None, 0, 1),
    ("Service unavailable or timeout", "unavailable", 0, 1),
])
def test_mock_scenarios_show_expected_states(monkeypatch, scenario, message, trace_count, call_count):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    pauses = []
    monkeypatch.setattr(mock_model_module, "sleep", pauses.append)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    app.selectbox[0].select(scenario).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert len(pauses) == call_count
    if message is None:
        assert app.session_state["display"][1]["kind"] == "redirect"
        assert any("No tools were run" in item.value for item in app.info)
    else:
        assert message in app.error[0].value
        assert len(app.session_state["error"][1]) == trace_count
        assert any(item.value == ":red-badge[Status: Failed]" for item in app.markdown)
    assert "last_live_attempt" not in app.session_state


@pytest.mark.parametrize("scenario,task", [
    ("Completed investigation", "Investigate this program and explain the most important result to a beginner."),
    ("Redirect", "Tell me a joke"),
    ("Identical request", "Investigate this program and explain the most important result to a beginner."),
    ("Service unavailable or timeout", "Investigate this program and explain the most important result to a beginner."),
])
def test_mock_scenario_sets_read_only_inputs(monkeypatch, scenario, task):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    monkeypatch.setattr(mock_model_module, "sleep", lambda _: None)
    calls = []
    investigate = agent.investigate

    def record_investigation(case, request, model, on_step=None):
        calls.append((case, request))
        return investigate(case, request, model, on_step=on_step)

    monkeypatch.setattr(agent, "investigate", record_investigation)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert [widget.label for widget in app.tabs[0].selectbox] == ["Mock scenario", "Choose a classroom example"]
    app.selectbox[0].select(scenario).run()
    assert not app.selectbox[0].disabled
    assert app.selectbox[1].disabled
    assert app.selectbox[1].value == "calculator"
    assert app.text_area[0].disabled
    assert app.text_area[0].value == task
    press(app, "Run my buddy")
    assert not app.exception
    assert calls == ([] if scenario == "Identical request" else [("calculator", task)])
    assert not app.selectbox[0].disabled
    assert app.selectbox[1].disabled
    assert app.text_area[0].disabled
    assert app.text_area[0].value == task


def test_mock_scenario_reads_edited_json(monkeypatch, tmp_path):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    monkeypatch.setattr(mock_model_module, "sleep", lambda _: None)
    shutil.copytree(ROOT / "mock_runs", tmp_path / "mock_runs")
    monkeypatch.setattr(mock_model_module, "MOCK_DIR", tmp_path / "mock_runs")
    path = tmp_path / "mock_runs" / "completed.json"
    scenario = json.loads(path.read_text(encoding="utf-8"))
    scenario["case_id"] = "task_counter"
    scenario["task"] = "Explain this edited scenario."
    scenario["reports"]["passed"]["finding"] = "Edited simulated finding."
    path.write_text(json.dumps(scenario), encoding="utf-8")
    (tmp_path / "mock_runs" / "extra.json").write_text("{}", encoding="utf-8")

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert len(app.tabs[0].selectbox[0].options) == 4
    assert app.tabs[0].selectbox[1].value == "task_counter"
    assert app.tabs[0].text_area[0].value == "Explain this edited scenario."
    press(app, "Run my buddy")
    assert not app.exception
    assert app.session_state["display"][1]["report"]["finding"] == "Edited simulated finding."


@pytest.mark.parametrize("problem", ["missing", "invalid_json", "invalid_cached_result"])
def test_mock_scenario_errors_are_explicit_and_do_not_affect_live_mode(monkeypatch, tmp_path, problem):
    folder = tmp_path / "mock_runs"
    shutil.copytree(ROOT / "mock_runs", folder)
    monkeypatch.setattr(mock_model_module, "MOCK_DIR", folder)
    if problem == "missing":
        (folder / "completed.json").unlink()
    elif problem == "invalid_json":
        (folder / "completed.json").write_text("not json", encoding="utf-8")
    else:
        path = folder / "identical_request.json"
        scenario = json.loads(path.read_text(encoding="utf-8"))
        scenario["result"]["simulated_evidence"] = False
        path.write_text(json.dumps(scenario), encoding="utf-8")

    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert app.error
    assert "Mock scenario" in app.error[0].value
    monkeypatch.delenv("PATCHPAL_MOCK")
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert not app.error
    assert app.tabs[0].button[0].label == "Run my buddy"


def test_identical_request_scenario_shows_simulated_cached_result_without_tools(monkeypatch):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")

    def unexpected_call(*args, **kwargs):
        pytest.fail("A simulated cached result made a model or tool call.")

    monkeypatch.setattr(mock_model_module, "sleep", unexpected_call)
    monkeypatch.setitem(agent.TOOLS, "inspect_case", unexpected_call)
    monkeypatch.setitem(agent.TOOLS, "run_checks", unexpected_call)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert "Rate limit (429)" not in app.selectbox[0].options
    app.selectbox[0].select("Identical request").run()
    press(app, "Run my buddy")
    assert not app.exception
    mode, result = app.session_state["display"]
    assert mode == "mock_cached"
    assert result["simulated_evidence"]
    assert any("Simulated cached result" in item.value for item in app.info)
    assert any(item.value == ":violet-badge[Status: Cached result]" for item in app.markdown)
    assert any("Simulated requirements and results" in item.value for item in app.caption)
    assert not app.get("download_button")
    assert_report_layout(app, mock=True)


def test_mock_replay_shows_replay_inputs_separately(monkeypatch, tmp_path):
    monkeypatch.setenv("PATCHPAL_MOCK", "1")
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    saved = agent.investigate("task_counter", "Replay request", fake_model())
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    (folder / "example.json").write_text(json.dumps(saved), encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=15).run()
    app.tabs[0].selectbox[0].select("Redirect").run()
    app.tabs[1].selectbox[0].select("example.json").run()
    press(app, "Replay a saved run")
    assert not app.exception
    assert app.tabs[0].selectbox[0].value == "Redirect"
    assert app.tabs[0].selectbox[1].value == "calculator"
    assert app.tabs[0].text_area[0].value == "Tell me a joke"
    assert app.tabs[1].text_input[0].value == "Task counter"
    assert app.tabs[1].text_area[0].value == "Replay request"
    assert_report_layout(app, tab_name="Replay")


def test_case_change_cache_and_reset(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("PATCHPAL_DEBUG", "1")
    monkeypatch.setattr(agent, "gemini_model", lambda _: (FakeClient(), fake_model()))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert app.session_state["display"][1]["case_id"] == "calculator"
    assert app.session_state["display"][1]["checks"]["status"] == "not_passed"
    assert_report_layout(app)

    press(app, "Run my buddy")
    assert app.session_state["display"][0] == "cached"
    assert_report_layout(app)

    app.selectbox[0].select("task_counter").run()
    press(app, "Run my buddy")
    assert not app.exception
    assert app.session_state["display"][1]["case_id"] == "task_counter"
    assert app.session_state["display"][1]["checks"]["status"] == "passed"

    app.text_area[0].set_value("Suggest one more test.").run()
    press(app, "Run my buddy")
    assert not app.exception
    assert app.session_state["display"][1]["task"] == "Suggest one more test."
    assert app.session_state["display"][1]["checks"]["status"] == "passed"

    press(app, "Reset")
    assert not app.exception
    assert "display" not in app.session_state
    assert app.selectbox[0].value == "calculator"


def test_live_trace_renders_each_result_before_the_next_model_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    inspection = {"requirements": ["A requirement"]}
    checks = {"status": "passed", "output": "Passed"}
    monkeypatch.setitem(agent.TOOLS, "inspect_case", lambda _: inspection)
    monkeypatch.setitem(agent.TOOLS, "run_checks", lambda _: checks)
    rendered = []
    original_json = st.json

    def record_json(result, **kwargs):
        rendered.append(result)
        return original_json(result, **kwargs)

    monkeypatch.setattr(st, "json", record_json)
    ask = fake_model()

    def model(context):
        if context["observations"]:
            assert rendered[-1] == context["observations"][-1]["result"]
        return ask(context)

    monkeypatch.setattr(agent, "gemini_model", lambda _: (FakeClient(), model))
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert_report_layout(app)
    assert not app.get("status")


def test_inputs_are_disabled_during_the_model_call(monkeypatch):
    from streamlit.delta_generator import DeltaGenerator

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}
    original_selectbox = st.selectbox
    original_text_area = st.text_area
    original_button = DeltaGenerator.button

    def selectbox(label, *args, **kwargs):
        seen[label] = kwargs.get("disabled", False)
        return original_selectbox(label, *args, **kwargs)

    def text_area(label, *args, **kwargs):
        seen[label] = kwargs.get("disabled", False)
        return original_text_area(label, *args, **kwargs)

    def button(self, label, *args, **kwargs):
        seen[label] = kwargs.get("disabled", False)
        return original_button(self, label, *args, **kwargs)

    monkeypatch.setattr(st, "selectbox", selectbox)
    monkeypatch.setattr(st, "text_area", text_area)
    monkeypatch.setattr(DeltaGenerator, "button", button)
    ask = fake_model()

    def model(context):
        assert seen["Choose a classroom example"]
        assert seen["What would you like PatchPal to investigate?"]
        assert seen["Run my buddy"]
        assert seen["Reset"]
        return ask(context)

    monkeypatch.setattr(agent, "gemini_model", lambda _: (FakeClient(), model))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert_report_layout(app)


def test_request_remains_plain_text_after_redirect(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        agent, "gemini_model",
        lambda _: (FakeClient(), lambda context: json.dumps({"action": "redirect", "reason": "Out of scope."})),
    )
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.text_area[0].set_value("<script>alert(1)</script>").run()
    press(app, "Run my buddy")
    assert not app.exception
    assert app.text_area[0].value == "<script>alert(1)</script>"
    assert not app.text_area[0].disabled


def test_missing_service_and_saved_replay(monkeypatch, tmp_path):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    app = AppTest.from_file(str(tmp_path / "app.py")).run()
    assert [tab.label for tab in app.tabs] == ["Live", "Replay"]
    press(app, "Run my buddy")
    assert "not configured" in app.tabs[0].error[0].value
    assert any("No saved runs" in item.value for item in app.tabs[1].info)

    saved = agent.investigate("task_counter", "Example request", fake_model())
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    (folder / "example.json").write_text(json.dumps(saved), encoding="utf-8")
    app.session_state["last_live_attempt"] = time.monotonic()
    app.run()
    app.tabs[1].selectbox[0].select("example.json").run()
    press(app, "Replay a saved run")
    assert not app.exception
    assert app.tabs[1].text_input[0].value == "Task counter"
    assert app.tabs[1].text_area[0].value == "Example request"
    assert app.tabs[0].selectbox[0].value == "calculator"
    assert "not configured" in app.tabs[0].error[0].value
    assert any("not a fresh run" in item.value for item in app.tabs[1].info)
    assert not any("Status: Saved replay" in item.value for item in app.tabs[1].markdown)
    assert_report_layout(app, tab_name="Replay")

    saved["task"] = 123
    (folder / "example.json").write_text(json.dumps(saved), encoding="utf-8")
    app.run()
    assert not app.exception
    assert "could not be read" in app.tabs[1].error[0].value
    assert app.tabs[1].button[0].disabled
    assert not app.tabs[1].get("expander")


def test_multiple_replays_use_display_name_and_filename_fallback(monkeypatch, tmp_path):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    first = agent.investigate("calculator", "First request", fake_model())
    second = agent.investigate("task_counter", "Second request", fake_model())
    first["display_name"] = "Calculator example"
    (folder / "first.json").write_text(json.dumps(first), encoding="utf-8")
    (folder / "second.json").write_text(json.dumps(second), encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=15).run()
    assert app.tabs[1].selectbox[0].options == ["Calculator example", "second.json"]
    assert app.tabs[1].button[0].disabled
    app.tabs[1].selectbox[0].select("first.json").run()
    assert app.tabs[1].text_input[0].value == "Calculator"
    assert app.tabs[1].text_area[0].value == "First request"
    press(app, "Replay a saved run")
    assert_report_layout(app, tab_name="Replay")
    app.tabs[1].selectbox[0].select("second.json").run()
    assert not app.tabs[1].get("expander")
    assert app.tabs[1].text_input[0].value == "Task counter"
    assert app.tabs[1].text_area[0].value == "Second request"
    press(app, "Replay a saved run")
    assert not app.exception
    assert_report_layout(app, tab_name="Replay")
    second["task"] = "Updated request"
    (folder / "second.json").write_text(json.dumps(second), encoding="utf-8")
    app.run()
    assert app.tabs[1].text_area[0].value == "Updated request"
    assert not app.tabs[1].get("expander")
    press(app, "Replay a saved run")
    assert_report_layout(app, tab_name="Replay")


@pytest.mark.parametrize("contents", ["not json", '{"case_id": []}', '{"display_name": 123}'])
def test_invalid_replay_is_reported_without_showing_results(tmp_path, contents):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    (folder / "broken.json").write_text(contents, encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py")).run()
    assert app.tabs[1].selectbox[0].options == ["broken.json (invalid)"]
    app.tabs[1].selectbox[0].select("broken.json").run()
    assert not app.exception
    assert "could not be read" in app.tabs[1].error[0].value
    assert app.tabs[1].button[0].disabled
    assert not app.tabs[1].get("expander")


@pytest.mark.parametrize("problem", ["display_name", "status", "case_mismatch"])
def test_invalid_replay_details_are_reported(tmp_path, problem):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    saved = agent.investigate("calculator", "Example", fake_model())
    if problem == "display_name":
        saved["display_name"] = 123
    elif problem == "status":
        saved["checks"]["status"] = "unexpected"
    else:
        saved["checks"]["case_id"] = "average"
    (folder / "broken.json").write_text(json.dumps(saved), encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=15).run()
    app.tabs[1].selectbox[0].select("broken.json").run()
    assert not app.exception
    assert "could not be read" in app.tabs[1].error[0].value
    assert app.tabs[1].button[0].disabled


def test_duplicate_replay_names_include_filenames(tmp_path):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    folder = tmp_path / "saved_runs"
    folder.mkdir()
    saved = agent.investigate("calculator", "Example", fake_model())
    saved["display_name"] = "Example"
    (folder / "first.json").write_text(json.dumps(saved), encoding="utf-8")
    (folder / "second.json").write_text(json.dumps(saved), encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=15).run()
    assert app.tabs[1].selectbox[0].options == ["Example (first.json)", "Example (second.json)"]


def test_model_service_failure_is_shown_without_a_live_result(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = FakeClient()

    def unavailable(_):
        raise agent.InvestigationError("The model service is unavailable.")

    monkeypatch.setattr(agent, "gemini_model", lambda _: (client, unavailable))
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert "unavailable" in app.error[0].value
    assert "display" not in app.session_state
    assert client.closed
    assert not app.selectbox[0].disabled
    assert not app.text_area[0].disabled
    assert not next(button for button in app.button if button.label == "Run my buddy").disabled


def test_failure_after_a_tool_keeps_a_collapsed_trace(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    responses = iter([
        json.dumps({"action": "inspect_case", "case_id": "calculator", "reason": "Inspect the example."}),
    ])

    def model(_):
        try:
            return next(responses)
        except StopIteration:
            raise agent.InvestigationError("The model service is unavailable.")

    monkeypatch.setattr(agent, "gemini_model", lambda _: (FakeClient(), model))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert "unavailable" in app.error[0].value
    trace = app.get("expander")
    assert len(trace) == 1
    assert trace[0].label == "Activity"
    assert not trace[0].proto.expanded
    assert len(trace[0].get("json")) == 1


@pytest.mark.parametrize("task", ["Tell me a joke", "Run this code: `print(2 + 2)`"])
def test_out_of_scope_request_shows_redirect_without_tools(monkeypatch, task):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = FakeClient()
    calls = []

    def redirect(context):
        calls.append(context)
        return json.dumps({"action": "redirect", "reason": "Outside the investigation."})

    monkeypatch.setattr(agent, "gemini_model", lambda _: (client, redirect))

    def unexpected_tool(*args, **kwargs):
        pytest.fail("A redirected request ran a classroom tool.")

    monkeypatch.setitem(agent.TOOLS, "inspect_case", unexpected_tool)
    monkeypatch.setitem(agent.TOOLS, "run_checks", unexpected_tool)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.text_area[0].set_value(task).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert any("no tools were run" in item.value.lower() for item in app.info)
    assert not app.success
    assert client.closed
    press(app, "Run my buddy")
    assert len(calls) == 1
    assert any("no tools were run" in item.value.lower() for item in app.info)
    assert not app.success


def test_long_and_empty_requests_are_rejected_before_model_access(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.text_area[0].set_value("x" * 501).run()
    press(app, "Run my buddy")
    assert "500" in app.error[0].value
    assert "last_live_attempt" not in app.session_state
    app.text_area[0].set_value("   ").run()
    press(app, "Run my buddy")
    assert "enter a task" in app.error[0].value
    assert "last_live_attempt" not in app.session_state


def test_cooldown_survives_reset_and_allows_cached_runs(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def create_client(_):
        calls.append(True)
        return FakeClient(), fake_model()

    monkeypatch.setattr(agent, "gemini_model", create_client)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert len(calls) == 1
    app.session_state["last_live_attempt"] = time.monotonic()

    press(app, "Run my buddy")
    assert app.session_state["display"][0] == "cached"
    assert len(calls) == 1
    app.selectbox[0].select("task_counter").run()
    press(app, "Run my buddy")
    assert "wait" in app.error[0].value.lower()
    assert len(calls) == 1

    press(app, "Reset")
    press(app, "Run my buddy")
    assert "wait" in app.error[0].value.lower()
    assert len(calls) == 1
    app.session_state["last_live_attempt"] = time.monotonic() - 61
    press(app, "Run my buddy")
    assert not app.exception
    assert len(calls) == 2
    assert app.session_state["display"][0] == "live"


def test_debug_bypasses_cooldown_but_not_input_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("PATCHPAL_DEBUG", "1")
    calls = []

    def create_client(_):
        calls.append(True)
        return FakeClient(), fake_model()

    monkeypatch.setattr(agent, "gemini_model", create_client)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    app.session_state["last_live_attempt"] = time.monotonic()
    press(app, "Run my buddy")
    assert not app.exception
    assert len(calls) == 1
    app.text_area[0].set_value("x" * 501).run()
    press(app, "Run my buddy")
    assert "500" in app.error[0].value
    assert len(calls) == 1


@pytest.mark.parametrize("value", ["0", "true"])
def test_only_explicit_debug_value_bypasses_cooldown(monkeypatch, value):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("PATCHPAL_DEBUG", value)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.session_state["last_live_attempt"] = time.monotonic()
    press(app, "Run my buddy")
    assert "wait" in app.error[0].value.lower()


def test_service_failure_still_starts_cooldown(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def create_client(_):
        calls.append(True)

        def unavailable(_):
            raise agent.InvestigationError("The model service is unavailable.")

        return FakeClient(), unavailable

    monkeypatch.setattr(agent, "gemini_model", create_client)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    press(app, "Run my buddy")
    assert not app.exception
    assert "unavailable" in app.error[0].value
    app.session_state["last_live_attempt"] = time.monotonic()
    press(app, "Run my buddy")
    assert "wait" in app.error[0].value.lower()
    assert len(calls) == 1
