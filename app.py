import json
import math
import os
from pathlib import Path
import time
from typing import Literal

import streamlit as st

from agent import MAX_TASK_LENGTH, InvestigationError, gemini_model, investigate, validate_task
from mock_model import load_mock_scenarios, mock_model

ROOT = Path(__file__).resolve().parent
REPLAY_DIR = ROOT / "saved_runs"
MOCK_MODE = os.environ.get("PATCHPAL_MOCK") == "1"
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."
COOLDOWN_SECONDS = 60
CASES = {
    "calculator": "Calculator",
    "task_counter": "Task counter",
    "average": "Average",
}
STATUS_COLORS: dict[str, Literal["blue", "green", "violet", "orange", "red"]] = {
    "In progress": "blue",
    "Completed": "green",
    "Cached result": "violet",
    "Redirected": "orange",
    "Failed": "red",
}

st.set_page_config(page_title="PatchPal", page_icon="🔎")
st.markdown(
    """
    <style>
    .stApp { background: #fffaf4; }
    [data-testid="stHeader"] { background: #fffaf4; }
    [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 2rem; }
    h1, h2, h3 { color: #58372c; }
    .patchpal-hero {
        background: #f9e8d9;
        border: 1px solid #efd6c4;
        border-radius: 18px;
        padding: 1.65rem 1.8rem;
        margin-bottom: 0.75rem;
    }
    .patchpal-eyebrow {
        color: #963c29;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }
    .patchpal-hero h1 { color: #58372c; margin: 0.25rem 0 0.4rem; padding: 0; }
    .patchpal-hero p { color: #59473c; margin: 0; line-height: 1.6; }
    [data-testid="stExpander"] > details > summary [data-testid="stMarkdownContainer"] p {
        color: #58372c;
        font-size: 1.15rem;
        font-weight: 700;
    }
    [data-testid="stCaptionContainer"] { opacity: 0.85; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #fffdf9;
        border-radius: 16px;
    }
    div.stButton > button { border-radius: 9px; font-weight: 600; }
    div.stButton > button[kind="primary"] {
        background: #a9432e;
        border-color: #a9432e;
        color: #ffffff;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #873421;
        border-color: #873421;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def clear_display():
    st.session_state.pop("display", None)
    st.session_state.pop("error", None)
    st.session_state.pop("run_status", None)


def reset():
    for key in ("display", "error", "cache", "case", "task", "scenario", "run_status"):
        st.session_state.pop(key, None)


def show_trace_steps(trace, conclusion=None, in_progress=False):
    if not trace:
        st.write("Waiting for the first tool result..." if in_progress else "No tools were run.")
        return
    for index, step in enumerate(trace):
        st.markdown(f"**{index + 1}. {step['action']}**")
        st.write("Why:", step["reason"])
        st.write("Tool result:")
        st.json(step["result"], expanded=False)
        if index + 1 < len(trace):
            st.write("Next:", trace[index + 1]["action"])
        elif conclusion:
            st.write("Next: final report.", conclusion)
        elif in_progress:
            st.write("Next: waiting for PatchPal's decision.")
        else:
            st.write("Next: investigation stopped before a report.")


def show_trace(trace, conclusion=None):
    with st.expander("Activity"):
        show_trace_steps(trace, conclusion)


def show_run(run):
    show_trace(run["trace"], run["conclusion_reason"])
    with st.expander("Results"):
        if run.get("simulated_evidence"):
            st.caption("Simulated requirements and results; no checks were run.")
        else:
            st.caption("The requirements and actual results from the supplied checks.")
        st.write("**Requirements**")
        for requirement in run["inspection"]["requirements"]:
            st.write(f"- {requirement}")
        checks = run["checks"]
        labels = {
            "passed": "The supplied checks passed.",
            "not_passed": "One or more supplied checks failed.",
            "test_error": "The test run encountered an error; this does not confirm a program defect.",
            "timeout": "The test run timed out; its result is unknown.",
        }
        st.write("**Test status:**", labels.get(checks["status"], "Unknown test status."))
        if "command" in checks:
            st.code(checks["command"], language="text")
        st.text(checks["output"])
    with st.expander("Response", expanded=True):
        st.caption(f"Model: {run['model']}")
        if run.get("simulated_evidence"):
            st.caption("A simulated interpretation for visual debugging.")
        else:
            st.caption("An interpretation and suggestions based on the observed evidence.")
        st.write("**Finding:**", run["report"]["finding"])
        st.write("**Suggested next step:**", run["report"]["next_step"])
        st.write("**Limitation:**", run["report"]["limitation"])


st.markdown(
    """
    <div class="patchpal-hero">
        <div class="patchpal-eyebrow">Your friendly code companion</div>
        <h1>PatchPal</h1>
        <p>PatchPal is a friendly Bug Detective that helps beginners investigate a small Python program.
        It reads the example and its requirements, runs the supplied checks, and explains the evidence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
if MOCK_MODE:
    st.info("Mock debug mode: model responses are simulated; no requests are sent to Gemini.")

def validate_replay(run):
    if not isinstance(run, dict) or not isinstance(run.get("case_id"), str) or run["case_id"] not in CASES:
        raise ValueError("The saved run has an invalid example.")
    if any(not isinstance(run.get(key), str) for key in ("task", "model", "conclusion_reason")):
        raise ValueError("The saved run is missing its request or report details.")
    if "display_name" in run and (not isinstance(run["display_name"], str) or not run["display_name"].strip()):
        raise ValueError("The display_name must be a nonempty string.")
    trace = run.get("trace")
    if not isinstance(trace, list) or any(
        not isinstance(step, dict) or not isinstance(step.get("action"), str)
        or not isinstance(step.get("reason"), str) or not isinstance(step.get("result"), dict)
        for step in trace
    ):
        raise ValueError("The saved activity trace is invalid.")
    inspection = run.get("inspection")
    if not isinstance(inspection, dict) or not isinstance(inspection.get("requirements"), list) or any(
        not isinstance(requirement, str) for requirement in inspection["requirements"]
    ):
        raise ValueError("The saved requirements are invalid.")
    checks = run.get("checks")
    if (
        not isinstance(checks, dict) or not isinstance(checks.get("status"), str)
        or not isinstance(checks.get("output"), str)
        or ("command" in checks and not isinstance(checks["command"], str))
    ):
        raise ValueError("The saved check results are invalid.")
    if checks["status"] not in ("passed", "not_passed", "test_error", "timeout"):
        raise ValueError("The saved check status is invalid.")
    if any(
        result.get("case_id", run["case_id"]) != run["case_id"]
        for result in (inspection, checks, *(step["result"] for step in trace))
    ):
        raise ValueError("The saved evidence does not match the selected example.")
    report = run.get("report")
    if not isinstance(report, dict) or any(
        not isinstance(report.get(key), str) for key in ("finding", "next_step", "limitation")
    ):
        raise ValueError("The saved response is invalid.")


def saved_runs():
    try:
        paths = sorted(
            (path for path in REPLAY_DIR.iterdir() if path.suffix.lower() == ".json"),
            key=lambda path: path.name.casefold(),
        )
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise InvestigationError("The saved runs folder could not be read.") from exc

    runs = {}
    for path in paths:
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("The saved run must be a regular file in the saved runs folder.")
            run = json.loads(path.read_text(encoding="utf-8"))
            validate_replay(run)
        except OSError:
            runs[path.name] = (f"{path.name} (invalid)", None, "The file could not be read.")
        except ValueError as exc:
            runs[path.name] = (f"{path.name} (invalid)", None, str(exc))
        else:
            runs[path.name] = (run.get("display_name", path.name), run, None)
    return runs


if MOCK_MODE:
    try:
        scenarios = load_mock_scenarios()
        for scenario in scenarios.values():
            if scenario["case_id"] not in CASES:
                raise InvestigationError(f"Mock scenario {scenario['name']} has an invalid example.")
            validate_task(scenario["task"])
            if scenario["kind"] == "cached":
                result = scenario["result"]
                try:
                    validate_replay(result)
                except ValueError as exc:
                    raise InvestigationError(f"Mock scenario {scenario['name']} has an invalid cached result: {exc}") from exc
                if (result["case_id"] != scenario["case_id"] or result["task"] != scenario["task"]
                        or result.get("simulated_evidence") is not True):
                    raise InvestigationError(f"Mock scenario {scenario['name']} has inconsistent cached evidence.")
    except InvestigationError as exc:
        st.error(str(exc))
        st.stop()


def update_control(name, widget_key):
    st.session_state[name] = st.session_state[widget_key]
    clear_display()


def show_controls(generation, disabled=False):
    case_key = f"case_widget_{generation}"
    task_key = f"task_widget_{generation}"
    scenario_key = f"scenario_widget_{generation}"
    if MOCK_MODE:
        scenario_name = st.session_state.get("scenario")
        if scenario_name not in scenarios:
            scenario_name = next(iter(scenarios))
            st.session_state["scenario"] = scenario_name
        scenario = scenarios[scenario_name]
        st.session_state[scenario_key] = scenario_name
        st.session_state["case"] = scenario["case_id"]
        st.session_state["task"] = scenario["task"]
    st.session_state[case_key] = st.session_state.setdefault("case", "calculator")
    st.session_state[task_key] = st.session_state.setdefault("task", DEFAULT_TASK)

    with controls_area.container(border=True):
        st.subheader("Start a new PatchPal run")
        if MOCK_MODE:
            st.caption("Choose a mock scenario; its example and request are fixed.")
            st.selectbox(
                "Mock scenario", list(scenarios), key=scenario_key, disabled=disabled,
                on_change=update_control, args=("scenario", scenario_key),
            )
        else:
            st.caption("Pick an example, then tell PatchPal what you would like to explore.")
        st.selectbox(
            "Choose a classroom example", list(CASES), format_func=CASES.get,
            key=case_key, disabled=disabled or MOCK_MODE, on_change=update_control, args=("case", case_key),
        )
        st.text_area(
            "What would you like PatchPal to investigate?", key=task_key, disabled=disabled or MOCK_MODE,
            on_change=update_control, args=("task", task_key),
        )
        if MOCK_MODE:
            st.caption(f"Use at most {MAX_TASK_LENGTH} characters. Classroom tools run locally.")
        else:
            st.caption(f"Use at most {MAX_TASK_LENGTH} characters. Enter only nonconfidential requests; the request and classroom examples are sent to Gemini.")
        if "run_status" in st.session_state:
            status = st.session_state["run_status"]
            st.badge(f"Status: {status}", color=STATUS_COLORS[status])
        run_col, reset_col = st.columns(2)
        run_clicked = run_col.button(
            "Run PatchPal", key=f"run_{generation}", type="primary", width="stretch", disabled=disabled,
        )
        reset_col.button(
            "Reset", key=f"reset_{generation}", on_click=reset, width="stretch", disabled=disabled,
        )
    return run_clicked


def update_replay_selection(widget_key):
    st.session_state["replay_file"] = st.session_state[widget_key]
    st.session_state.pop("replay_display", None)


def show_replay_controls(generation, disabled=False):
    with replay_area.container(border=True):
        st.subheader("Replay a saved PatchPal run")
        st.caption("Choose an earlier run. Replays do not call the model or run tests.")
        try:
            runs = saved_runs()
        except InvestigationError as exc:
            st.session_state.pop("replay_display", None)
            st.error(str(exc))
            return
        if not runs:
            st.session_state.pop("replay_display", None)
            st.session_state.pop("replay_file", None)
            st.info("No saved runs are available. Add reviewed live runs to the saved_runs folder.")
            return
        widget_key = f"replay_file_widget_{generation}"
        selected = st.session_state.get("replay_file")
        if selected not in runs:
            selected = None
            st.session_state["replay_file"] = None
            st.session_state.pop("replay_display", None)
        st.session_state[widget_key] = selected
        selected = st.selectbox(
            "Saved run", list(runs), index=None, key=widget_key,
            format_func=lambda filename: (
                f"{runs[filename][0]} ({filename})"
                if sum(entry[0] == runs[filename][0] for entry in runs.values()) > 1
                else runs[filename][0]
            ),
            disabled=disabled,
            on_change=update_replay_selection, args=(widget_key,),
            placeholder="Select a saved run",
        )
        run = runs[selected][1] if selected is not None else None
        replay = st.session_state.get("replay_display")
        if replay is not None and replay != (selected, run):
            st.session_state.pop("replay_display", None)
        if selected is not None and run is None:
            st.session_state.pop("replay_display", None)
            st.error(f"The saved run could not be read: {runs[selected][2]}")
        case_key = f"replay_case_{generation}"
        task_key = f"replay_task_{generation}"
        st.session_state[case_key] = CASES[run["case_id"]] if run is not None else ""
        st.session_state[task_key] = run["task"] if run is not None else ""
        st.text_input(
            "Saved example", key=case_key, disabled=True,
        )
        st.text_area(
            "Saved request", key=task_key, disabled=True,
        )
        if st.button(
            "Replay", key=f"replay_{generation}", type="primary", disabled=disabled or run is None,
        ):
            st.session_state["replay_display"] = (selected, run)


def show_replay_result():
    with replay_result_area.container():
        replay = st.session_state.get("replay_display")
        if replay is not None:
            st.info("Saved replay: this is an earlier investigation, not a fresh run.")
            show_run(replay[1])


live_tab, replay_tab = st.tabs(["Live", "Replay"])
with live_tab:
    controls_area = st.empty()
    result_area = st.empty()
with replay_tab:
    replay_area = st.empty()
    replay_result_area = st.empty()
generation = st.session_state.setdefault("control_generation", 0)
run_clicked = show_controls(generation)
show_replay_controls(generation)

if run_clicked:
    clear_display()
    case = st.session_state["case"]
    task = st.session_state["task"]
    cache = st.session_state.setdefault("cache", {})
    cache_key = (case, task)
    st.session_state["run_status"] = "In progress"
    show_controls("running", disabled=True)
    show_replay_controls("running", disabled=True)
    try:
        validate_task(task)
        if MOCK_MODE and scenarios[st.session_state["scenario"]]["kind"] == "cached":
            st.session_state["display"] = ("mock_cached", scenarios[st.session_state["scenario"]]["result"])
            st.session_state["run_status"] = "Cached result"
        elif not MOCK_MODE and cache_key in cache:
            st.session_state["display"] = ("cached", cache[cache_key])
            st.session_state["run_status"] = "Cached result"
        else:
            if not MOCK_MODE:
                try:
                    api_key = st.secrets.get("GEMINI_API_KEY", "")
                except FileNotFoundError:
                    api_key = ""
                api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
                if not api_key:
                    raise InvestigationError("The model is not configured. Ask the app owner to add its API key, or replay a saved run.")
                now = time.monotonic()
                last_attempt = st.session_state.get("last_live_attempt")
                if os.environ.get("PATCHPAL_DEBUG") != "1" and last_attempt is not None:
                    remaining = COOLDOWN_SECONDS - (now - last_attempt)
                    if remaining > 0:
                        raise InvestigationError(f"Please wait {math.ceil(remaining)} seconds before starting another live run.")
                st.session_state["last_live_attempt"] = now
            try:
                with result_area.container():
                    with st.status("Activity", expanded=True):
                        progress = st.empty()
                        live_trace = []

                        def show_step(step):
                            live_trace.append(step)
                            with progress.container():
                                show_trace_steps(live_trace, in_progress=True)

                        with progress.container():
                            show_trace_steps(live_trace, in_progress=True)
                        client = None
                        if MOCK_MODE:
                            ask_model = mock_model(scenarios[st.session_state["scenario"]])
                        else:
                            client, ask_model = gemini_model(api_key)
                        try:
                            result = investigate(case, task, ask_model, on_step=show_step)
                        finally:
                            if client is not None:
                                client.close()
            finally:
                result_area.empty()
            if MOCK_MODE:
                if result.get("kind") != "redirect":
                    result["model"] = "Mock model"
            else:
                cache[cache_key] = result
            st.session_state["display"] = ("mock" if MOCK_MODE else "live", result)
            st.session_state["run_status"] = "Redirected" if result.get("kind") == "redirect" else "Completed"
    except InvestigationError as exc:
        st.session_state["error"] = (str(exc), exc.trace)
        st.session_state["run_status"] = "Failed"
    finally:
        if st.session_state.get("run_status") == "In progress":
            st.session_state["run_status"] = "Failed"
        st.session_state["control_generation"] = 1 - generation
        show_controls(st.session_state["control_generation"])
        show_replay_controls(st.session_state["control_generation"])

with result_area.container():
    if "error" in st.session_state:
        message, trace = st.session_state["error"]
        st.error(message)
        if trace:
            show_trace(trace)

    if "display" in st.session_state:
        mode, result = st.session_state["display"]
        if result.get("kind") == "redirect":
            if mode == "cached":
                st.caption("Showing the earlier response for this identical request; no new model call was made.")
            st.info(
                "PatchPal can help investigate the selected classroom example. "
                "Please ask about its code, requirements, or tests; pasted code cannot be run. "
                "No tools were run."
            )
        else:
            if mode == "live":
                st.success("Live investigation completed.")
            elif mode == "mock":
                st.success("Mock investigation completed. The model explanation is simulated.")
            elif mode == "mock_cached":
                st.info("Simulated cached result for an identical request; no model call or test run was made.")
            elif mode == "cached":
                st.info("Showing a previous result for this identical request in this session; no new model call or test run was made.")
            show_run(result)
            if mode == "live":
                st.download_button(
                    "Download this run for replay",
                    data=json.dumps(result, indent=2),
                    file_name="saved_run.json",
                    mime="application/json",
                    help="Review the downloaded file before publishing it; it includes your request and test output.",
                )

show_replay_result()
