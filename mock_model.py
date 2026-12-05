"""Deterministic model responses for local visual debugging."""

import json
from pathlib import Path
from time import sleep

from agent import InvestigationError

MOCK_DIR = Path(__file__).resolve().parent / "mock_runs"
SCENARIO_FILES = (
    ("completed.json", "investigation"),
    ("redirect.json", "redirect"),
    ("identical_request.json", "cached"),
    ("service_unavailable.json", "error"),
)


def load_mock_scenarios():
    scenarios = {}
    for filename, kind in SCENARIO_FILES:
        try:
            scenario = json.loads((MOCK_DIR / filename).read_text(encoding="utf-8"))
            if not isinstance(scenario, dict) or scenario.get("kind") != kind:
                raise ValueError("invalid scenario type")
            if any(not isinstance(scenario.get(key), str) or not scenario[key].strip()
                   for key in ("name", "case_id", "task")):
                raise ValueError("name, case_id, and task must be nonempty strings")
            if scenario["name"] in scenarios:
                raise ValueError("duplicate scenario name")
            if kind == "investigation":
                actions = scenario.get("actions")
                reports = scenario.get("reports")
                if (
                    not isinstance(actions, list) or len(actions) != 2
                    or any(not isinstance(action, dict) or action.get("action") != expected
                           or not isinstance(action.get("reason"), str) or not action["reason"].strip()
                           for action, expected in zip(actions, ("inspect_case", "run_checks")))
                    or not isinstance(reports, dict)
                    or any(
                        not isinstance(reports.get(status), dict)
                        or any(not isinstance(reports[status].get(key), str) or not reports[status][key].strip()
                               for key in ("reason", "finding", "next_step", "limitation"))
                        for status in ("passed", "not_passed")
                    )
                ):
                    raise ValueError("invalid investigation actions or reports")
            elif kind == "redirect":
                response = scenario.get("response")
                if (not isinstance(response, dict) or response.get("action") != "redirect"
                        or not isinstance(response.get("reason"), str) or not response["reason"].strip()):
                    raise ValueError("invalid redirect response")
            elif kind == "error":
                if not isinstance(scenario.get("message"), str) or not scenario["message"].strip():
                    raise ValueError("invalid error message")
            elif not isinstance(scenario.get("result"), dict):
                raise ValueError("invalid cached result")
        except (OSError, ValueError) as exc:
            raise InvestigationError(f"Mock scenario {filename} could not be loaded: {exc}") from exc
        scenarios[scenario["name"]] = scenario
    return scenarios


def mock_model(scenario):
    def ask(context):
        sleep(1)
        if scenario["kind"] == "redirect":
            return json.dumps(scenario["response"])
        if scenario["kind"] == "error":
            raise InvestigationError(scenario["message"])
        observations = context["observations"]
        if len(observations) < 2:
            return json.dumps({**scenario["actions"][len(observations)], "case_id": context["case_id"]})

        checks = next(item["result"] for item in observations if item["action"] == "run_checks")
        return json.dumps({"action": "final", **scenario["reports"][checks["status"]]})

    return ask
