"""Bounded model-directed investigation of the bundled classroom cases."""

import json
from pathlib import Path

from tools import CASES, TOOL_DESCRIPTIONS, inspect_case, run_checks

ROOT = Path(__file__).resolve().parent
MODEL = "gemini-3.5-flash-lite"
MAX_MODEL_CALLS = 5
MAX_TOOL_CALLS = 4
MAX_TASK_LENGTH = 500
TOOLS = {"inspect_case": inspect_case, "run_checks": run_checks}
RATE_LIMIT_MESSAGE = (
    "Gemini reached a rate or quota limit (HTTP 429). Please wait and try again, "
    "check your project's quota in Google AI Studio, or replay a saved run."
)
SERVICE_ERROR_MESSAGE = (
    "The model service is unavailable, timed out, or reached its quota. "
    "Please try again later or replay a saved run."
)


class InvestigationError(Exception):
    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace or []


def validate_task(task):
    if not task.strip():
        raise InvestigationError("Please enter a task for PatchPal.")
    if len(task) > MAX_TASK_LENGTH:
        raise InvestigationError(f"Please keep your request to {MAX_TASK_LENGTH} characters or fewer.")


def investigate(case_id, task, ask_model, on_step=None):
    if case_id not in CASES:
        raise InvestigationError("That case is not supported. Choose a bundled example.")
    validate_task(task)

    observations = []
    trace = []
    results = {}
    feedback = ""

    for call_number in range(MAX_MODEL_CALLS):
        context = {
            "phase": "classify" if call_number == 0 else "investigate",
            "case_id": case_id,
            "task": task,
            "tools": TOOL_DESCRIPTIONS,
            "observations": observations,
            "feedback": feedback,
            "tool_calls_remaining": MAX_TOOL_CALLS - len(trace),
        }
        try:
            response = ask_model(context)
        except InvestigationError as exc:
            raise InvestigationError(str(exc), trace) from exc
        try:
            action = json.loads(response)
        except (ValueError, TypeError) as exc:
            raise InvestigationError("The model returned an invalid action. Please try again.", trace) from exc
        if not isinstance(action, dict) or not isinstance(action.get("reason"), str) or not action["reason"].strip():
            raise InvestigationError("The model returned an incomplete action. Please try again.", trace)

        name = action.get("action")
        if call_number == 0 and name == "redirect":
            return {"kind": "redirect", "case_id": case_id, "task": task}

        if name == "final":
            if call_number == 0:
                raise InvestigationError("The model must choose a tool or redirect the request first.", trace)
            if not {"inspect_case", "run_checks"} <= results.keys():
                feedback = "A final report requires both inspect_case and run_checks observations first."
                continue
            fields = ("finding", "next_step", "limitation")
            if any(not isinstance(action.get(field), str) or not action[field].strip() for field in fields):
                raise InvestigationError("The model returned an incomplete report. Please try again.", trace)
            return {
                "case_id": case_id,
                "task": task,
                "model": MODEL,
                "trace": trace,
                "inspection": results["inspect_case"],
                "checks": results["run_checks"],
                "report": {field: action[field] for field in fields},
                "conclusion_reason": action["reason"],
            }

        if not isinstance(name, str) or name not in TOOLS or action.get("case_id") != case_id:
            raise InvestigationError("The model requested an unsupported tool or case. Please try again.", trace)
        if len(trace) >= MAX_TOOL_CALLS:
            raise InvestigationError("PatchPal reached the tool limit before finishing. Please try again.", trace)
        try:
            result = TOOLS[name](case_id)
        except (OSError, ValueError) as exc:
            raise InvestigationError(f"The {name} tool could not run: {exc}", trace) from exc

        # Pytest exit code 1 means tests failed; other nonzero codes indicate a test-run problem.
        if name == "run_checks" and result.get("status") == "not_passed" and result.get("exit_code") != 1:
            result["status"] = "test_error"
        results[name] = result
        trace.append({"action": name, "reason": action["reason"], "result": result})
        observations.append({"action": name, "result": result})
        if on_step is not None:
            on_step(trace[-1])
        if name == "run_checks" and result["status"] in ("timeout", "test_error"):
            raise InvestigationError(
                "The supplied checks could not complete normally, so PatchPal cannot draw a test conclusion. "
                "See the tool result below and try again.",
                trace,
            )
        feedback = ""

    raise InvestigationError("PatchPal reached the model-call limit before finishing. Please try again.", trace)


def gemini_model(api_key):
    from google import genai
    from google.genai import errors, types
    from google.genai._interactions.core.error import APIError as InteractionAPIError
    import httpx

    prompt = (ROOT / "system_prompt.txt").read_text(encoding="utf-8")
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60000, retry_options=types.HttpRetryOptions(attempts=0)
        ),
    )

    def ask(context):
        try:
            response = client.interactions.create(
                model=MODEL,
                system_instruction=prompt,
                input=json.dumps(context),
                automatic_continuation=False,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": {
                        "type": "object",
                        "properties": {
                            field: {"type": "string"}
                            for field in ("action", "case_id", "reason", "finding", "next_step", "limitation")
                        },
                        "required": ["action", "reason"],
                    },
                },
            )
        except (errors.APIError, InteractionAPIError, httpx.TimeoutException, httpx.NetworkError) as exc:
            if (
                isinstance(exc, errors.APIError) and exc.code == 429
                or isinstance(exc, InteractionAPIError) and exc.status_code == 429
            ):
                raise InvestigationError(RATE_LIMIT_MESSAGE) from exc
            raise InvestigationError(SERVICE_ERROR_MESSAGE) from exc
        return response.output_text

    return client, ask
