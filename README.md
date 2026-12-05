# PatchPal

PatchPal is a beginner-friendly Bug Detective for exploring three bundled Python examples: Calculator, Task counter, and Average. It uses Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) to choose investigation actions and explain the evidence. The app can inspect an example and its requirements and run its supplied pytest checks; it does not execute user-provided code or modify the examples.

## Run locally

Python 3.11 was used for local testing.

1. Open a terminal in this folder, create a virtual environment, and install the dependencies:

   **Windows (PowerShell):**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   **macOS/Linux (bash or zsh):**

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Obtain a Gemini Developer API key from Google AI Studio. Store it outside source control, for example in the current terminal session:

   **Windows (PowerShell):**

   ```powershell
   $env:GEMINI_API_KEY = "your-key"
   ```

   **macOS/Linux (bash or zsh):**

   ```sh
   export GEMINI_API_KEY="your-key"
   ```

   Alternatively, add `GEMINI_API_KEY = "your-key"` to `.streamlit/secrets.toml`. Never commit or share the key. Model availability, quotas, and billing depend on the account and can change. Google's free tier may use submitted content to improve its products, so send only nonconfidential requests.

3. Start the app and open the local URL displayed in the terminal:

   ```sh
   python -m streamlit run app.py
   ```

## Investigate an example

On the **Live** tab, choose an example, enter a request, and select **Run my buddy**. The inputs and buttons are disabled until the investigation finishes. The activity trace updates as tools return; model and test calls have timeouts, but there is no dedicated stop button.

Completed reports have three sections: **Activity** shows the tool trace, **Results** shows the observed evidence, and **Response** contains PatchPal's explanation. Passing the supplied checks does not prove a program is perfect. The Calculator and Average examples have intentionally failing checks; the Task counter checks pass.

Requests must be nonempty and no longer than 500 characters. Live attempts are limited to one per minute per Streamlit session, including failures. Repeating an identical successful request shows a labeled cached result instead of running the model and tests again. **Reset** clears the controls, displayed result, and session cache, but not the cooldown. The cooldown is a convenience safeguard, not a reliable abuse or quota limit; a new session bypasses it.

Out-of-scope requests are redirected without running tools, while mixed requests should focus on the relevant investigation. Classification can be incorrect, but the tool and example allowlists restrict what the app can run. Model instructions do not guarantee protection from prompt injection.

If Gemini returns HTTP 429, PatchPal reports the rate or quota limit without automatically retrying. Wait before trying again, check the project's limits in Google AI Studio, or use a saved replay.

## Replay a saved run

After a successful live run, select **Download this run for replay**. Review the downloaded JSON for personal or sensitive information, give it a unique `.json` filename, and place it in `saved_runs`. Optionally add a nonempty `"display_name"` string to the JSON; otherwise its filename appears in the selector.

On the **Replay** tab, select a saved run and click **Replay a saved run**. Its example and request are read-only, and the result is labeled as an earlier run. Replays use no model calls or tests and have the same report layout as live results.

## Local debugging

For visual debugging without using Gemini quota, enable mock mode before starting Streamlit:

**Windows (PowerShell):**

```powershell
$env:PATCHPAL_MOCK = "1"
python -m streamlit run app.py
```

**macOS/Linux (bash or zsh):**

```sh
export PATCHPAL_MOCK="1"
python -m streamlit run app.py
```

On Windows, you can instead select **Debug Streamlit (mock model)** in VS Code's Run and Debug view. The provided launch configurations use Windows-specific paths. On the **Live** tab, select a completed investigation, redirect, identical request, or service error. The example and request are read-only and follow the selected scenario. Mock mode requires no API key and labels simulated reports. Normal mock investigations run the bundled tools locally; the identical-request scenario displays a simulated cached result without running tools. Mock results cannot be downloaded as saved replays. To restore normal mode, unset the variable (`Remove-Item Env:\PATCHPAL_MOCK` in PowerShell or `unset PATCHPAL_MOCK` in bash/zsh) or start a fresh terminal.

The four mock scenarios are stored in `mock_runs` as JSON files. Their inputs and simulated responses can be edited there; the app loads these four fixed files rather than automatically discovering additional scenarios. The cached scenario's result must match its example and request and remain labeled as simulated.

For local debugging with real model calls, set `$env:PATCHPAL_DEBUG = "1"` in PowerShell or `export PATCHPAL_DEBUG="1"` in bash/zsh before starting Streamlit to bypass the cooldown. The request limit and tool restrictions still apply. Remove the variable with `Remove-Item Env:\PATCHPAL_DEBUG` in PowerShell or `unset PATCHPAL_DEBUG` in bash/zsh, or start a fresh terminal to restore the cooldown. A VS Code debug launch must set the variable in the launched process. Do not enable debug or mock mode in deployment.

## Run app tests

With the virtual environment active, run:

**Windows (PowerShell):**

```powershell
python -m pytest -q tests\test_agent.py tests\test_app.py
```

**macOS/Linux (bash or zsh):**

```sh
python -m pytest -q tests/test_agent.py tests/test_app.py
```

These tests use mock model calls and do not require an API key.
