# DevTriage

## Project overview

DevTriage is a local Streamlit application for inspecting a developer environment and diagnosing software errors. It combines deterministic checks of installed tools with an optional Gemini diagnosis. Users can also provide selected source files as additional context.

The environment scan and its history are local. When AI diagnosis is requested, the submitted error and any accepted source files are sent to the configured Gemini provider.

## Features

- Detects Python, Git, Node.js, npm, Java, GCC, and G++.
- Reports deterministic missing-tool, configuration, and version findings.
- Classifies common Python, JavaScript/Node.js, and C++ error signatures.
- Sends a structured diagnosis request to Gemini and validates the response with Pydantic models.
- Filters scanner context by the likely language and explicit cross-language references before including it in the AI request. The full environment scan remains available in the dashboard.
- Accepts optional source files in common programming and markup languages, subject to extension, encoding, filename, and size checks.
- Stores environment scan history in a local SQLite database.
- Displays suggested commands as text. DevTriage does not run commands from an AI response.

## Architecture and data flow

The dashboard has two related paths. An environment scan runs the scanner, deterministic diagnostics, and analyzer, then displays and stores the scan. Diagnosis reuses the saved scan when available; otherwise, the engine runs a scan. The engine classifies the error, scopes the AI-facing environment context, and creates a `DiagnosisRequest`. The Gemini provider serializes that request, requests structured JSON, and validates the result against the Pydantic response model.

```mermaid
flowchart TD
    User[User] --> Dashboard[Streamlit dashboard]

    Dashboard -->|Run Environment Scan| Scanner[core.scanner]
    Scanner --> Diagnostics[core.diagnostics]
    Diagnostics --> Analyzer[core.analyzer]
    Scanner --> History[(SQLite scan history)]
    Diagnostics --> Dashboard
    Analyzer --> Dashboard

    User -->|Error text and optional source files| Dashboard
    Dashboard -->|Accepted source text| SourceContext[ai.source_context]
    Dashboard --> Engine[ai.engine DiagnosisEngine]
    Scanner -. saved scan or fresh scan .-> Engine
    SourceContext --> Engine
    Engine -->|Classify and scope environment evidence| Request[DiagnosisRequest]
    Request --> Gemini[GeminiDiagnosisProvider]
    Gemini -->|Structured JSON| Validate[Pydantic response validation]
    Validate --> Dashboard
```

The provider interface is separate from orchestration, but Gemini is currently the only configured provider. `core/` remains responsible for environment scanning and deterministic analysis; AI context filtering is performed in `ai/engine.py` and does not remove findings from the dashboard scan.

When a scan is run, the database records its timestamp, health, and detected tool data, including executable paths and versions. The database does not store submitted error text, uploaded source, or diagnosis results.

## Technology stack

- Python 3.11 or newer
- Streamlit for the dashboard
- Pydantic for validated request and response models
- `google-genai` for Gemini API access
- `python-dotenv` for loading project configuration
- SQLite for local environment scan history
- pytest for the test suite (installed separately; not included in runtime requirements)

Runtime dependencies are listed in `requirements.txt`. There is no `pyproject.toml` or development requirements file at this time.

## Prerequisites

- Windows with PowerShell.
- Python 3.11 or newer available as `python` in PowerShell.
- A Google AI Studio API key to use Gemini diagnosis. Environment scanning and deterministic dashboard diagnostics do not require an AI key.

## Installation

From PowerShell, create a virtual environment and install the project dependencies:

```powershell
cd D:\Development\Projects\DevTriage
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The version check should report Python 3.11 or newer. If PowerShell blocks activation, either use the virtual environment's Python executable directly (shown below), or allow activation for the current PowerShell process only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Configuration

Create a `.env` file in the repository root. The file is ignored by Git. Obtain a key from the [Google AI Studio API keys page](https://aistudio.google.com/apikey), then set the following values in `.env`:

```env
AI_PROVIDER=gemini
GEMINI_API_KEY=your_google_ai_studio_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
AI_TIMEOUT_SECONDS=30
```

`GEMINI_API_KEY` is required for AI diagnosis. `GEMINI_MODEL` is configurable and defaults to `gemini-3.5-flash-lite`. Model access depends on the Google API project and credential being used; a configured key does not guarantee access to every model. `AI_TIMEOUT_SECONDS` defaults to 30 and must be greater than zero and no more than 300. `AI_PROVIDER` currently accepts only `gemini`.

Public diagnosis usage protection requires `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`. Set both as local environment variables or in the root of Streamlit Community Cloud's Secrets configuration. Do not commit these values. Diagnosis fails closed when usage protection is unavailable. The defaults are a 10-second per-session cooldown, 50 provider attempts per UTC day, and two concurrent attempts.

DevTriage loads `.env` from the project root using `override=False`. A variable already present in the process environment takes precedence over the same variable in `.env`. On Windows, check only whether a variable is set without displaying its value:

```powershell
Test-Path Env:GEMINI_API_KEY
Test-Path Env:GEMINI_MODEL
Test-Path Env:GOOGLE_GEMINI_BASE_URL
```

The Google Gen AI SDK recognizes `GOOGLE_GEMINI_BASE_URL` as a custom Gemini endpoint. When using Google's official Gemini Developer API, unset that variable in the process that starts DevTriage:

```powershell
Remove-Item Env:GOOGLE_GEMINI_BASE_URL -ErrorAction SilentlyContinue
```

This removes it from the current PowerShell process only. Restart Streamlit after changing the launching process environment.

Do not commit `.env` or share API keys in logs, screenshots, issue reports, or shell output.

## Running the application

With the virtual environment activated:

```powershell
python -m streamlit run app.py
```

Without activation:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints the local address in the terminal. If the default port is already in use, select another port:

```powershell
python -m streamlit run app.py --server.port 8502
```

## Using DevTriage

1. Select **Run Environment Scan** to detect the supported developer tools and view deterministic findings and recommendations.
2. Paste an error or traceback into **Analyze an Error**. The text input limit is 20,000 characters.
3. Optionally select source files. Review the accepted and skipped file feedback.
4. Select **Diagnose Error**. The dashboard sends the error, available environment context, deterministic findings, and accepted source context to Gemini.
5. Review the diagnosis overview, likely root causes, evidence, recommendations, suggested commands, verification steps, and limitations.

Diagnosis runs only after the button is selected. Suggested commands are displayed for the user and are never executed by DevTriage. A fresh environment scan or changed diagnosis input invalidates a previous diagnosis result.

## Source-code handling and security

Source upload is optional. Accepted source content is sent to the configured Gemini provider when diagnosis runs; do not upload code you are not authorized to share with that provider.

Supported filename extensions:

| Language or file type | Extensions |
| --- | --- |
| Python | `.py` |
| JavaScript | `.js`, `.jsx` |
| TypeScript | `.ts`, `.tsx` |
| Java | `.java` |
| C and C++ | `.c`, `.cpp`, `.h`, `.hpp` |
| C# | `.cs` |
| Go | `.go` |
| Rust | `.rs` |
| Ruby | `.rb` |
| PHP | `.php` |
| Swift | `.swift` |
| Kotlin | `.kt` |
| Shell | `.sh` |
| SQL | `.sql` |
| HTML and CSS | `.html`, `.css` |

The upload handler accepts at most 5 files, with a maximum of 50 KB per file and 100 KB total. It skips unsupported extensions, sensitive filenames (including `.env` and `.env.*`, credential-related names, and common private-key formats), empty files, binary data, and content that is not valid UTF-8. Directory components are removed from uploaded filenames. Archives and executables are not accepted as source files.

Before creating source context, the handler redacts common secret assignments and recognizable token formats, including common API-key, password, token, GitHub, AWS access-key, and bearer-token patterns. This is heuristic redaction, not a complete secret scanner. Secrets in unrecognized formats or code structures may remain; inspect source before uploading.

Uploaded code is treated as untrusted text. DevTriage does not execute, import, compile, or evaluate it. It does not write uploaded source or diagnosis results to SQLite. While selected and while diagnosis is running, uploaded bytes and decoded source are held in memory. After a diagnosis attempt, the dashboard rotates the uploader widget key and reruns to clear the previous uploader state. This reduces retention in the app's session state but cannot guarantee immediate erasure from Python or Streamlit memory.

## Project structure

```text
DevTriage/
├── ai/
│   ├── config.py             # Gemini and environment configuration
│   ├── engine.py             # Classification, context collection, filtering, orchestration
│   ├── models.py             # Validated diagnosis request and response models
│   ├── source_context.py     # In-memory source validation and redaction
│   └── providers/
│       ├── base.py           # Provider interface
│       └── gemini.py         # Gemini SDK adapter
├── core/
│   ├── analyzer.py           # Deterministic recommendations
│   ├── diagnostics.py        # Findings from scanner results
│   └── scanner.py            # Developer tool detection
├── database/
│   └── db.py                 # SQLite scan-history persistence
├── tests/                    # Offline model, engine, UI, provider, and upload tests
├── app.py                    # Streamlit dashboard
└── requirements.txt          # Runtime dependencies
```

## Testing

Install pytest into the active virtual environment. It is a development dependency and is not included in `requirements.txt`:

```powershell
python -m pip install pytest
python -m pytest tests -v
python -m compileall -q app.py core ai database tests
```

The tests use mocked providers and offline in-memory upload objects. They cover configuration, Pydantic models, diagnosis orchestration and filtering, Streamlit dashboard behavior, Gemini provider handling, and source upload validation. The Gemini tests do not make live API requests.

## Troubleshooting

### Gemini reports a missing or invalid API key

Create or select a Gemini API key in Google AI Studio and set `GEMINI_API_KEY` in the root `.env` file. A process environment variable with the same name overrides `.env`; use `Test-Path Env:GEMINI_API_KEY` to check whether one is set without printing its value. Authentication failures can also mean the selected credential is not valid for the Gemini Developer API.

### Gemini returns a 404 or model-not-found error

The model name is passed from `GEMINI_MODEL` directly to the SDK. Check that the configured model is available to the Google API project and credential in use. Check whether `GOOGLE_GEMINI_BASE_URL` is set; a custom endpoint or BYOM gateway may not recognize the configured model. Unset it in the launching process to use the SDK's default Gemini Developer API route, then restart the app.

### Gemini returns a 503

A 503 is a server-side availability error and may be temporary. DevTriage does not automatically retry requests; retry manually after a short delay. The dashboard may show a generic failure message because provider errors are sanitized.

### Gemini reports a rate limit

The provider returns a safe rate-limit message for recognized 429 responses. Check the API project's quota and retry later. DevTriage does not automatically retry.

### A source file is skipped

Check its extension, UTF-8 encoding, content, sensitive filename, and the 50 KB per-file / 100 KB total limits. Unsupported extensions are skipped instead of being treated as text.

### PowerShell blocks virtual-environment activation

Use the current-process-only activation policy command in the Installation section, or run commands through `\.venv\Scripts\python.exe` without activating the environment. Avoid changing the machine-wide execution policy for this project.

### Streamlit does not start

Confirm the virtual environment is active and dependencies installed. Run `python -m streamlit run app.py` from the repository root. If the default port is occupied, use `--server.port 8502`. Review the terminal for import or configuration errors; do not include API keys when sharing logs.

## Current limitations

- Gemini is the only implemented AI provider.
- Deterministic error classification focuses on common Python, JavaScript/Node.js, and C++ signatures. Other errors can be submitted, but may receive an unknown classification.
- Language-aware tool filtering uses known tool groups and text/source keyword signals. Unknown classifications keep all scanned tools in context; new scanner tools require relevance mapping to be filtered by language.
- Source-location references depend on information explicitly present in the supplied error or source. DevTriage does not guarantee exact line localization.
- Secret redaction is heuristic and cannot guarantee that all credentials are removed.
- Environment scans are stored locally; diagnosis requests and results are not persisted in the scan-history database.

## Roadmap

The following are possible future improvements, not implemented features or committed release milestones:

- Add a development dependency manifest for pytest and other tooling.
- Expand deterministic classification and tool relevance mappings for additional languages and toolchains.
- Add more provider adapters behind the existing provider interface.
- Improve source-aware evidence and code-location reporting without executing uploaded code.
- Add automated CI checks for tests, compilation, and documentation consistency.
