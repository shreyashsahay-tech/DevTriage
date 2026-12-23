# DevTriage

DevTriage is a public Streamlit application for AI-assisted debugging. Paste a development error or traceback, optionally add source files, and receive a structured diagnosis. Visitors do not need a local Python installation, account, or personal API key.

The public dashboard does not scan a visitor's computer, display the hosting server's tool inventory, or show scan history. Scanner, diagnostics, analyzer, and SQLite modules remain in the repository for future local functionality.

## Features

- Diagnose Python, JavaScript/Node.js, C/C++, and other development errors through Gemini.
- Add optional source files for code-aware context.
- Apply deterministic error classification and preserve uncertainty in the diagnosis.
- Validate provider responses against Pydantic models and display root causes, evidence, recommendations, and limitations.
- Show suggested commands as text for review. DevTriage never runs AI-suggested commands.
- Protect the owner-provided Gemini credential with Redis-backed request admission. Visitors do not supply API keys or create accounts.

## Architecture and data flow

The public dashboard validates the error length and any selected source files, then calls `DiagnosisEngine` with environment scanning explicitly disabled. The engine classifies the original error text and uses best-effort heuristic redaction on both accepted source files and a copy of the error text before sending a `DiagnosisRequest` to Gemini. It requests a Redis usage lease before calling Gemini. Redis receives only usage counters and temporary lease identifiers. It does not receive error text, source code, or API keys.

```mermaid
flowchart TD
    User[Visitor] -->|Error text and optional source files| UI[Streamlit dashboard]
    UI -->|Validate source files| Source[ai.source_context]
    UI -->|include_environment false| Engine[DiagnosisEngine]
    UI -->|10-second per-session cooldown| Engine
    Engine -->|Atomic quota and concurrency admission| Redis[(Upstash Redis REST)]
    Engine -->|DiagnosisRequest with redacted error copy and source files| Gemini[Gemini provider]
    Gemini -->|Structured JSON| Validate[Pydantic validation]
    Validate --> UI
    UI -->|Show result or safe failure; after either outcome reset uploader and rerun| User
```

`core/` and `database/` contain environment-scanning and local scan-history functionality, but these components are not invoked or displayed in the current public diagnosis workflow. Gemini is the only implemented AI provider.

## Technology and prerequisites

- Python 3.11 or newer for local PowerShell and Dev Container development.
- Python 3.12 selected in Streamlit Community Cloud deployment settings.
- Packages declared in `requirements.txt`, including Streamlit, Pydantic, `google-genai==3.12.0`, `python-dotenv`, and `requests`.
- Server-side Gemini and Upstash credentials for diagnosis and usage protection.

`pytest` is a development tool and is not included in the runtime requirements. The project does not currently have a separate development dependency manifest.

## Install locally on Windows

From PowerShell:

```powershell
cd D:\Development\Projects\DevTriage
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use Python 3.11 or newer. If PowerShell blocks activation, either run commands with `\.venv\Scripts\python.exe` directly or allow activation for the current process only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Dev Container

`.devcontainer/devcontainer.json` uses `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`. Its content setup installs `requirements.txt` and Streamlit, forwards port 8501, and starts `streamlit run app.py` after attaching to the container. The configured Dev Container command passes `--server.enableCORS false` and `--server.enableXsrfProtection false`; these are Dev Container startup flags, not Community Cloud settings.

## Configuration

### Local `.env`

Create an untracked `.env` file in the repository root for Gemini settings. `AIConfig` loads that file using `override=False`, so an existing process environment variable takes precedence. The public app reads the Upstash variables directly from the process environment before diagnosis; it does not load those two values from `.env` itself.

```env
AI_PROVIDER=gemini
GEMINI_API_KEY=replace_with_your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite
AI_TIMEOUT_SECONDS=30
```

For local PowerShell runs, provide Upstash credentials as process environment variables in the same terminal that starts Streamlit:

```powershell
$env:UPSTASH_REDIS_REST_URL = "https://your-database.upstash.io"
$env:UPSTASH_REDIS_REST_TOKEN = "replace_with_your_upstash_rest_token"
```

Never commit `.env`, keys, Redis URLs, or tokens. Do not paste credential values into logs, screenshots, or issue reports.

| Variable | Required | Default or behavior |
| --- | --- | --- |
| `GEMINI_API_KEY` | Yes for diagnosis | Owner-provided Gemini credential; kept server-side. |
| `UPSTASH_REDIS_REST_URL` | Yes for public usage protection | Upstash Redis REST endpoint. |
| `UPSTASH_REDIS_REST_TOKEN` | Yes for public usage protection | Upstash REST token. |
| `AI_PROVIDER` | Optional | `gemini`; currently the only supported provider. |
| `GEMINI_MODEL` | Optional | `gemini-3.5-flash-lite`. |
| `AI_TIMEOUT_SECONDS` | Optional | `30`; must be greater than 0 and no more than 300. |

`GOOGLE_GEMINI_BASE_URL` is not a DevTriage setting, but the Google Gen AI SDK recognizes it as an endpoint override. Leave it unset when using Google's standard Gemini Developer API route.

### Usage protection

The public workflow uses these defaults:

- 10-second cooldown per Streamlit session.
- 10 admitted provider attempts per rolling 60-minute window.
- 50 admitted provider attempts per UTC day.
- At most two concurrent provider attempts.

Admission is checked atomically in Redis immediately before provider execution. The rolling-hour, daily, and concurrency checks and their corresponding updates run in one Redis Lua admission operation; the rolling-hour boundary removes attempts at or before `now - 3600` seconds. Blank or oversized input and requests rejected by cooldown or global admission do not consume provider quota. Once admitted, an attempt counts toward both the rolling-hour and daily limits even if Gemini later fails or times out. Releasing a concurrency lease after execution does not remove the attempt from rolling-hour history or refund daily quota; concurrency leases also expire automatically if a request is abandoned. If Redis is not configured or unavailable, diagnosis fails closed and Gemini is not called.

The per-session cooldown is a usability measure, not the global limit; starting another session does not reset the Redis-backed global rolling-hour or daily caps.

## Run DevTriage

With the virtual environment active:

```powershell
python -m streamlit run app.py
```

Without activation:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit displays the local address in the terminal. To use another port:

```powershell
python -m streamlit run app.py --server.port 8502
```

## Use the public diagnosis workflow

1. Paste an error or traceback into the multiline error field. Inputs are limited to 20,000 characters.
2. Optionally open **Add source files** and select supported source files.
3. Review accepted or skipped file feedback and the privacy notice. Combined error text and accepted source content are limited to 112 KB (UTF-8 bytes).
4. Select **Diagnose error**. The dashboard shows a loading indicator, then the diagnosis or a safe error/capacity message.
5. Review the summary, likely root causes, evidence, recommended steps, suggested commands, and limitations.

The language/category/severity line is a heuristic classification from the submitted error text, not a confirmed Gemini finding. Diagnosis results persist across ordinary reruns and clear when relevant input changes.

## Error-text, source-code handling, and security

Pasted error text and any accepted source files are sent to Google Gemini only when diagnosis is requested. Do not submit credentials, API keys, passwords, tokens, or other sensitive information. Secret redaction is heuristic and best-effort; no automated redaction can guarantee that every credential format is detected or removed.

Supported extensions include `.py`, `.js`, `.jsx`, `.ts`, `.tsx`, `.java`, `.c`, `.cpp`, `.h`, `.hpp`, `.cs`, `.go`, `.rs`, `.rb`, `.php`, `.swift`, `.kt`, `.sh`, `.sql`, `.html`, and `.css`.

Streamlit rejects individual uploads larger than 1 MB at the server level (`.streamlit/config.toml`). The application has stricter source-context limits: at most five accepted files, 50 KB per file, 100 KB total, and 112 KB combined across the error text and accepted source content (UTF-8 bytes). It rejects unsupported extensions, sensitive filenames (including `.env` and common credential/private-key names), empty files, binary data, and invalid UTF-8. Uploaded filenames are reduced to basenames. Invalid or oversized inputs return a validation message instead of being silently truncated.

Before constructing the diagnosis request, DevTriage applies best-effort heuristic redaction to source content and to a copy of the error text. Common recognizable forms include secret assignments, JSON-quoted sensitive keys, authorization headers, database-URL credentials, PEM private-key blocks, and common API-key, password, token, GitHub, AWS access-key, OpenAI, Stripe, Slack, and bearer-token patterns. This is heuristic redaction, not a complete secret scanner; unrecognized or encoded formats may remain. Review error text and files before submission, and do not submit credentials.

Uploaded code and pasted error text are untrusted text. DevTriage does not execute, import, compile, or evaluate them. Source files are not written to disk or SQLite. While files are selected and diagnosis is running, Streamlit and the app hold upload bytes/source text in memory. After a diagnosis attempt, the dashboard rotates the uploader key and reruns to clear prior widget state; immediate erasure from process memory cannot be guaranteed.

## Streamlit Community Cloud deployment

1. Push the project to the GitHub repository used for deployment.
2. In Streamlit Community Cloud, create an app using the repository, branch, and root entrypoint `app.py`.
3. In Advanced settings, select Python 3.12.
4. Add these root-level values in the Cloud Secrets field using real credentials held only by the service owner:

```toml
GEMINI_API_KEY = "replace_with_your_gemini_key"
UPSTASH_REDIS_REST_URL = "replace_with_your_upstash_rest_url"
UPSTASH_REDIS_REST_TOKEN = "replace_with_your_upstash_rest_token"
```

Optional root-level secrets are `AI_PROVIDER`, `GEMINI_MODEL`, and `AI_TIMEOUT_SECONDS`. Streamlit exposes root-level secrets as environment variables, which is how DevTriage reads them. Do not add a secrets file or credential values to Git. The root `requirements.txt` and `.streamlit/config.toml` are used by the deployment; the latter retains the 1 MB per-file Streamlit upload ceiling.

## Project structure

```text
DevTriage/
├── .devcontainer/
│   └── devcontainer.json       # Python 3.11 development container
├── .streamlit/
│   └── config.toml             # Dark theme and 1 MB upload ceiling
├── ai/
│   ├── config.py               # Gemini and environment configuration
│   ├── engine.py               # Classification and diagnosis orchestration
│   ├── models.py               # Validated diagnosis request/response models
│   ├── source_context.py       # In-memory source validation and redaction
│   ├── usage_limiter.py        # Upstash-backed public request admission
│   └── providers/              # Provider interface and Gemini adapter
├── benchmarks/
│   ├── schema.py               # Strict synthetic benchmark data models
│   ├── loader.py               # JSONL validation and dataset hashing
│   ├── providers.py            # Offline scripted diagnosis provider
│   ├── runner.py               # Engine pipeline benchmark runner
│   └── data/
│       └── cases_v1.jsonl      # 20 synthetic benchmark cases
├── core/                       # Retained scanner and deterministic analysis
├── database/                   # Retained SQLite scan-history implementation
├── tests/                      # Offline model, engine, UI, provider, upload, limiter, benchmark tests
├── app.py                      # Public Streamlit diagnosis dashboard
└── requirements.txt            # Runtime dependencies
```

## Tests

Install pytest in the active environment:

```powershell
python -m pip install pytest
python -m pytest tests -v
python -m compileall -q app.py benchmarks core ai database tests
```

The tests mock diagnosis providers and Redis REST responses and use in-memory upload objects. They cover configuration, models, engine behavior, dashboard state and rendering, Gemini provider handling, upload validation/redaction, usage admission, and the offline diagnosis benchmark foundation. Tests do not make live Gemini or Redis requests.

## Offline diagnosis benchmark foundation

`benchmarks/` contains an offline, synthetic foundation for evaluating the diagnosis pipeline. Run it from the repository root with:

```powershell
python -m benchmarks.runner
python -m benchmarks.runner --dataset path\to\cases.jsonl
```

The runner loads the strict schema-versioned JSONL dataset, rejects invalid or duplicate cases with line and case details, records a stable SHA-256 dataset hash, and sends each case through the same public source-file preprocessing used by `app.py`. Prepared source filenames and languages must match each case's declared metadata, so path-prefixed names or extension/language mismatches fail with a case-specific error. It calls `DiagnosisEngine` directly with the scripted provider, `usage_limiter=None`, and `include_environment=False`: it does not import or run the Streamlit app, load Gemini or Redis configuration, scan the host, or make network requests. The default dataset has 20 synthetic cases across Python, JavaScript/Node.js, C/C++, and Java, including ambiguity, prompt-injection, secret-redaction, and useful-command scenarios.

The scripted provider returns predetermined fixture results and captures the received `DiagnosisRequest` objects. Fixtures are supplied as a case-ID-to-`DiagnosisResult` mapping, so IDs are unique by mapping semantics; non-blank string keys and result values are validated, and the runner rejects both missing and extra fixture IDs. Each case capture is cleared before execution so a reused provider cannot return stale requests. The CLI JSON summary includes `"mode": "offline_scripted"` and `"measures_live_gemini_quality": false`. The command exits `0` on success, `1` with a concise stderr message for dataset, filesystem, or runner validation failures, and preserves argparse's exit code `2` for usage errors. Scripted results verify request construction, redaction, input handling, and pipeline behavior only. Because responses are not generated by Gemini, scripted results do **not** measure live model diagnosis quality, root-cause accuracy, evidence quality, fix usefulness, or hallucination risk. Scoring and any opt-in live Gemini evaluation are separate future milestones; live evaluation must never use production usage limits or real user data.

## Troubleshooting

### Diagnosis is unavailable

Check that `GEMINI_API_KEY` is available from the process environment, local `.env`, or Cloud Secrets. Check that both Upstash variables are available in the process environment or Cloud Secrets; the local app does not load them from `.env`. Do not print their values. The public app fails closed if Redis usage protection cannot be checked.

### Usage capacity reached or diagnosis is busy

The global limits are 10 admitted attempts per rolling 60-minute window and 50 admitted attempts per UTC day, with two concurrent attempts allowed. Wait for older attempts to leave the rolling window, capacity to become available, or the next UTC day. Provider failures and timeouts still count after admission, and releasing a concurrency lease does not refund rolling-hour or daily usage; there are no automatic Gemini retries.

### Gemini reports authentication, model, or endpoint errors

Confirm the owner’s configured credential and that the selected model is accessible to its Google API project. The default is `gemini-3.5-flash-lite`, and `GEMINI_MODEL` is passed to the SDK. Check that `GOOGLE_GEMINI_BASE_URL` is not set unintentionally. Provider error details are sanitized in the dashboard.

### A source file is skipped

Check the extension, sensitive filename, UTF-8 encoding, whether the file is empty/binary, the five-file / 50 KB per-file / 100 KB total application limits, and the 112 KB combined error-plus-source budget. The Streamlit server also enforces a 1 MB per-file ceiling.

### Streamlit does not start

Run `python -m streamlit run app.py` from the repository root and inspect terminal errors without sharing credentials. If port 8501 is occupied, use `--server.port 8502`.

## Current limitations

- Gemini is the only implemented provider.
- Deterministic classification focuses on common Python, JavaScript/Node.js, and C++ signatures; other errors may remain unclassified.
- The public diagnosis path intentionally excludes host environment scans. It cannot inspect a visitor’s computer or provide personal tool inventory.
- Scanner, analyzer, diagnostics, and local SQLite history remain in the repository but are not exposed by the current public dashboard.
- Error-text and source redaction is heuristic and cannot guarantee that all credentials are removed.
- Exact source locations depend on information in submitted error/source context; DevTriage does not guarantee line-level localization.
- The session cooldown is not an identity-based user limit. The Redis rolling-hour, daily, and concurrency limits are global to the configured database.
- Community Cloud local filesystem data is not durable; local SQLite should not be treated as persistent hosted storage.

## Roadmap

These are possible future improvements, not implemented features or committed release milestones:

- Reintroduce environment scanning as a clearly separate local workflow that never implies it can inspect a hosted visitor’s machine.
- Expand deterministic classification and relevance mappings for more languages and toolchains.
- Add provider adapters behind the existing provider interface.
- Improve evidence/source-location reporting without executing uploaded code.
- Add CI checks for tests, compilation, and documentation consistency.
