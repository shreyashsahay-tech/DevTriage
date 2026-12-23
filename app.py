import hashlib
import time

import streamlit as st

# ---------------- MODULE IMPORTS ----------------

from ai.engine import DiagnosisEngine, MAX_ERROR_LENGTH, classify_error
from ai.input_limits import (
    MAX_SOURCE_FILE_BYTES,
    MAX_SOURCE_FILES,
    MAX_TOTAL_INPUT_BYTES,
    MAX_TOTAL_SOURCE_BYTES,
    combined_input_budget_message,
)
from ai.models import DiagnosisStatus
from ai.source_context import LANGUAGES, prepare_source_files
from ai.usage_limiter import RedisUsageLimiter

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="DevTriage | AI Error Diagnosis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------- SIDEBAR ----------------

# The public dashboard has a single workflow, so the sidebar stays collapsed.

# ---------------- HEADER ----------------

st.caption("DEVTRIAGE · DEVELOPER TOOLS")
st.title("AI error diagnosis")
st.caption("Paste an error and get clear, evidence-based next steps.")

# Keep CSS narrowly scoped to keyed widgets. Theme colors, typography, borders,
# and surfaces are configured through .streamlit/config.toml.
st.html("""
<style>
    .st-key-diagnose_error button {
        transition: background-color 140ms ease, border-color 140ms ease, transform 140ms ease;
    }
    .st-key-diagnose_error button:hover { transform: translateY(-1px); }
    .st-key-diagnose_error button:active { transform: translateY(0); }
    .st-key-diagnose_error button:focus-visible,
    .st-key-diagnosis_error_input textarea:focus-visible {
        outline: 2px solid #e7f6ac !important;
        outline-offset: 3px !important;
    }
    @media (prefers-reduced-motion: reduce) {
        .st-key-diagnose_error button { transition: none !important; }
        .st-key-diagnose_error button:hover { transform: none; }
    }
</style>
""")
# ---------------- DIAGNOSIS STATE ----------------

for state_key, default in {
    "diagnosis_result": None,
    "diagnosis_error_text": None,
    "diagnosis_error_notice": None,
    "diagnosis_upload_generation": 0,
    "last_diagnosis_attempt": None,
}.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default

# ---------------- ERROR INPUT ----------------

with st.container(border=True):
    st.subheader("Describe the error")
    st.caption("Tracebacks, compiler output, and runtime errors are supported.")
    error_input = st.text_area(
        "Error message",
        placeholder="Paste the full error or traceback…\n\nInclude the first error line and relevant stack frames when available.",
        height=220,
        key="diagnosis_error_input",
        label_visibility="collapsed",
    )
    st.caption(f"Error text limit: {MAX_ERROR_LENGTH:,} characters.")
    st.caption(
        "Privacy: Error text and any accepted source files are sent to Google Gemini "
        "only when you diagnose. Secret redaction is best-effort — do not paste credentials."
    )
    with st.expander("Add source files (optional)", expanded=False):
        st.caption("Python, JavaScript/TypeScript, Java, C/C++, C#, Go, Rust, Ruby, PHP, Swift, Kotlin, Shell, SQL, HTML, and CSS.")
        st.caption(
            f"Up to {MAX_SOURCE_FILES} files · {MAX_SOURCE_FILE_BYTES // 1024} KB each · "
            f"{MAX_TOTAL_SOURCE_BYTES // 1024} KB total. Combined error and source content: "
            f"{MAX_TOTAL_INPUT_BYTES // 1024} KB max. UTF-8 text only."
        )
        uploaded_sources = st.file_uploader(
            "Source files",
            type=[extension.lstrip(".") for extension in LANGUAGES],
            accept_multiple_files=True,
            key=f"diagnosis_source_uploads_{st.session_state['diagnosis_upload_generation']}",
            help="Sensitive filenames, binary data, and unsupported file types are rejected.",
            label_visibility="collapsed",
        )
source_files, source_feedback = prepare_source_files(uploaded_sources)
for message in source_feedback:
    if message.startswith("Accepted "):
        st.success(message, title="Source file accepted")
    else:
        st.warning(message, title="Source file skipped")
# Keep only a fingerprint in session state; source text stays in this rerun's memory.
source_digest = hashlib.sha256()
for source_file in source_files:
    source_digest.update(source_file.filename.encode("utf-8"))
    source_digest.update(b"\0")
    source_digest.update(source_file.language.encode("utf-8"))
    source_digest.update(b"\0")
    source_digest.update(source_file.content.encode("utf-8"))
source_signature = source_digest.hexdigest()
if st.session_state.get("diagnosis_source_signature") != source_signature:
    st.session_state["diagnosis_result"] = None
    st.session_state["diagnosis_error_notice"] = None
    st.session_state["diagnosis_source_signature"] = source_signature

if st.session_state["diagnosis_error_text"] != error_input:
    st.session_state["diagnosis_result"] = None
    st.session_state["diagnosis_error_notice"] = None
    st.session_state["diagnosis_error_text"] = error_input

def _run_diagnosis(error_input, source_files):
    try:
        with st.spinner("Reviewing the error and preparing a diagnosis…"):
            engine = DiagnosisEngine(usage_limiter=RedisUsageLimiter.from_env())
            if source_files:
                diagnosis = engine.diagnose(
                    error_input,
                    source_files=source_files,
                    include_environment=False,
                )
            else:
                diagnosis = engine.diagnose(error_input, include_environment=False)
        st.session_state["diagnosis_result"] = diagnosis
        st.session_state["diagnosis_error_notice"] = None
        st.session_state["diagnosis_error_text"] = error_input
    except Exception:
        # Keep provider, store, and environment exception details out of the UI.
        st.session_state["diagnosis_result"] = None
        st.session_state["diagnosis_error_notice"] = (
            "Diagnosis is temporarily unavailable. Please try again later."
        )
    finally:
        st.session_state["diagnosis_upload_generation"] += 1
        st.session_state["diagnosis_source_signature"] = hashlib.sha256().hexdigest()
        st.rerun()

if st.button("Diagnose error", width="stretch", type="primary", key="diagnose_error"):
    if not error_input.strip():
        st.warning("Please paste an error message before requesting a diagnosis.", title="Error required")
    elif len(error_input) > MAX_ERROR_LENGTH:
        st.warning(f"The limit is {MAX_ERROR_LENGTH} characters.", title="Input is too long")
    else:
        try:
            budget_message = combined_input_budget_message(error_input, source_files)
        except Exception:
            budget_message = "Unable to validate the error text and source files."
        if budget_message is not None:
            st.warning(budget_message, title="Input is too large")
        else:
            now = time.monotonic()
            last_attempt = st.session_state.get("last_diagnosis_attempt")
            if last_attempt is not None and now - last_attempt < 10:
                st.warning(f"Please wait {max(1, int(10 - (now - last_attempt)))} seconds before trying again.", title="Cooldown active")
            else:
                st.session_state["last_diagnosis_attempt"] = now
                _run_diagnosis(error_input, source_files)

if st.session_state.get("diagnosis_error_notice"):
    st.error(st.session_state["diagnosis_error_notice"])

diagnosis = st.session_state.get("diagnosis_result")
if diagnosis is not None:
    status = getattr(diagnosis.status, "value", diagnosis.status)
    classification = classify_error(error_input)
    is_success = status == DiagnosisStatus.SUCCESS.value
    with st.container(border=True):
        if is_success:
            st.success("Diagnosis ready", title="Diagnosis complete")
        elif status == DiagnosisStatus.UNAVAILABLE.value:
            error_text = (diagnosis.error_message or "").lower()
            title = "Usage limit reached" if "capacity" in error_text or "busy" in error_text else "Diagnosis unavailable"
            st.warning(diagnosis.error_message or "The diagnosis service is unavailable.", title=title)
        else:
            st.error(diagnosis.error_message or "Diagnosis could not be completed.", title="Diagnosis failed")
        st.caption(f"Status: {status.capitalize()}")
        if diagnosis.error_message and not is_success:
            if "not configured" in diagnosis.error_message.lower():
                st.caption("The service owner needs to configure the Gemini API key.")
        if diagnosis.summary:
            st.subheader("Summary")
            st.write(diagnosis.summary)
        if classification.get("language_or_tool") != "unknown":
            st.caption(
                f"Detected from error text (heuristic): {classification['language_or_tool']} · "
                f"{classification['category'].replace('_', ' ')} · "
                f"Severity: {classification['severity']}"
            )
        if diagnosis.confidence > 0:
            st.caption(f"Overall confidence: {diagnosis.confidence:.0%}")

        if diagnosis.root_causes:
            st.subheader("Likely root cause")
            evidence_by_id = {item.evidence_id: item for item in diagnosis.evidence}
            for cause in diagnosis.root_causes:
                st.markdown(f"**{cause.title}**")
                st.write(cause.explanation)
                st.caption(f"Confidence: {cause.confidence:.0%}")
                if cause.evidence_refs:
                    st.caption("Evidence cited:")
                    for evidence_ref in cause.evidence_refs:
                        item = evidence_by_id.get(evidence_ref)
                        if item is None:
                            st.caption(evidence_ref)
                        else:
                            st.markdown(f"- `{item.evidence_id}` · **{item.source}** — {item.detail}")

        ordered_recommendations = sorted(diagnosis.recommendations, key=lambda item: item.priority)
        if ordered_recommendations:
            first = ordered_recommendations[0]
            st.subheader(f"Recommended next step · Priority {first.priority}")
            st.caption(f"Priority {first.priority}")
            st.markdown(f"**{first.text}**")
            for command in first.commands:
                st.code(command, language="text")
            for step in first.verification_steps:
                st.markdown(f"- Verify: {step}")
            if len(ordered_recommendations) > 1:
                with st.expander("Additional recommendations"):
                    for recommendation in ordered_recommendations[1:]:
                        st.markdown(f"**Priority {recommendation.priority}:** {recommendation.text}")
                        for command in recommendation.commands:
                            st.code(command, language="text")
                        for step in recommendation.verification_steps:
                            st.markdown(f"- Verify: {step}")

        if diagnosis.evidence:
            with st.expander("Evidence and references", expanded=not diagnosis.root_causes):
                for evidence in diagnosis.evidence:
                    st.markdown(f"`{evidence.evidence_id}` · **{evidence.source}**")
                    st.write(evidence.detail)

        if diagnosis.limitations:
            with st.expander("Limitations and caveats"):
                for limitation in diagnosis.limitations:
                    st.markdown(f"- {limitation}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "DevTriage v0.1.0 | AI ERROR DIAGNOSIS"
)
