import hashlib
import time

import streamlit as st

# ---------------- MODULE IMPORTS ----------------

from ai.engine import DiagnosisEngine, MAX_ERROR_LENGTH
from ai.models import DiagnosisStatus
from ai.source_context import LANGUAGES, prepare_source_files
from ai.usage_limiter import RedisUsageLimiter

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="DevTriage | AI Error Diagnosis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- CUSTOM STYLING ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #0b0d10;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #11151b;
        border-right: 1px solid #252b34;
    }

    .main-title {
        font-size: 38px;
        font-weight: 750;
        letter-spacing: -1.5px;
        color: #f4f4f5;
    }

    .subtitle {
        color: #9299a5;
        font-size: 15px;
        margin-bottom: 28px;
    }

    .panel {
        background: #141920;
        border: 1px solid #252d38;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }

    .muted {
        color: #9299a5;
        font-size: 13px;
    }

    div.stButton > button {
        background: #d4f36a;
        color: #10140a;
        border: none;
        border-radius: 8px;
        font-weight: 650;
        min-height: 42px;
    }

    div.stButton > button:hover {
        background: #c2e45a;
        color: #10140a;
        border: none;
    }

    h1, h2, h3 {
        color: #f4f4f5 !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🩺 DevTriage")
    st.caption("AI ERROR DIAGNOSIS")

    st.divider()

    st.caption("Paste an error and get an evidence-based diagnosis.")


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">AI Error Diagnosis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Understand development errors with practical, evidence-based guidance.'
    '</div>',
    unsafe_allow_html=True,
)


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

st.markdown("### Diagnose an Error")

st.caption(
    "Paste a Python traceback, JavaScript or Node.js error, C++ compiler output, "
    "or another development error for an evidence-based diagnosis."
)

error_input = st.text_area(
    "Error message",
    placeholder="Paste the complete multiline error or traceback here...",
    height=200,
    key="diagnosis_error_input",
)

uploaded_sources = st.file_uploader(
    "Optional source files",
    type=[extension.lstrip(".") for extension in LANGUAGES],
    accept_multiple_files=True,
    key=f"diagnosis_source_uploads_{st.session_state['diagnosis_upload_generation']}",
    help="Up to 5 UTF-8 text source files, with 50 KB per file and 100 KB total.",
)
source_files, source_feedback = prepare_source_files(uploaded_sources)
for message in source_feedback:
    if message.startswith("Accepted "):
        st.success(message)
    else:
        st.warning(message)
if source_files:
    st.caption("Accepted source code is sent to the configured AI provider when you click Diagnose Error.")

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

if st.button("Diagnose Error", use_container_width=True):
    if not error_input.strip():
        st.warning("Please paste an error message before requesting a diagnosis.")
    elif len(error_input) > MAX_ERROR_LENGTH:
        st.warning(f"Error input is too long; the limit is {MAX_ERROR_LENGTH} characters.")
    else:
        now = time.monotonic()
        last_attempt = st.session_state.get("last_diagnosis_attempt")
        if last_attempt is not None and now - last_attempt < 10:
            st.warning(f"Please wait {max(1, int(10 - (now - last_attempt)))} seconds before trying again.")
        else:
            st.session_state["last_diagnosis_attempt"] = now
            _run_diagnosis(error_input, source_files)

if st.session_state.get("diagnosis_error_notice"):
    st.error(st.session_state["diagnosis_error_notice"])

diagnosis = st.session_state.get("diagnosis_result")
if diagnosis is not None:
    status = getattr(diagnosis.status, "value", diagnosis.status)
    st.markdown("#### Diagnosis Overview")
    st.markdown(f"**Status:** {status}")
    if diagnosis.summary:
        st.markdown(f"**Summary:** {diagnosis.summary}")
    st.markdown(f"**Confidence:** {diagnosis.confidence:.0%}")

    if status != DiagnosisStatus.SUCCESS.value and diagnosis.error_message:
        st.warning(diagnosis.error_message)
        if "not configured" in diagnosis.error_message.lower():
            st.caption("Configure the Gemini API key in GEMINI_API_KEY to enable AI diagnosis.")

    if diagnosis.root_causes:
        st.markdown("#### Likely Root Causes")
        for cause in diagnosis.root_causes:
            st.markdown(f"**{cause.title}**")
            if cause.explanation:
                st.write(cause.explanation)
            st.caption(f"Confidence: {cause.confidence:.0%}")
            if cause.evidence_refs:
                st.caption("Evidence references: " + ", ".join(cause.evidence_refs))

    if diagnosis.evidence:
        st.markdown("#### Evidence")
        for evidence in diagnosis.evidence:
            st.markdown(f"**{evidence.source}** — {evidence.detail}")
            st.caption(f"Evidence ID: {evidence.evidence_id}")

    if diagnosis.recommendations:
        st.markdown("#### Recommended Fixes")
        for recommendation in sorted(diagnosis.recommendations, key=lambda item: item.priority):
            st.markdown(f"**Priority {recommendation.priority}:** {recommendation.text}")
            for command in recommendation.commands:
                st.code(command, language="text")
            for step in recommendation.verification_steps:
                st.markdown(f"- Verify: {step}")

    if diagnosis.limitations:
        st.markdown("#### Limitations")
        for limitation in diagnosis.limitations:
            st.markdown(f"- {limitation}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "DevTriage v0.1.0 | AI ERROR DIAGNOSIS"
)
