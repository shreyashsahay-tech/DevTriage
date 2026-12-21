import platform
import hashlib
import sys

import streamlit as st

# ---------------- MODULE IMPORTS ----------------

from core.scanner import run_full_scan
from core.diagnostics import DiagnosticsEngine, Severity
from core.analyzer import analyze_diagnostics
from database.db import DatabaseManager, quick_store_scan
from ai.engine import DiagnosisEngine
from ai.models import DiagnosisStatus
from ai.source_context import LANGUAGES, prepare_source_files

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="DevTriage | Developer Environment Doctor",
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
    st.caption("DEVELOPER ENVIRONMENT DOCTOR")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("◈  Dashboard")
    st.markdown("◷  Diagnostics")
    st.markdown("⚙  Settings")

    st.divider()

    st.caption("VERSION 0.1.0")
    st.caption("Built for developers.")


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">Developer Dashboard</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Understand your environment. Detect problems. Fix them.'
    '</div>',
    unsafe_allow_html=True,
)


# ---------------- SYSTEM INFORMATION ----------------

st.markdown("### System Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**OPERATING SYSTEM**")
    st.markdown(f"🖥️ {platform.system()} {platform.release()}")

with col2:
    st.markdown("**PYTHON VERSION**")
    st.markdown(f"🐍 {platform.python_version()}")

with col3:
    st.markdown("**ARCHITECTURE**")
    st.markdown(f"⚙️ {platform.machine()}")


st.divider()


# ---------------- ENVIRONMENT DIAGNOSTICS ----------------

st.markdown("### Environment Diagnostics")

st.caption("Check whether essential development tools are accessible.")

# Initialize database
if "db" not in st.session_state:
    st.session_state["db"] = DatabaseManager()

db = st.session_state["db"]

# Initialize scan state
if "scan_results" not in st.session_state:
    st.session_state["scan_results"] = None
if "analysis" not in st.session_state:
    st.session_state["analysis"] = None
if "scan_history" not in st.session_state:
    st.session_state["scan_history"] = db.list_scans(limit=10)
if "diagnosis_result" not in st.session_state:
    st.session_state["diagnosis_result"] = None
if "diagnosis_error_text" not in st.session_state:
    st.session_state["diagnosis_error_text"] = None
if "diagnosis_error_notice" not in st.session_state:
    st.session_state["diagnosis_error_notice"] = None
if "diagnosis_upload_generation" not in st.session_state:
    st.session_state["diagnosis_upload_generation"] = 0

if st.button("Run Environment Scan", use_container_width=True):

    # A fresh environment snapshot invalidates a diagnosis based on older context.
    st.session_state["diagnosis_result"] = None

    # Run scanner
    tool_results = run_full_scan()
    st.session_state["scan_results"] = tool_results

    # Run diagnostics
    diagnostics_engine = DiagnosticsEngine(tool_results)
    diag_results = diagnostics_engine.run_full_analysis()
    st.session_state["analysis"] = {
        "findings": diag_results.findings,
        "healthy": diag_results.healthy,
        "timestamp": diag_results.timestamp,
    }

    # Store in database
    quick_store_scan(
        scan_name=f"scan_{diag_results.timestamp}",
        tool_results=tool_results,
        scan_healthy=diag_results.healthy,
        description=f"Environment scan performed on {diag_results.timestamp}",
    )

    # Refresh history
    st.session_state["scan_history"] = db.list_scans(limit=50)

    # Run analyzer for recommendations
    analysis_result = analyze_diagnostics(tool_results, diag_results.findings)
    st.session_state["analysis_result"] = analysis_result


if "scan_results" in st.session_state and st.session_state["scan_results"]:

    results = st.session_state["scan_results"]

    st.markdown("#### Tool Detection Results")

    for tool_name, info in results.items():
        col1, col2, col3 = st.columns([3, 1, 1])

        with col1:
            if info.healthy:
                st.success(f"{tool_name}: {info.status}")
            elif info.path is not None:
                st.warning(f"{tool_name}: {info.status}")
            else:
                st.error(f"{tool_name}: {info.status}")

        with col2:
            if info.version:
                st.caption(f"v{info.version}")
            else:
                st.caption("version unknown")

        with col3:
            if info.path:
                st.caption(f"at: {info.path}")
            else:
                st.caption("not found")

    st.divider()

    # Display diagnostic findings
    if "analysis" in st.session_state and st.session_state["analysis"]:
        analysis = st.session_state["analysis"]
        findings = analysis.get("findings", [])

        if findings:
            st.markdown("#### Diagnostic Findings")

            
            # Group by severity
            critical_findings = [
                f for f in findings if f.severity.value == "critical"
            ]
            warning_findings = [
                f for f in findings if f.severity.value == "warning"
            ]
            info_findings = [
                f for f in findings if f.severity.value == "info"
            ]

            if critical_findings:
                st.error(f"Critical Issues ({len(critical_findings)})")
                for finding in critical_findings:
                    st.markdown(f"- **{finding.tool}**: {finding.message}")
                    if finding.suggestion:
                        st.caption(f"Suggestion: {finding.suggestion}")

            if warning_findings:
                st.warning(f"Warnings ({len(warning_findings)})")
                for finding in warning_findings:
                    st.markdown(f"- **{finding.tool}**: {finding.message}")
                    if finding.suggestion:
                        st.caption(f"Suggestion: {finding.suggestion}")

            if info_findings:
                st.info(f"Info ({len(info_findings)})")
                for finding in info_findings:
                    st.markdown(f"- **{finding.tool}**: {finding.message}")


            st.divider()

            # Display analyzer recommendations
            if "analysis_result" in st.session_state and st.session_state["analysis_result"]:
                ana_result = st.session_state["analysis_result"]
                if ana_result.problems:
                    st.markdown("#### Recommendations")

                    # Sort by priority
                    sorted_recs = sorted(
                        ana_result.recommendations,
                        key=lambda r: r.get("priority", 99),
                    )
                    for rec in sorted_recs:
                        st.markdown(f"- {rec.get('text', '')}")
        else:
            st.success("All tools are healthy and properly configured!")
    else:
        st.info("Run your first environment scan to inspect development tools.")


st.divider()


# ---------------- SCAN HISTORY ----------------

st.markdown("#### Scan History")

if st.session_state["scan_history"]:
    for scan in st.session_state["scan_history"][-10:]:  # Show last 10
        scan_id = scan.get("id", "unknown")
        scan_name = scan.get("scan_name", "unknown")
        timestamp = scan.get("timestamp", "unknown")
        healthy = scan.get("healthy", False)

        col1, col2 = st.columns([4, 1])
        with col1:
            st.caption(f"{scan_name} - {timestamp[:16] if timestamp else 'N/A'}")
        with col2:
            st.caption("✓" if healthy else "✗")
else:
    st.caption("No scans yet. Run a scan to see history.")


st.divider()


# ---------------- ERROR INPUT ----------------

st.markdown("### Analyze an Error")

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

if st.button("Diagnose Error", use_container_width=True):
    if not error_input.strip():
        st.warning("Please paste an error message before requesting a diagnosis.")
    else:
        try:
            scan_results = st.session_state.get("scan_results")
            engine = DiagnosisEngine()
            if scan_results and source_files:
                diagnosis = engine.diagnose(
                    error_input, scan_results=scan_results, source_files=source_files
                )
            elif source_files:
                diagnosis = engine.diagnose(error_input, source_files=source_files)
            elif scan_results:
                diagnosis = engine.diagnose(error_input, scan_results=scan_results)
            else:
                diagnosis = engine.diagnose(error_input)
            st.session_state["diagnosis_result"] = diagnosis
            st.session_state["diagnosis_error_notice"] = None
            st.session_state["diagnosis_error_text"] = error_input
        except Exception:
            # Keep provider or environment exception details out of the UI.
            st.session_state["diagnosis_result"] = None
            st.session_state["diagnosis_error_notice"] = (
                "Diagnosis could not be completed. Please try again later."
            )
        finally:
            # Rotate the widget key so Streamlit drops its previous UploadedFile state.
            st.session_state["diagnosis_upload_generation"] += 1
            st.session_state["diagnosis_source_signature"] = hashlib.sha256().hexdigest()
            st.rerun()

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
    "DevTriage v0.1.0 | Developer Environment Doctor"
)
