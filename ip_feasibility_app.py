"""Temporary Streamlit entrypoint for Task 3A network-identity feasibility testing.

This app is intentionally separate from app.py and is not part of the public
DevTriage production deployment.
"""

from __future__ import annotations

import streamlit as st

from ai import ip_feasibility

st.set_page_config(
    page_title="DevTriage | Network Identity Feasibility",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.caption("DEVTRIAGE · TEMPORARY DIAGNOSTIC")
st.title("Network identity feasibility")
st.caption("An isolated experiment for verifying Streamlit Community Cloud client signals.")

try:
    config = ip_feasibility.load_config(st.secrets)
except Exception:
    config = None

if config is None:
    st.error("This temporary diagnostic is not configured.")
    st.stop()

if "ip_diag_authenticated" not in st.session_state:
    st.session_state["ip_diag_authenticated"] = False

if not st.session_state["ip_diag_authenticated"]:
    st.info("Administrative access is required before any diagnostic information is shown.")
    with st.form("ip_diag_login", clear_on_submit=True):
        supplied_password = st.text_input(
            "Temporary admin password",
            type="password",
            key="ip_diag_password",
        )
        unlock = st.form_submit_button("Unlock diagnostic")
    if unlock:
        if ip_feasibility.verify_admin_password(
            supplied_password, config.admin_password
        ):
            st.session_state["ip_diag_authenticated"] = True
            st.rerun()
        else:
            st.error("Administrative access is required.")
    st.stop()

if st.button("Lock diagnostic", key="ip_diag_lock"):
    st.session_state["ip_diag_authenticated"] = False
    for key in ("ip_diag_pair_code", "ip_diag_comparison_status"):
        st.session_state.pop(key, None)
    st.rerun()

st.markdown(
    "**Why this experiment exists:** DevTriage wants to know whether Streamlit "
    "Community Cloud exposes a network identity that is stable across fresh sessions "
    "and distinct between networks, so a future per-visitor quota can protect the "
    "shared daily Gemini budget."
)
st.markdown(
    "**What `available` means:** The page can read `st.context.ip_address`, but that "
    "does not prove it identifies a visitor. It may be a shared proxy address, a NAT "
    "gateway, a VPN endpoint, or a rotating address."
)
st.markdown(
    "**Paired tests:** Unlock the diagnostic in two fresh sessions (new tabs, browsers, "
    "or devices). In one session select **Start paired comparison** and copy its pair "
    "code; in the other session enter that code and select **Compare this session**. "
    "A pair code is single-use and expires after 60 seconds."
)
st.markdown(
    "**Network caveats:** NAT, VPNs, proxies, mobile carriers, and IPv4/IPv6 rotation "
    "can make separate sessions look the same or different. Run tests from at least two "
    "independent networks and repeat them to check stability."
)

try:
    store = ip_feasibility.get_process_store(config.hmac_secret)
except Exception:
    store = None

try:
    ip_value = ip_feasibility.read_transient_ip(lambda: st.context.ip_address)
except Exception:
    ip_value = None
local_status = ip_feasibility.status_for_ip(ip_value)

st.subheader("Session signal")
st.markdown(f"**Session signal:** `{local_status.value}`")

with st.container(border=True):
    st.markdown("**Create a pending comparison**")
    if st.button("Start paired comparison", key="ip_diag_start"):
        outcome, pair_code = ip_feasibility.start_comparison(store, ip_value)
        st.session_state["ip_diag_pair_code"] = pair_code
        st.session_state["ip_diag_comparison_status"] = (
            None if pair_code is not None else outcome.value
        )

pending_code = st.session_state.get("ip_diag_pair_code")
if pending_code:
    st.markdown("**Pending pair code (valid for about 60 seconds):**")
    st.code(pending_code, language=None)

with st.container(border=True):
    st.markdown("**Compare this session**")
    with st.form("ip_diag_join"):
        pair_code_input = st.text_input(
            "Pair code from the first session",
            max_chars=32,
            key="ip_diag_join_code",
        )
        compare = st.form_submit_button("Compare this session")
    if compare:
        outcome = ip_feasibility.finish_comparison(store, pair_code_input, ip_value)
        st.session_state["ip_diag_comparison_status"] = outcome.value
        st.session_state.pop("ip_diag_pair_code", None)

comparison_status = st.session_state.get("ip_diag_comparison_status")
if comparison_status:
    st.markdown(f"**Comparison status:** `{comparison_status}`")
