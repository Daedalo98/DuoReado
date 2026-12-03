"""Streamlit entry point: login gate + multipage navigation."""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Word Indexer & Grounder",
    page_icon="📚",
    layout="wide",
)

from streamlit_auth import (
    current_user, list_users, login, logout, signup, try_restore_session,
)

try_restore_session()

if not current_user():
    st.title("📚 Word Indexer & Grounder")
    st.caption("Log in to access the Loader, Setup, and Training pages.")

    tabs = st.tabs(["Log In", "Create Account"])
    with tabs[0]:
        users = list_users()
        if not users:
            st.info("No users yet — create one in the second tab.")
        else:
            sel = st.selectbox("Existing user", users, key="login_user")
            pw = st.text_input("Password", type="password", key="login_pw")
            if st.button("Log In", type="primary", use_container_width=True):
                try:
                    login(sel, pw)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    with tabs[1]:
        nu = st.text_input("New username", key="signup_user")
        np1 = st.text_input("Password (min 4 chars)", type="password", key="signup_pw")
        if st.button("Create Account", use_container_width=True):
            try:
                signup(nu, np1)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    st.stop()


# ---------- Authenticated: nav + sidebar ----------
loader = st.Page("pages/1_Loader.py", title="1. Loader", icon="📄")
setup = st.Page("pages/2_Setup.py", title="2. Setup", icon="🎓")
training = st.Page("pages/3_Training.py", title="3. Training", icon="🧩")

with st.sidebar:
    st.header("Account")
    st.write(f"Logged in as **{current_user()}**")
    if st.button("Log out", use_container_width=True):
        logout()
        st.rerun()
    st.caption("Phone: open `http://<LAN-IP>:8501` from the same Wi-Fi.")

st.navigation([loader, setup, training]).run()