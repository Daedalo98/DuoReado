"""Cookie-backed session persistence + login/logout helpers."""
from __future__ import annotations

from typing import Any

import streamlit as st
from streamlit_cookies_controller import CookieController

from config import USERS_DIR
from setup_functions import (
    authenticate_user,
    create_user_account,
    list_existing_users,
    load_user_profile,
    sanitize_username,
)

COOKIE_NAME = "wi_g_user"
COOKIE_MAX_AGE = 60 * 60 * 24 * 30   # 30 days


def _controller() -> CookieController:
    if "cookie_controller" not in st.session_state:
        st.session_state["cookie_controller"] = CookieController()
    return st.session_state["cookie_controller"]


def try_restore_session() -> None:
    """If session empty but cookie present, restore `logged_in_user`."""
    if st.session_state.get("logged_in_user"):
        return
    try:
        stored = _controller().get(COOKIE_NAME)
    except Exception:
        return
    if not stored:
        return
    uname = sanitize_username(str(stored))
    if not uname:
        return
    try:
        prof = load_user_profile(uname, users_dir=USERS_DIR)
    except Exception:
        return
    st.session_state["logged_in_user"] = prof["username"]


def login(username: str, password: str) -> dict[str, Any]:
    prof = authenticate_user(username, password, users_dir=USERS_DIR)
    st.session_state["logged_in_user"] = prof["username"]
    try:
        _controller().set(COOKIE_NAME, prof["username"], max_age=COOKIE_MAX_AGE, path="/")
    except Exception:
        pass
    return prof


def signup(username: str, password: str) -> dict[str, Any]:
    prof, _ = create_user_account(username, password, users_dir=USERS_DIR)
    # Auto-create the per-user workspace
    from paths import ensure_user_workspace

    ensure_user_workspace(prof["username"])
    st.session_state["logged_in_user"] = prof["username"]
    try:
        _controller().set(COOKIE_NAME, prof["username"], max_age=COOKIE_MAX_AGE, path="/")
    except Exception:
        pass
    return prof


def logout() -> None:
    st.session_state["logged_in_user"] = ""
    try:
        _controller().remove(COOKIE_NAME, path="/")
    except Exception:
        pass


def current_user() -> str:
    return str(st.session_state.get("logged_in_user") or "")


def list_users() -> list[str]:
    return list_existing_users(users_dir=USERS_DIR)