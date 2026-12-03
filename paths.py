"""Per-user workspace path resolution."""
from __future__ import annotations

from pathlib import Path

from config import DATA_DIR, USERS_DIR, WORKSPACES_DIR
from setup_functions import sanitize_username


def user_accounts_dir() -> Path:
    """Shared account directory (must be readable before login)."""
    return USERS_DIR


def user_workspace(username: str) -> Path:
    safe = sanitize_username(username)
    if not safe:
        raise ValueError("Username required.")
    return WORKSPACES_DIR / safe


def user_uploads(username: str) -> Path:
    return user_workspace(username) / "uploads"


def user_texts(username: str) -> Path:
    return user_workspace(username) / "texts"


def user_jsons(username: str) -> Path:
    return user_workspace(username) / "jsons"


def user_granted(username: str) -> Path:
    return user_workspace(username) / "granted"


def ensure_user_workspace(username: str) -> Path:
    root = user_workspace(username)
    for sub in (root, user_uploads(username), user_texts(username), user_jsons(username), user_granted(username)):
        sub.mkdir(parents=True, exist_ok=True)
    return root