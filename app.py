"""Main NiceGUI entry point serving the user-tailored pipeline to laptop and phone."""

from __future__ import annotations

import socket

from nicegui import ui

from config import (
    APP_TITLE,
    HOST,
    OUTPUT_DIR,
    PORT,
    STORAGE_SECRET,
    STOP_WORDS_DIR,
    TXT_DIR,
    UPLOAD_DIR,
    USERS_DIR,
)
from page_01_loader import render_loader_page


def get_local_ip() -> str:
    """Detect the host machine's local IPv4 address for phone browser access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def shared_header() -> None:
    """Render a clean top header tailored for mobile and desktop browsers."""
    with ui.header().classes("items-center justify-between q-px-md"):
        ui.label(APP_TITLE).classes("text-subtitle1 sm:text-h6 font-bold")
        ui.badge("Phone + Desktop Ready", color="secondary").props("outline")


@ui.page("/")
def index_page() -> None:
    """Primary route serving the unified loader & grounding pipeline."""
    shared_header()
    with ui.column().classes("w-full max-w-2xl mx-auto q-pa-sm sm:q-pa-md"):
        render_loader_page(
            upload_dir=UPLOAD_DIR,
            output_dir=OUTPUT_DIR,
            stop_words_dir=STOP_WORDS_DIR,
            txt_dir=TXT_DIR,
        )


def main() -> None:
    """Create required folders, display mobile/desktop access URLs, and launch NiceGUI."""
    for folder in (UPLOAD_DIR, TXT_DIR, OUTPUT_DIR, STOP_WORDS_DIR, USERS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    local_ip = get_local_ip()
    print(f"Desktop UI : http://localhost:{PORT}")
    print(f"Phone UI   : http://{local_ip}:{PORT}  (same Wi-Fi / hotspot)")
    print(f"ADB Reverse: adb reverse tcp:{PORT} tcp:{PORT} -> http://localhost:{PORT}")

    ui.run(
        host=HOST,
        port=PORT,
        title=APP_TITLE,
        reload=False,
        storage_secret=STORAGE_SECRET,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()