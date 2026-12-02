"""Main NiceGUI entry point serving the phone-friendly, user-tailored pipeline."""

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
    UI_COLORS,
)

from page_01_loader import render_loader_page
from page_02_setup import render_setup_page


def get_local_ip() -> str:
    """Detect the host machine's local IPv4 address for phone browser access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def shared_header(active_path: str = "/") -> None:
    """Render a high-contrast navigation header suited for phone screens and desktop."""
    ui.colors(**UI_COLORS)
    with ui.header().classes("items-center justify-between q-px-sm sm:q-px-md gap-2 bg-primary text-white"):
        ui.label(APP_TITLE).classes("text-subtitle2 sm:text-h6 font-bold ellipsis")
        with ui.row().classes("items-center q-gutter-xs shrink-0"):
            loader_classes = (
                "bg-amber-400 text-slate-950 font-bold"
                if active_path == "/"
                else "bg-white text-slate-900 font-medium"
            )
            setup_classes = (
                "bg-amber-400 text-slate-950 font-bold"
                if active_path == "/setup"
                else "bg-white text-slate-900 font-medium"
            )
            ui.button(
                "1. Loader",
                on_click=lambda: ui.navigate.to("/"),
                icon="upload_file",
            ).props("dense unelevated").classes(loader_classes)
            ui.button(
                "2. Setup",
                on_click=lambda: ui.navigate.to("/setup"),
                icon="school",
            ).props("dense unelevated").classes(setup_classes)


@ui.page("/")
def index_page() -> None:
    """Serve the unified loader, chapter scanner, and grounding page."""
    shared_header("/")
    with ui.column().classes("w-full max-w-2xl mx-auto q-pa-sm sm:q-pa-md"):
        render_loader_page(
            upload_dir=UPLOAD_DIR,
            output_dir=OUTPUT_DIR,
            stop_words_dir=STOP_WORDS_DIR,
            txt_dir=TXT_DIR,
        )


@ui.page("/setup")
def setup_page() -> None:
    """Serve user login, chapter mastery selection, two-stage enrichment, and radial matching."""
    shared_header("/setup")
    with ui.column().classes("w-full max-w-3xl mx-auto q-pa-sm sm:q-pa-md"):
        render_setup_page(
            output_dir=OUTPUT_DIR,
            users_dir=USERS_DIR,
            txt_dir=TXT_DIR,
        )


def main() -> None:
    """Ensure required directories exist, print access URLs, and start NiceGUI."""
    for folder in (UPLOAD_DIR, TXT_DIR, OUTPUT_DIR, STOP_WORDS_DIR, USERS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    local_ip = get_local_ip()
    print(f"Desktop UI : http://localhost:{PORT}  (Setup: http://localhost:{PORT}/setup)")
    print(f"Phone UI   : http://{local_ip}:{PORT}  (Setup: http://{local_ip}:{PORT}/setup)")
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