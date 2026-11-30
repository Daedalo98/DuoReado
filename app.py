"""Main NiceGUI entry point serving the app to the laptop and connected phone."""

from __future__ import annotations

import socket
from pathlib import Path

from nicegui import ui

from page_01_loader import render_loader_page
from page_02_setup import render_setup_page

# Project directory layout on the laptop.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "jsons"
STOP_WORDS_DIR = DATA_DIR / "granted"
USERS_DIR = DATA_DIR / "users"

HOST = "0.0.0.0"  # Accessible from phone on same network/hotspot or via USB port forwarding.
PORT = 8000


def get_local_ip() -> str:
    """Detect the laptop's local IPv4 address for phone browser access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def shared_header() -> None:
    """Render a consistent top bar across pages."""
    with ui.header().classes("items-center justify-between q-px-md"):
        ui.label("Word Indexer").classes("text-h6 font-bold")
        with ui.row().classes("q-gutter-xs"):
            ui.button("Data Loader", on_click=lambda: ui.navigate.to("/")).props("flat color=white")
            ui.button("Session Setup", on_click=lambda: ui.navigate.to("/setup")).props("flat color=white")


@ui.page("/")
def index_page() -> None:
    """Route for Page 1 (Data Loader)."""
    shared_header()
    with ui.column().classes("w-full max-w-2xl mx-auto q-pa-md"):
        render_loader_page(
            upload_dir=UPLOAD_DIR,
            output_dir=OUTPUT_DIR,
            stop_words_dir=STOP_WORDS_DIR,
        )


@ui.page("/setup")
def setup_page() -> None:
    """Route for Page 2 (Training Session Setup)."""
    shared_header()
    with ui.column().classes("w-full max-w-2xl mx-auto q-pa-md"):
        render_setup_page(
            output_dir=OUTPUT_DIR,
            users_dir=USERS_DIR,
        )

def main() -> None:
    """Create required folders, print access URLs, and start the NiceGUI server."""
    for folder in (UPLOAD_DIR, OUTPUT_DIR, STOP_WORDS_DIR, USERS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    local_ip = get_local_ip()
    print(f"Laptop UI: http://localhost:{PORT}")
    print(f"Phone UI (same network / USB hotspot): http://{local_ip}:{PORT}")
    print(f"Android USB reverse option: adb reverse tcp:{PORT} tcp:{PORT} -> http://localhost:{PORT}")

    ui.run(
        host=HOST,
        port=PORT,
        title="Word Indexer",
        reload=False,
        storage_secret="change-this-local-secret",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()