"""Page 2 (Training Session Setup): User Auth, Word Selection, and Ollama Enrichment."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from nicegui import events, ui

from extractor import parse_edited_json_payload
from trainer_engine import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    PRIMARY_POS_CATEGORIES,
    authenticate_or_create_user,
    check_ollama_connection,
    enrich_chapter_selected_words,
    get_chapter_category_counts,
    save_json_file,
    select_training_words,
)


def _list_chapter_json_files(output_dir: Path) -> list[str]:
    """Return sorted chapter JSON filenames from output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preferred = sorted(
        p.name for p in output_dir.iterdir() if p.is_file() and p.name.endswith("_chapters.json")
    )
    if preferred:
        return preferred
    return sorted(
        p.name for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"
    )


async def _read_upload_bytes(e: events.UploadEventArguments) -> tuple[str, bytes]:
    """Read filename and raw bytes from a NiceGUI upload event across versions."""
    if hasattr(e, "file") and e.file is not None:
        filename = Path(e.file.name).name
        data = await e.file.read()
        return filename, data

    filename = Path(getattr(e, "name", "chapters.json")).name
    content = getattr(e, "content", None)
    if content is None:
        raise ValueError("Upload event did not contain file content.")
    raw = content.read()
    data = await raw if asyncio.iscoroutine(raw) else raw
    return filename, data


def render_setup_page(
    output_dir: Path,
    users_dir: Path,
) -> None:
    """Render Page 2: User Login/Creation, Word Selection Setup, and Ollama Generation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    users_dir.mkdir(parents=True, exist_ok=True)

    state = ui.context.client.storage
    state.setdefault("current_user", "")
    state.setdefault("user_data", {})
    state.setdefault("user_json_path", "")

    state.setdefault("setup_chapter_json_path", state.get("chapter_json_path", ""))
    state.setdefault("setup_chapter_data", {})
    state.setdefault("setup_selected_chapter", "")
    state.setdefault("setup_selected_words", {})
    state.setdefault("setup_session_items", [])

    state.setdefault("ollama_url", DEFAULT_OLLAMA_URL)
    state.setdefault("ollama_model", DEFAULT_OLLAMA_MODEL)

    # =========================================================================
    # REUSABLE JSON POPUP EDITOR (Inspect/edit user progress or enriched chapter JSON)
    # =========================================================================
    state.setdefault("p2_popup_target", "setup_chapter_data")
    state.setdefault("p2_popup_path", "setup_chapter_json_path")

    with ui.dialog() as json_dialog, ui.card().classes("w-full max-w-3xl q-pa-md"):
        popup_title = ui.label("JSON Inspector & Editor").classes("text-h6 font-bold")
        popup_meta = ui.label("").classes("text-caption text-grey-7 q-mb-xs")

        with ui.scroll_area().classes("w-full h-96 border rounded q-pa-xs"):
            json_editor = ui.textarea(
                label="Editable JSON",
                value="{}",
            ).props("autogrow outlined").classes("w-full font-mono text-xs")

        async def save_popup_json() -> None:
            try:
                updated = parse_edited_json_payload(json_editor.value or "{}")
                target_key = state.get("p2_popup_target", "setup_chapter_data")
                path_key = state.get("p2_popup_path", "setup_chapter_json_path")
                state[target_key] = updated

                path_str = state.get(path_key, "")
                if path_str:
                    await asyncio.to_thread(save_json_file, updated, path_str)
                    ui.notify(f"Saved {Path(path_str).name}", type="positive")
                if target_key == "setup_chapter_data":
                    refresh_chapter_controls()
                json_dialog.close()
            except Exception as exc:
                ui.notify(f"Invalid JSON: {exc}", type="negative")

        def download_popup_json() -> None:
            path_str = state.get(state.get("p2_popup_path", ""), "")
            if path_str and Path(path_str).exists():
                ui.download(path_str)
            else:
                ui.notify("No saved file found to download.", type="warning")

        with ui.row().classes("w-full justify-end q-mt-md q-gutter-sm"):
            ui.button("Download JSON", on_click=download_popup_json, icon="download").props("outline")
            ui.button("Close", on_click=json_dialog.close).props("flat")
            ui.button("Save Changes", on_click=save_popup_json, icon="save").props("color=primary")

    def open_popup(title: str, state_key: str, path_key: str) -> None:
        payload = state.get(state_key)
        if not payload:
            ui.notify(f"No data loaded for '{title}' yet.", type="warning")
            return
        state["p2_popup_target"] = state_key
        state["p2_popup_path"] = path_key
        file_name = Path(state.get(path_key) or "unsaved.json").name
        popup_title.set_text(f"JSON Editor — {title}")
        popup_meta.set_text(f"File: {file_name}")
        json_editor.value = json.dumps(payload, ensure_ascii=False, indent=2)
        json_editor.update()
        json_dialog.open()

    ui.label("Page 2 — Training Session Setup").classes("text-h5 font-bold")
    ui.label(
        "Sign in to track word & lemma mastery, pick your chapter word quotas, and generate Ollama details & sentences."
    ).classes("text-body2 text-grey-7 q-mb-md")

    # =========================================================================
    # SECTION 1 & 2: USER LOGIN / REGISTER & PROGRESS JSON
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("1. User Profile & Progress Tracking").classes("text-subtitle1 font-bold q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            username_input = ui.input(
                label="Username",
                value=state.get("current_user", ""),
            ).classes("col")
            password_input = ui.input(
                label="Password",
                password=True,
                password_toggle_button=True,
            ).classes("col")

        user_status = ui.label(
            f"Logged in as: {state['current_user']} ({Path(state['user_json_path']).name})"
            if state.get("current_user")
            else "Not signed in. Enter username & password to load or create users/<username>_progress.json."
        ).classes("text-body2 text-grey-8 q-mt-xs")

        async def handle_user_login() -> None:
            uname = str(username_input.value or "").strip()
            pwd = str(password_input.value or "")
            if not uname or not pwd:
                ui.notify("Please enter both username and password.", type="warning")
                return

            try:
                user_path, user_data, created = await asyncio.to_thread(
                    authenticate_or_create_user,
                    users_dir,
                    uname,
                    pwd,
                    True,
                )
                state["current_user"] = user_data["username"]
                state["user_data"] = user_data
                state["user_json_path"] = str(user_path)

                surf_count = len(user_data.get("surface_words", {}))
                lemma_count = len(user_data.get("lemmas", {}))
                action_word = "Created new profile" if created else "Loaded profile"
                user_status.set_text(
                    f"{action_word}: '{user_data['username']}' -> {user_path.name} "
                    f"(tracked surface words: {surf_count}, lemmas: {lemma_count})"
                )
                update_selection_preview()
                ui.notify(f"{action_word} '{user_data['username']}'!", type="positive")
            except PermissionError as exc:
                user_status.set_text(str(exc))
                ui.notify(str(exc), type="negative")
            except Exception as exc:
                user_status.set_text(f"User error: {exc}")
                ui.notify(f"Failed: {exc}", type="negative")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button(
                "Load or Create User",
                on_click=handle_user_login,
                icon="person",
            ).props("color=primary").classes("col")
            ui.button(
                "Inspect User JSON",
                on_click=lambda: open_popup("User Progress JSON", "user_data", "user_json_path"),
                icon="code",
            ).props("outline").classes("col")

    # =========================================================================
    # SECTION 3: CHAPTER & WORD QUOTA SETUP (Dynamic Max Bounds)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("2. Session Words & Sentence Count Setup").classes("text-subtitle1 font-bold q-mb-xs")

        chapter_files = _list_chapter_json_files(output_dir)
        initial_chap_file = (
            Path(state["setup_chapter_json_path"]).name
            if state.get("setup_chapter_json_path")
            and Path(state["setup_chapter_json_path"]).name in chapter_files
            else (chapter_files[0] if chapter_files else None)
        )

        with ui.row().classes("w-full items-center q-gutter-sm"):
            chapter_file_select = ui.select(
                options=chapter_files,
                value=initial_chap_file,
                label="Select Chapter JSON from output_json/",
            ).classes("col")

            ui.button(
                icon="refresh",
                on_click=lambda: _reload_chapter_file_list(),
            ).props("flat round").tooltip("Refresh file list")

        async def handle_chapter_json_upload(e: events.UploadEventArguments) -> None:
            try:
                filename, raw_bytes = await _read_upload_bytes(e)
                if Path(filename).suffix.lower() != ".json":
                    ui.notify("Please upload a .json file.", type="warning")
                    return
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(parsed, dict) or not parsed:
                    raise ValueError("Uploaded JSON must be a non-empty chapter dictionary.")

                dest = output_dir / Path(filename).name
                await asyncio.to_thread(save_json_file, parsed, dest)
                _reload_chapter_file_list(select_name=dest.name)
                await load_selected_chapter_json(dest)
                ui.notify(f"Loaded {dest.name}", type="positive")
            except Exception as exc:
                ui.notify(f"Chapter JSON upload error: {exc}", type="negative")

        ui.upload(
            label="Or Upload Chapter JSON (*_chapters.json)",
            on_upload=handle_chapter_json_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full q-mt-xs")

        chapter_select = ui.select(
            options=[],
            label="Target Chapter",
        ).classes("w-full q-mt-sm")

        category_inputs: dict[str, ui.number] = {}
        category_inputs_container = ui.column().classes("w-full q-gutter-xs q-mt-xs")

        sentences_per_word_input = ui.number(
            label="3c. Sentences to generate per word",
            value=2,
            min=1,
            max=10,
            step=1,
        ).classes("w-full q-mt-sm")

        selection_preview_label = ui.label(
            "Load a chapter JSON to see available word counts and selected targets."
        ).classes("text-body2 text-grey-8 q-mt-xs")

        def update_selection_preview() -> None:
            """Compute and preview the exact words chosen under priority rules."""
            chap_data = state.get("setup_chapter_data") or {}
            chap_name = chapter_select.value
            if not chap_data or not chap_name or chap_name not in chap_data:
                state["setup_selected_words"] = {}
                selection_preview_label.set_text("Select a valid chapter to preview training words.")
                return

            quotas = {
                cat: int(inp.value or 0)
                for cat, inp in category_inputs.items()
            }
            user_data = state.get("user_data") or {}
            selected = select_training_words(
                chapter_data=chap_data,
                chapter_name=chap_name,
                category_quotas=quotas,
                user_data=user_data,
            )
            state["setup_selected_words"] = selected

            total_words = sum(len(items) for items in selected.values())
            spw = max(1, int(sentences_per_word_input.value or 1))
            total_sentences = total_words * spw

            summary_parts = [
                f"{cat}: {', '.join(x['word'] for x in items)}"
                for cat, items in selected.items()
                if items
            ]
            preview_body = " | ".join(summary_parts) if summary_parts else "None (increase counts above 0)"
            selection_preview_label.set_text(
                f"Selected {total_words} word(s) ({total_sentences} total sentences): {preview_body}"
            )

        sentences_per_word_input.on_value_change(lambda _: update_selection_preview())

        def refresh_chapter_controls() -> None:
            """Rebuild numeric quota inputs with `max` clamped to available words in the chapter."""
            chap_data = state.get("setup_chapter_data") or {}
            chap_name = chapter_select.value
            category_inputs_container.clear()
            category_inputs.clear()

            if not chap_data or not chap_name or chap_name not in chap_data:
                update_selection_preview()
                return

            state["setup_selected_chapter"] = chap_name
            cat_counts = get_chapter_category_counts(chap_data, chap_name)

            # Order primary POS categories first, followed by any remaining categories in the JSON.
            ordered_cats = [c for c in PRIMARY_POS_CATEGORIES if c in cat_counts] + [
                c for c in sorted(cat_counts.keys()) if c not in PRIMARY_POS_CATEGORIES
            ]

            with category_inputs_container:
                if not ordered_cats:
                    ui.label("No word categories found in this chapter.").classes("text-caption text-warning")
                for cat in ordered_cats:
                    avail = cat_counts[cat]
                    default_val = min(3, avail) if cat in PRIMARY_POS_CATEGORIES else 0

                    def _on_quota_change(
                        e: events.ValueChangeEventArguments,
                        max_allowed: int = avail,
                    ) -> None:
                        val = int(e.value or 0)
                        if val > max_allowed:
                            e.sender.value = max_allowed
                            e.sender.update()
                        elif val < 0:
                            e.sender.value = 0
                            e.sender.update()
                        update_selection_preview()

                    num_box = ui.number(
                        label=f"{cat.capitalize()} (available: {avail})",
                        value=default_val,
                        min=0,
                        max=avail,
                        step=1,
                        on_change=_on_quota_change,
                    ).classes("w-full")
                    category_inputs[cat] = num_box

            update_selection_preview()

        chapter_select.on_value_change(lambda _: refresh_chapter_controls())

        async def load_selected_chapter_json(file_path: Path) -> None:
            if not file_path.exists():
                return
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Chapter JSON must be a dictionary.")

            state["setup_chapter_json_path"] = str(file_path)
            state["setup_chapter_data"] = data
            chap_names = list(data.keys())
            chapter_select.options = chap_names
            chapter_select.value = chap_names[0] if chap_names else None
            chapter_select.update()
            refresh_chapter_controls()

        def _reload_chapter_file_list(select_name: str | None = None) -> None:
            files = _list_chapter_json_files(output_dir)
            chapter_file_select.options = files
            if select_name and select_name in files:
                chapter_file_select.value = select_name
            elif files and chapter_file_select.value not in files:
                chapter_file_select.value = files[0]
            chapter_file_select.update()

        async def _on_chapter_file_dropdown(e: events.ValueChangeEventArguments) -> None:
            if e.value:
                await load_selected_chapter_json(output_dir / str(e.value))

        chapter_file_select.on_value_change(_on_chapter_file_dropdown)

    # =========================================================================
    # SECTION 4 & 5: OLLAMA ENRICHMENT & SENTENCE GENERATION
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("3. Ollama Lemma Details & Sentence Generation").classes("text-subtitle1 font-bold q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            ollama_url_input = ui.input(
                label="Ollama Base URL",
                value=state.get("ollama_url", DEFAULT_OLLAMA_URL),
                on_change=lambda e: state.update({"ollama_url": str(e.value or DEFAULT_OLLAMA_URL)}),
            ).classes("col")

            ollama_model_input = ui.input(
                label="Ollama Model",
                value=state.get("ollama_model", DEFAULT_OLLAMA_MODEL),
                on_change=lambda e: state.update({"ollama_model": str(e.value or DEFAULT_OLLAMA_MODEL)}),
            ).classes("col")

        force_regen_switch = ui.switch(
            "Force re-generate words that already have Ollama details",
            value=False,
        ).classes("q-mt-xs")

        ollama_status = ui.label("Ready to generate lemma details and training sentences.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )
        ollama_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs hidden")
        ollama_metrics = ui.label("").classes("text-caption text-grey-7 q-mt-xs")
        ollama_spinner = ui.spinner("dots", size="md").classes("hidden")

        async def test_ollama() -> None:
            url = str(ollama_url_input.value or DEFAULT_OLLAMA_URL).strip()
            try:
                models = await asyncio.to_thread(check_ollama_connection, url)
                msg = f"Connected to Ollama. Installed models: {', '.join(models) or 'none'}"
                ollama_status.set_text(msg)
                ui.notify("Ollama connection OK!", type="positive")
            except Exception as exc:
                ollama_status.set_text(str(exc))
                ui.notify(str(exc), type="negative")

        async def run_ollama_generation() -> None:
            chap_data = state.get("setup_chapter_data") or {}
            chap_name = state.get("setup_selected_chapter", "")
            selected_by_cat = state.get("setup_selected_words") or {}
            chap_path_str = state.get("setup_chapter_json_path", "")

            if not chap_data or not chap_name or not chap_path_str:
                ui.notify("Please load a chapter JSON first.", type="warning")
                return

            total_selected = sum(len(v) for v in selected_by_cat.values())
            if total_selected == 0:
                ui.notify("Select at least 1 word in Section 2 before generating.", type="warning")
                return

            client = ui.context.client
            model_name = str(ollama_model_input.value or DEFAULT_OLLAMA_MODEL).strip()
            base_url = str(ollama_url_input.value or DEFAULT_OLLAMA_URL).strip()
            spw = max(1, int(sentences_per_word_input.value or 2))

            generate_btn.disable()
            ollama_spinner.classes(remove="hidden")
            ollama_progress.classes(remove="hidden")
            ollama_progress.value = 0.0
            ollama_metrics.set_text("Contacting Ollama...")
            ollama_status.set_text(f"Generating details & {spw} sentence(s)/word with '{model_name}'...")

            def _format_eta(seconds: float | None) -> str:
                if seconds is None:
                    return "calculating..."
                secs = max(0, int(round(seconds)))
                if secs < 60:
                    return f"{secs}s"
                mins, rem_secs = divmod(secs, 60)
                return f"{mins}m {rem_secs:02d}s"

            def _on_ollama_progress(
                done: int, total: int, speed: float, eta: float | None, current_word: str
            ) -> None:
                ratio = (done / total) if total > 0 else 1.0
                metrics_text = (
                    f"{done}/{total} words ({ratio * 100:.0f}%) | "
                    f"Last: '{current_word}' | "
                    f"Speed: {speed:.2f} words/s | "
                    f"ETA: {_format_eta(eta)}"
                )

                def _apply() -> None:
                    ollama_progress.value = min(max(ratio, 0.0), 1.0)
                    ollama_metrics.set_text(metrics_text)

                with client:
                    _apply()

            try:
                updated_chap_data, session_items = await asyncio.to_thread(
                    enrich_chapter_selected_words,
                    chap_data,
                    chap_name,
                    selected_by_cat,
                    spw,
                    state.get("user_data") or {},
                    model_name,
                    base_url,
                    bool(force_regen_switch.value),
                    _on_ollama_progress,
                )

                await asyncio.to_thread(save_json_file, updated_chap_data, chap_path_str)
                state["setup_chapter_data"] = updated_chap_data
                state["setup_session_items"] = session_items

                ollama_progress.value = 1.0
                ollama_status.set_text(
                    f"Enriched {len(session_items)} word(s) in '{chap_name}' and saved to {Path(chap_path_str).name}."
                )
                ollama_metrics.set_text(
                    f"Done ({len(session_items)} words, {len(session_items) * spw} bilingual sentences)."
                )
                ui.notify("Ollama enrichment & sentences saved to chapter JSON!", type="positive")
            except Exception as exc:
                ollama_status.set_text(f"Ollama error: {exc}")
                ollama_metrics.set_text("")
                ui.notify(f"Generation failed: {exc}", type="negative")
            finally:
                ollama_spinner.classes(add="hidden")
                generate_btn.enable()

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Test Ollama", on_click=test_ollama, icon="wifi_tethering").props("outline").classes("col")
            generate_btn = ui.button(
                "Generate Details & Sentences",
                on_click=run_ollama_generation,
                icon="auto_awesome",
            ).props("color=primary").classes("col")

        ui.button(
            "Inspect Enriched Chapter JSON (Popup Editor)",
            on_click=lambda: open_popup(
                "Enriched Chapter JSON",
                "setup_chapter_data",
                "setup_chapter_json_path",
            ),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")

    # Auto-load the initial chapter JSON on page open if one exists.
    if initial_chap_file:
        ui.timer(
            0.1,
            lambda: asyncio.create_task(load_selected_chapter_json(output_dir / initial_chap_file)),
            once=True,
        )