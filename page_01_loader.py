"""Page 1 (Data Loader): 4-step pipeline with structural JSON filter and editable JSON popup."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from nicegui import events, ui

from extractor import (
    LANGUAGE_CONFIGS,
    build_categorized_chapter_index,
    build_chapter_first_appearance_index,
    derive_chapter_ranges_from_starts,
    extract_ordered_locators,
    filter_word_index,
    load_structural_words,
    parse_edited_json_payload,
    parse_edited_word_index_json,
    process_document_to_json,
    resolve_locator_input,
    save_chapter_index_json,
    save_word_index_json,
    supported_extensions,
)

def _allowed_extensions_set() -> set[str]:
    """Return normalized lowercase extensions supported by the extractor."""
    return {ext.lower() for ext in supported_extensions()}


def _accept_attr_string() -> str:
    """Build the HTML `accept` attribute string from supported extensions."""
    return ",".join(sorted(_allowed_extensions_set()))


async def _read_upload_payload(e: events.UploadEventArguments) -> tuple[str, bytes]:
    """Read filename and raw bytes from a NiceGUI upload event across versions."""
    if hasattr(e, "file") and e.file is not None:
        filename = Path(e.file.name).name
        data = await e.file.read()
        return filename, data

    filename = Path(getattr(e, "name", "uploaded_file")).name
    content = getattr(e, "content", None)
    if content is None:
        raise ValueError("Upload event did not contain file content.")
    raw = content.read()
    data = await raw if asyncio.iscoroutine(raw) else raw
    return filename, data


def render_loader_page(
    upload_dir: Path,
    output_dir: Path,
    stop_words_dir: Path,
) -> None:
    """Render the 4-step Data Loader UI: 1. File Select, 2. Extract, 3. Filter, 4. Render Popup."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_words_dir.mkdir(parents=True, exist_ok=True)

    # Isolate per-browser/session state (phone and laptop each get their own session).
    state = ui.context.client.storage
    state.setdefault("selected_file", "")
    state.setdefault("selected_filter_file", "")

    state.setdefault("save_prejson_txt", True)
    state.setdefault("prejson_txt_path", "")

    state.setdefault("extracted_index", {})
    state.setdefault("active_index", {})
    state.setdefault("active_json_path", "")
    state.setdefault("is_filtered", False)

    state.setdefault("chapter_splits", [])
    state.setdefault("chapter_index", {})
    state.setdefault("chapter_json_path", "")

    # REUSABLE POPUP EDITOR (Available for every JSON-producing section)
    state.setdefault("popup_target_key", "active_index")
    state.setdefault("popup_path_key", "active_json_path")

    state.setdefault("doc_lang", "es")
    state.setdefault("cleanup_mode", "safe_ocr")

    with ui.dialog() as json_dialog, ui.card().classes("w-full max-w-3xl q-pa-md"):
        popup_title = ui.label("JSON Inspector & Editor").classes("text-h6 font-bold")
        popup_meta = ui.label("").classes("text-caption text-grey-7 q-mb-xs")

        max_popup_entries = ui.number(
            label="Max top-level entries to show (0 = all)",
            value=0,
            min=0,
            max=100000,
            step=1,
        ).classes("w-full q-mb-xs")

        with ui.scroll_area().classes("w-full h-96 border rounded q-pa-xs"):
            json_editor = ui.textarea(
                label="Editable JSON",
                value="{}",
            ).props("autogrow outlined").classes("w-full font-mono text-xs")

        def _format_any_json(payload: object, limit: int) -> str:
            """Format a dict or list for the popup editor, optionally slicing top-level entries."""
            if isinstance(payload, dict) and limit > 0:
                sliced = {k: payload[k] for k in list(payload.keys())[:limit]}
                return json.dumps(sliced, ensure_ascii=False, indent=2)
            if isinstance(payload, list) and limit > 0:
                return json.dumps(payload[:limit], ensure_ascii=False, indent=2)
            return json.dumps(payload, ensure_ascii=False, indent=2)

        def reload_popup_content() -> None:
            """Refresh textarea text when opening or changing entry limit."""
            target_key = state.get("popup_target_key", "active_index")
            data = state.get(target_key)
            limit = int(max_popup_entries.value or 0)
            json_editor.value = _format_any_json(data, limit)
            json_editor.update()

        max_popup_entries.on_value_change(lambda _: reload_popup_content())

        async def save_popup_edits() -> None:
            """Save edited JSON back to its source state key and corresponding .json file."""
            try:
                updated_payload = parse_edited_json_payload(json_editor.value or "{}")
                target_key = state.get("popup_target_key", "active_index")
                path_key = state.get("popup_path_key", "active_json_path")

                # If user kept all entries (limit == 0), replace directly; if sliced, merge keys in dict.
                limit = int(max_popup_entries.value or 0)
                existing = state.get(target_key)
                if limit > 0 and isinstance(existing, dict) and isinstance(updated_payload, dict):
                    merged = dict(existing)
                    for k in list(existing.keys())[:limit]:
                        merged.pop(k, None)
                    merged.update(updated_payload)
                    final_payload: object = merged
                else:
                    final_payload = updated_payload

                state[target_key] = final_payload

                # Keep active_index synced when editing extracted_index directly.
                if target_key == "extracted_index" and not state.get("is_filtered"):
                    state["active_index"] = final_payload

                file_path_str = state.get(path_key, "")
                if file_path_str:
                    out_file = Path(file_path_str)
                else:
                    stem = Path(state.get("selected_file") or "document").stem
                    out_file = output_dir / f"{stem}_{target_key}.json"
                    state[path_key] = str(out_file)

                await asyncio.to_thread(save_word_index_json, final_payload, out_file)
                ui.notify(f"Saved JSON to {out_file.name}", type="positive")
                json_dialog.close()
            except Exception as exc:
                ui.notify(f"Invalid JSON: {exc}", type="negative")

        def download_popup_json() -> None:
            """Download the JSON file linked to the current popup target."""
            path_key = state.get("popup_path_key", "active_json_path")
            file_path_str = state.get(path_key, "")
            if file_path_str and Path(file_path_str).exists():
                ui.download(file_path_str)
            else:
                ui.notify("No saved JSON file found for this section yet.", type="warning")

        with ui.row().classes("w-full justify-end q-mt-md q-gutter-sm"):
            ui.button("Download JSON", on_click=download_popup_json, icon="download").props("outline")
            ui.button("Close", on_click=json_dialog.close).props("flat")
            ui.button("Save Changes", on_click=save_popup_edits, icon="save").props("color=primary")

    def open_json_popup(
        section_label: str,
        state_key: str,
        path_state_key: str,
    ) -> None:
        """Open the shared JSON popup editor for any specific JSON-producing section."""
        payload = state.get(state_key)
        if not payload:
            ui.notify(f"No JSON generated for '{section_label}' yet.", type="warning")
            return

        state["popup_target_key"] = state_key
        state["popup_path_key"] = path_state_key
        max_popup_entries.value = 0

        file_name = Path(state.get(path_state_key) or "unsaved.json").name
        entry_count = len(payload) if isinstance(payload, (dict, list)) else 1
        popup_title.set_text(f"JSON Popup Editor — {section_label}")
        popup_meta.set_text(f"Entries: {entry_count} | File: {file_name}")

        reload_popup_content()
        json_dialog.open()

    ui.label("Page 1 — Data Loader Pipeline").classes("text-h5 font-bold")
    ui.label(
        "Follow steps 1 → 2 → 3 → 4, or jump straight from Step 2 to Step 4 to inspect/edit JSON."
    ).classes("text-body2 text-grey-7 q-mb-md")

    # =========================================================================
    # STEP 1: File Select (Unified pipeline for phone and laptop)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 1 — File Select").classes("text-subtitle1 font-bold q-mb-xs")

        initial_selected = state.get("selected_file", "")
        selected_label = ui.label(
            f"Selected file: {Path(initial_selected).name}" if initial_selected else "Selected file: None"
        ).classes("text-body2 text-grey-8 q-mt-xs break-all")

        async def handle_file_select(e: events.UploadEventArguments) -> None:
            """Stage a file selected from either the phone or laptop browser."""
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                staged_path = upload_dir / filename
                ext = staged_path.suffix.lower()

                if ext not in _allowed_extensions_set():
                    ui.notify(
                        f"Unsupported extension '{ext}'. Allowed: {', '.join(sorted(_allowed_extensions_set()))}",
                        type="warning",
                    )
                    return

                staged_path.write_bytes(raw_bytes)
                state["selected_file"] = str(staged_path)
                # Reset downstream index & chapter state when a new source file is uploaded.
                state["extracted_index"] = {}
                state["active_index"] = {}
                state["active_json_path"] = ""
                state["is_filtered"] = False
                state["chapter_splits"] = []

                selected_label.set_text(f"Selected file: {staged_path.name} ({staged_path})")
                ui.notify(f"File uploaded: {staged_path.name}. Extracting to JSON...", type="info")

                # Directly extract to JSON upon upload instead of waiting for a separate button click.
                await _execute_extraction(staged_path)

            except Exception as exc:
                ui.notify(f"File selection error: {exc}", type="negative")

        lang_options = {code: cfg["label"] for code, cfg in LANGUAGE_CONFIGS.items()}
        with ui.row().classes("w-full items-center q-gutter-sm q-mb-xs"):
            lang_select = ui.select(
                options=lang_options,
                value=state.get("doc_lang", "es"),
                label="Document Language (for cleanup & spaCy)",
                on_change=lambda e: state.update({"doc_lang": e.value}),
            ).classes("col")

            cleanup_toggle = ui.toggle(
                options={
                    "off": "Raw Text",
                    "safe_ocr": "Safe Autocorrect",
                    "aggressive": "Full Autocorrect",
                },
                value=state.get("cleanup_mode", "safe_ocr"),
                on_change=lambda e: state.update({"cleanup_mode": e.value}),
            ).props("no-caps")

            save_txt_switch = ui.switch(
                "Save pre-JSON text as .txt file",
                value=bool(state.get("save_prejson_txt", True)),
                on_change=lambda e: state.update({"save_prejson_txt": bool(e.value)}),
            ).classes("q-mt-xs")

        ui.upload(
            label="Select Source File (Phone or Laptop)",
            on_upload=handle_file_select,
            auto_upload=True,
            max_files=1,
        ).props(f"accept={_accept_attr_string()}").classes("w-full")

    # =========================================================================
    # STEP 2: Extract to JSON
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 2 — Extract to JSON").classes("text-subtitle1 font-bold q-mb-xs")

        step2_status = ui.label("Waiting for Step 1 file selection.").classes("text-body2 text-grey-8")
        step2_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs hidden")
        step2_metrics = ui.label("").classes("text-caption text-grey-7 q-mt-xs")
        step2_spinner = ui.spinner("dots", size="md").classes("hidden")

        async def _execute_extraction(src_path: Path) -> None:
            """Run document-to-JSON extraction with live progress bar, speed, and ETA."""
            client = ui.context.client
            extract_btn.disable()
            step2_spinner.classes(remove="hidden")
            step2_progress.classes(remove="hidden")
            step2_progress.value = 0.0
            step2_metrics.set_text("Preparing segments...")
            step2_status.set_text(f"Extracting '{src_path.name}' to JSON...")

            def _format_eta(seconds: float | None) -> str:
                if seconds is None:
                    return "calculating..."
                secs = max(0, int(round(seconds)))
                if secs < 60:
                    return f"{secs}s"
                mins, rem_secs = divmod(secs, 60)
                return f"{mins}m {rem_secs:02d}s"

            def _on_progress(done: int, total: int, speed: float, eta: float | None) -> None:
                ratio = (done / total) if total > 0 else 1.0
                metrics_text = (
                    f"{done}/{total} segments ({ratio * 100:.0f}%) | "
                    f"Speed: {speed:.1f} seg/s | "
                    f"ETA: {_format_eta(eta)}"
                )

                def _apply_ui_update() -> None:
                    step2_progress.value = min(max(ratio, 0.0), 1.0)
                    step2_metrics.set_text(metrics_text)

                # Marshal background-thread callback safely into NiceGUI's client context.
                with client:
                    _apply_ui_update()

            try:
                should_save_txt = bool(state.get("save_prejson_txt", True))
                out_path, word_index = await asyncio.to_thread(
                    process_document_to_json,
                    src_path,
                    output_dir,
                    None,
                    state.get("cleanup_mode", "safe_ocr"),
                    state.get("doc_lang", "es"),
                    _on_progress,
                    should_save_txt,
                    output_dir,
                )
                txt_path = output_dir / f"{src_path.stem}_prejson.txt"
                state["prejson_txt_path"] = str(txt_path) if should_save_txt else ""

                state["extracted_index"] = word_index
                state["active_index"] = word_index
                state["active_json_path"] = str(out_path)
                state["is_filtered"] = False
                state["chapter_splits"] = []  # Clear previous document's chapter rules

                total_occurrences = sum(len(locs) for locs in word_index.values())
                txt_note = f" | TXT: {txt_path.name}" if should_save_txt else ""
                step2_progress.value = 1.0
                step2_status.set_text(
                    f"Extracted {len(word_index)} unique words ({total_occurrences} occurrences) -> {out_path.name}{txt_note}"
                )

                step2_metrics.set_text(f"Completed ({len(word_index)} unique terms indexed).")

                # Refresh Manual Chapter Split locators immediately after extraction.
                rebuild_chapters_ui()
                ui.notify(f"Extracted JSON saved to {out_path.name}", type="positive")
            except Exception as exc:
                step2_status.set_text(f"Extraction error: {exc}")
                step2_metrics.set_text("")
                ui.notify(f"Extraction failed: {exc}", type="negative")
            finally:
                step2_spinner.classes(add="hidden")
                extract_btn.enable()


        async def run_step2_extract() -> None:
            """Re-run extraction on the currently selected source file if needed."""
            selected = state.get("selected_file", "")
            if not selected or not Path(selected).exists():
                ui.notify("Please upload a valid source file first.", type="warning")
                return
            await _execute_extraction(Path(selected))

        extract_btn = (
            ui.button("Re-extract to JSON", on_click=run_step2_extract, icon="refresh")
            .props("outline")
            .classes("w-full q-mt-xs")
        )

        ui.button(
            "Render JSON (Popup Editor)",
            on_click=lambda: open_json_popup("Step 2: Extracted Words", "extracted_index", "active_json_path"),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")

        ui.separator().classes("q-my-sm")
        ui.label("Or upload an already-extracted word index (.json):").classes(
            "text-caption text-grey-7"
        )

        async def handle_preextracted_json_upload(e: events.UploadEventArguments) -> None:
            """Validate an uploaded {word: [locations]} JSON and load it directly into Step 2."""
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                if Path(filename).suffix.lower() != ".json":
                    ui.notify("Please upload a valid .json file.", type="warning")
                    return

                raw_text = raw_bytes.decode("utf-8")
                # Strict structure check: {word: [locator1, locator2, ...]}
                word_index = parse_edited_word_index_json(raw_text)

                saved_path = output_dir / Path(filename).name
                await asyncio.to_thread(save_word_index_json, word_index, saved_path)

                # Sync all downstream state just like a normal Step 2 extraction.
                state["selected_file"] = str(saved_path)
                state["extracted_index"] = word_index
                state["active_index"] = word_index
                state["active_json_path"] = str(saved_path)
                state["is_filtered"] = False
                state["chapter_splits"] = []

                total_occurrences = sum(len(locs) for locs in word_index.values())
                step2_progress.classes(add="hidden")
                step2_metrics.set_text(
                    f"Loaded pre-extracted JSON ({len(word_index)} unique terms)."
                )
                step2_status.set_text(
                    f"Loaded {len(word_index)} unique words ({total_occurrences} occurrences) from {saved_path.name}"
                )
                step3_status.set_text(
                    "Ready: upload a structural words .json file to filter."
                )

                # Populate Manual Chapter Split with locators from the uploaded JSON.
                rebuild_chapters_ui()
                ui.notify(
                    f"Valid word-index JSON loaded ({len(word_index)} words).",
                    type="positive",
                )
            except json.JSONDecodeError as exc:
                step2_status.set_text(f"Invalid JSON syntax: {exc}")
                ui.notify(f"Invalid JSON syntax: {exc}", type="negative")
            except ValueError as exc:
                step2_status.set_text(f"JSON structure error: {exc}")
                ui.notify(f"Invalid word-index structure: {exc}", type="negative")
            except Exception as exc:
                step2_status.set_text(f"Upload error: {exc}")
                ui.notify(f"Failed to load JSON: {exc}", type="negative")

        ui.upload(
            label="Upload Pre-Extracted Word Index JSON",
            on_upload=handle_preextracted_json_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full q-mt-xs")

    # =========================================================================
    # STEP 3: Filter JSON (Same file-selection pipeline as Step 1)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 3 — Filter JSON (Structural Words)").classes("text-subtitle1 font-bold q-mb-xs")
        ui.label(
            "Select a structural words .json file from your phone or laptop to remove structural words."
        ).classes("text-caption text-grey-7 q-mb-xs")

        initial_filter = state.get("selected_filter_file", "")
        filter_selected_label = ui.label(
            f"Selected filter JSON: {Path(initial_filter).name}"
            if initial_filter
            else "Selected filter JSON: None"
        ).classes("text-body2 text-grey-8 q-mt-xs break-all")

        step3_status = ui.label(
            "Upload a structural words .json file to automatically filter the extracted index."
        ).classes("text-body2 text-grey-8 q-mt-xs")

        async def _execute_filter(filter_path: Path) -> None:
            """Filter `extracted_index` using `filter_path` and update `active_index` & chapter UI."""
            base_index: dict[str, list[str]] = state.get("extracted_index", {})
            if not base_index:
                step3_status.set_text(
                    f"Saved '{filter_path.name}'. Upload/extract a source document first to apply filtering."
                )
                ui.notify("Extract a source document first before filtering.", type="warning")
                return

            try:
                structural_words = await asyncio.to_thread(load_structural_words, filter_path)
                # Always filter from `extracted_index` so re-uploading a different stop-words JSON is clean.
                filtered_index, removed_count = filter_word_index(base_index, structural_words)

                src_name = Path(state.get("selected_file", "document")).stem
                filtered_path = output_dir / f"{src_name}_filtered.json"
                await asyncio.to_thread(save_word_index_json, filtered_index, filtered_path)

                state["active_index"] = filtered_index
                state["active_json_path"] = str(filtered_path)
                state["is_filtered"] = True

                step3_status.set_text(
                    f"Removed {removed_count} structural word(s) using '{filter_path.name}'. "
                    f"{len(filtered_index)} words remaining -> {filtered_path.name}"
                )

                # Keep Manual Chapter Split in sync with the newly filtered active index.
                rebuild_chapters_ui()
                ui.notify(f"Filtered out {removed_count} structural words.", type="positive")
            except Exception as exc:
                step3_status.set_text(f"Filter error: {exc}")
                ui.notify(f"Filtering failed: {exc}", type="negative")

        async def handle_filter_file_select(e: events.UploadEventArguments) -> None:
            """Stage a structural-words JSON and immediately apply filtering."""
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                staged_filter_path = stop_words_dir / filename

                if staged_filter_path.suffix.lower() != ".json":
                    ui.notify(
                        f"Unsupported filter file '{staged_filter_path.suffix}'. Please select a .json file.",
                        type="warning",
                    )
                    return

                staged_filter_path.write_bytes(raw_bytes)
                state["selected_filter_file"] = str(staged_filter_path)
                filter_selected_label.set_text(
                    f"Selected filter JSON: {staged_filter_path.name} ({staged_filter_path})"
                )

                # Immediately filter the word index upon structural JSON upload.
                await _execute_filter(staged_filter_path)
            except Exception as exc:
                ui.notify(f"Filter file selection error: {exc}", type="negative")

        ui.upload(
            label="Upload Structural Words JSON (Auto-Filters)",
            on_upload=handle_filter_file_select,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full")


        ui.button(
            "Render JSON (Popup Editor)",
            on_click=lambda: open_json_popup("Step 3: Filtered Words", "active_index", "active_json_path"),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")

    # =========================================================================
    # MANUAL CHAPTER SPLIT (Start-only chapters, explicit Set, full list view)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Manual Chapter Split").classes("text-subtitle1 font-bold q-mb-xs")
        ui.label(
            "Add chapters, set where each chapter starts (number 1..N or locator like 'page12'), "
            "and click Set. Each chapter runs until the next chapter's start or the end of the file."
        ).classes("text-caption text-grey-7 q-mb-sm")

        # Plain in-memory list for the current page session (avoids storage mutation quirks).
        chapters: list[dict[str, str]] = list(state.get("chapter_splits") or [])

        locator_info_label = ui.label("Run Step 2 first to load document locators.").classes(
            "text-caption text-grey-7"
        )
        computed_preview_label = ui.label("").classes("text-caption text-grey-8 q-mt-xs")
        chapters_container = ui.column().classes("w-full q-gutter-sm q-mt-xs")

        chapter_status = ui.label("No chapter JSON saved yet.").classes(
            "text-body2 text-grey-8 q-mt-sm"
        )
        chapter_progress = ui.linear_progress(value=0.0, show_value=False).classes(
            "w-full q-mt-xs hidden"
        )
        chapter_metrics = ui.label("").classes("text-caption text-grey-7 q-mt-xs")
        chapter_spinner = ui.spinner("dots", size="md").classes("hidden")

        chapter_download_btn = (
            ui.button("Download Chapter JSON", icon="download")
            .props("color=secondary")
            .classes("hidden q-mt-xs")
        )

        def _get_source_word_index() -> dict[str, list[str]]:
            """Use active (filtered/edited) index if available, otherwise extracted index."""
            active = state.get("active_index") or {}
            if active:
                return active
            return state.get("extracted_index") or {}

        def _update_bounds_preview(locators: list[str]) -> None:
            """Update the summary of computed start -> end bounds for all chapters."""
            if not locators or not chapters:
                computed_preview_label.set_text("")
                return
            ranges = derive_chapter_ranges_from_starts(chapters, locators)
            parts = [f"{r['name']}: {r['start']} → {r['end']}" for r in ranges]
            computed_preview_label.set_text("Bounds: " + " | ".join(parts))

        def rebuild_chapters_ui() -> None:
            """Render every chapter in `chapters` inside `chapters_container`."""
            nonlocal chapters
            source_index = _get_source_word_index()
            locators = extract_ordered_locators(source_index)

            chapters_container.clear()

            if not locators:
                locator_info_label.set_text("No locators available yet. Run Step 2 first.")
                computed_preview_label.set_text("")
                with chapters_container:
                    ui.label("Extract a document in Step 2 to define chapters.").classes(
                        "text-caption text-grey-6"
                    )
                return

            if not chapters:
                chapters = [{"name": "chapter 1", "start": locators[0]}]

            state["chapter_splits"] = [dict(c) for c in chapters]
            locator_info_label.set_text(
                f"Available locators: {len(locators)} ({locators[0]} … {locators[-1]}) | "
                f"Total chapters: {len(chapters)}"
            )

            with chapters_container:
                for idx, chap in enumerate(chapters):
                    chap_name = chap.get("name", f"chapter {idx + 1}")
                    chap_start = chap.get("start", locators[0])

                    with ui.card().classes("w-full q-pa-sm bg-grey-1"):
                        with ui.row().classes("w-full items-center q-gutter-xs"):
                            name_box = ui.input(
                                label=f"Chapter #{idx + 1} name",
                                value=chap_name,
                            ).classes("col")

                            def _save_name(e: events.ValueChangeEventArguments, i: int = idx) -> None:
                                if i < len(chapters):
                                    chapters[i]["name"] = str(e.value or "").strip() or f"chapter {i + 1}"
                                    state["chapter_splits"] = [dict(c) for c in chapters]
                                    _update_bounds_preview(locators)

                            #name_box.on_change(_save_name)
                            name_box.on_value_change(_save_name)

                            def _remove_chap(i: int = idx) -> None:
                                if len(chapters) <= 1:
                                    ui.notify("Keep at least one chapter.", type="warning")
                                    return
                                chapters.pop(i)
                                state["chapter_splits"] = [dict(c) for c in chapters]
                                rebuild_chapters_ui()

                            ui.button(
                                icon="delete",
                                on_click=_remove_chap,
                            ).props("flat round color=negative").tooltip("Delete chapter")

                        with ui.row().classes("w-full items-center q-gutter-xs q-mt-xs"):
                            start_box = ui.input(
                                label=f"Start (1–{len(locators)} or e.g. {locators[0]})",
                                value=chap_start,
                            ).classes("col")

                            def _apply_start(i: int = idx, box: ui.input = start_box) -> None:
                                resolved = resolve_locator_input(str(box.value or ""), locators)
                                if not resolved:
                                    ui.notify(
                                        f"Enter a number (1..{len(locators)}) or locator like '{locators[0]}'.",
                                        type="warning",
                                    )
                                    return
                                if i < len(chapters):
                                    chapters[i]["start"] = resolved
                                    state["chapter_splits"] = [dict(c) for c in chapters]
                                    box.value = resolved
                                    box.update()
                                    _update_bounds_preview(locators)
                                    ui.notify(
                                        f"{chapters[i]['name']} starts at {resolved}",
                                        type="positive",
                                    )

                            start_box.on("keydown.enter", lambda _, i=idx, b=start_box: _apply_start(i, b))
                            ui.button(
                                "Set",
                                on_click=lambda _, i=idx, b=start_box: _apply_start(i, b),
                            ).props("dense unelevated color=primary")

            _update_bounds_preview(locators)

        def add_chapter() -> None:
            """Append a new chapter to `chapters` and rebuild the visible list."""
            locators = extract_ordered_locators(_get_source_word_index())
            if not locators:
                ui.notify("Please run Step 2 first to extract locators.", type="warning")
                return

            if not chapters:
                chapters.append({"name": "chapter 1", "start": locators[0]})

            next_num = len(chapters) + 1
            chapters.append({"name": f"chapter {next_num}", "start": locators[-1]})
            state["chapter_splits"] = [dict(c) for c in chapters]
            rebuild_chapters_ui()
            ui.notify(f"Added 'chapter {next_num}' (total: {len(chapters)}).", type="info")

        use_spacy_switch = ui.switch(
            "Categorize chapter words with spaCy (nouns, verbs, names, non-words, etc.)",
            value=True,
        ).classes("q-mt-xs")

        async def save_chapter_split_json() -> None:
            """Build first-appearance word counts per chapter (with live progress bar) and save JSON."""
            source_index = _get_source_word_index()
            if not source_index:
                ui.notify("Please upload/extract a document first.", type="warning")
                return

            locators = extract_ordered_locators(source_index)
            if not chapters:
                ui.notify("Add at least one chapter first.", type="warning")
                return

            client = ui.context.client
            lang_code = state.get("doc_lang", "es")
            cleanup_mode = state.get("cleanup_mode", "safe_ocr")
            raw_src = state.get("selected_file") or None

            chapter_spinner.classes(remove="hidden")
            chapter_progress.classes(remove="hidden")
            chapter_progress.value = 0.0
            chapter_metrics.set_text("Preparing chapter split...")

            def _format_eta(seconds: float | None) -> str:
                if seconds is None:
                    return "calculating..."
                secs = max(0, int(round(seconds)))
                if secs < 60:
                    return f"{secs}s"
                mins, rem_secs = divmod(secs, 60)
                return f"{mins}m {rem_secs:02d}s"

            def _on_chapter_progress(
                done: int, total: int, speed: float, eta: float | None
            ) -> None:
                ratio = (done / total) if total > 0 else 1.0
                metrics_text = (
                    f"{done}/{total} docs ({ratio * 100:.0f}%) | "
                    f"Speed: {speed:.1f} docs/s | "
                    f"ETA: {_format_eta(eta)}"
                )

                def _apply_update() -> None:
                    chapter_progress.value = min(max(ratio, 0.0), 1.0)
                    chapter_metrics.set_text(metrics_text)

                with client:
                    _apply_update()

            try:
                if use_spacy_switch.value:
                    chapter_status.set_text(
                        f"Loading spaCy model for '{lang_code}' & categorizing chapter words..."
                    )
                    chapter_index = await asyncio.to_thread(
                        build_categorized_chapter_index,
                        source_index,
                        chapters,
                        lang_code,
                        raw_src,
                        cleanup_mode,
                        True,
                        _on_chapter_progress,
                    )
                    total_unique = sum(
                        len(words)
                        for cats in chapter_index.values()
                        for words in cats.values()
                    )
                else:
                    chapter_status.set_text("Building chapter first-appearance index...")
                    chapter_index = await asyncio.to_thread(
                        build_chapter_first_appearance_index,
                        source_index,
                        chapters,
                    )
                    chapter_progress.value = 1.0
                    chapter_metrics.set_text("Completed without spaCy.")
                    total_unique = sum(len(words) for words in chapter_index.values())

                src_stem = Path(state.get("selected_file") or "document").stem
                out_path = output_dir / f"{src_stem}_chapters.json"
                await asyncio.to_thread(save_chapter_index_json, chapter_index, out_path)

                state["chapter_index"] = chapter_index
                state["chapter_json_path"] = str(out_path)

                chapter_progress.value = 1.0
                chapter_download_btn.classes(remove="hidden")
                chapter_status.set_text(
                    f"Saved {len(chapter_index)} chapter(s), {total_unique} unique new words -> {out_path.name}"
                )
                chapter_metrics.set_text(
                    f"Done ({len(chapter_index)} chapters, {total_unique} unique words)."
                )
                _update_bounds_preview(locators)
                ui.notify(f"Saved {out_path.name}", type="positive")
            except Exception as exc:
                chapter_status.set_text(f"Error: {exc}")
                chapter_metrics.set_text("")
                ui.notify(f"Failed to save chapter JSON: {exc}", type="negative")
            finally:
                chapter_spinner.classes(add="hidden")

        def trigger_chapter_download() -> None:
            """Download the saved chapter JSON file."""
            path_str = state.get("chapter_json_path", "")
            if path_str and Path(path_str).exists():
                ui.download(path_str)

        chapter_download_btn.on_click(trigger_chapter_download)

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Add Chapter", on_click=add_chapter, icon="add").props("outline").classes("col")
            ui.button("Reload Locators", on_click=rebuild_chapters_ui, icon="sync").props("outline").classes("col")

        ui.button(
            "Save Chapter Split as New JSON",
            on_click=save_chapter_split_json,
            icon="save",
        ).props("color=primary size=lg").classes("w-full q-mt-sm")

        ui.button(
            "Render JSON (Popup Editor)",
            on_click=lambda: open_json_popup("Manual Chapter Split", "chapter_index", "chapter_json_path"),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")

        # Initial render of chapters UI.
        rebuild_chapters_ui()

