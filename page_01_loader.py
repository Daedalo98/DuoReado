"""Page 1 (Data Loader): 4-step pipeline with structural JSON filter and editable JSON popup."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from nicegui import events, ui

from extractor import (
    build_chapter_first_appearance_index,
    extract_ordered_locators,
    filter_word_index,
    load_structural_words,
    #parse_edited_word_index_json,
    process_document_to_json,
    save_chapter_index_json,
    save_word_index_json,
    supported_extensions,
    parse_edited_json_payload,
    resolve_locator_input,
    derive_chapter_ranges_from_starts,
)


def _allowed_extensions_set() -> set[str]:
    """Return normalized lowercase extensions supported by the extractor."""
    return {ext.lower() for ext in supported_extensions()}


def _accept_attr_string() -> str:
    """Build the HTML `accept` attribute string from supported extensions."""
    return ",".join(sorted(_allowed_extensions_set()))


def _list_filter_json_files(stop_words_dir: Path) -> list[str]:
    """Return sorted filenames of available structural/stop-word JSON files."""
    stop_words_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        p.name
        for p in stop_words_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".json"
    )


def _format_index_for_editor(word_index: dict[str, list[str]], max_words: int = 0) -> str:
    """Format word_index as JSON for the popup editor (0 = all words)."""
    if max_words > 0:
        subset = {k: word_index[k] for k in list(word_index.keys())[:max_words]}
        return json.dumps(subset, ensure_ascii=False, indent=2)
    return json.dumps(word_index, ensure_ascii=False, indent=2)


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
    state.setdefault("selected_filter_file", "")  # <-- Add this for Step 3
    state.setdefault("extracted_index", {})
    state.setdefault("active_index", {})
    state.setdefault("active_json_path", "")
    state.setdefault("is_filtered", False)
    state.setdefault("chapter_splits", [])
    state.setdefault("chapter_index", {})
    state.setdefault("chapter_json_path", "")

    # =========================================================================
    # REUSABLE POPUP EDITOR (Available for every JSON-producing section)
    # =========================================================================
    state.setdefault("popup_target_key", "active_index")
    state.setdefault("popup_path_key", "active_json_path")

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
                # Reset downstream index state when a new source file is selected.
                state["extracted_index"] = {}
                state["active_index"] = {}
                state["active_json_path"] = ""
                state["is_filtered"] = False

                selected_label.set_text(f"Selected file: {staged_path.name} ({staged_path})")
                step2_status.set_text("Ready to extract.")
                step3_status.set_text("Optional: choose a structural words JSON to filter.")

                ui.notify(f"File selected: {staged_path.name}", type="positive")
            except Exception as exc:
                ui.notify(f"File selection error: {exc}", type="negative")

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
        step2_spinner = ui.spinner("dots", size="md").classes("hidden")

        async def run_step2_extract() -> None:
            """Extract words and locations from the selected file into a JSON file."""
            selected = state.get("selected_file", "")
            if not selected or not Path(selected).exists():
                ui.notify("Please complete Step 1 and select a valid file first.", type="warning")
                return

            src_path = Path(selected)
            extract_btn.disable()
                        
            step2_spinner.classes(remove="hidden")
            step2_status.set_text(f"Extracting '{src_path.name}' on laptop...")

            try:
                out_path, word_index = await asyncio.to_thread(
                    process_document_to_json,
                    src_path,
                    output_dir,
                )
                state["extracted_index"] = word_index
                state["active_index"] = word_index
                state["active_json_path"] = str(out_path)
                state["is_filtered"] = False
                state["chapter_splits"] = []  # Clear old file's chapter split rules

                total_occurrences = sum(len(locs) for locs in word_index.values())
                step2_status.set_text(
                    f"Extracted {len(word_index)} unique words ({total_occurrences} occurrences) -> {out_path.name}"
                )

                # Refresh the Manual Chapter Split UI immediately with the new locators.
                rebuild_chapters_ui()

                ui.notify("Step 2 complete: JSON extracted!", type="positive")
            except Exception as exc:
                step2_status.set_text(f"Extraction error: {exc}")
                ui.notify(f"Extraction failed: {exc}", type="negative")
            finally:
                step2_spinner.classes(add="hidden")
                extract_btn.enable()

        extract_btn = (
            ui.button("Run Step 2: Extract to JSON", on_click=run_step2_extract, icon="description")
            .props("color=primary size=lg")
            .classes("w-full q-mt-xs")
        )
        ui.button(
            "Render JSON (Popup Editor)",
            on_click=lambda: open_json_popup("Step 2: Extracted Words", "extracted_index", "active_json_path"),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")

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

        async def handle_filter_file_select(e: events.UploadEventArguments) -> None:
            """Stage a structural-words JSON selected from phone or laptop (same flow as Step 1)."""
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                staged_filter_path = stop_words_dir / filename

                # Step 3 specifically requires a JSON file of structural words.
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
                step3_status.set_text(f"Filter JSON ready: '{staged_filter_path.name}'. Click Run Step 3.")
                ui.notify(f"Filter JSON selected: {staged_filter_path.name}", type="positive")
            except Exception as exc:
                ui.notify(f"Filter file selection error: {exc}", type="negative")

        ui.upload(
            label="Select Structural Words JSON (Phone or Laptop)",
            on_upload=handle_filter_file_select,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full")

        step3_status = ui.label("Optional step: select a structural .json file and apply.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )

        async def run_step3_filter() -> None:
            """Remove words found in the selected structural JSON from the extracted index."""
            base_index: dict[str, list[str]] = state.get("extracted_index", {})
            if not base_index:
                ui.notify("Please run Step 2 (Extract to JSON) first.", type="warning")
                return

            chosen_filter = state.get("selected_filter_file", "")
            if not chosen_filter or not Path(chosen_filter).exists():
                ui.notify("Please select a structural words .json file in Step 3 first.", type="warning")
                return

            filter_path = Path(chosen_filter)
            try:
                structural_words = await asyncio.to_thread(load_structural_words, filter_path)
                filtered_index, removed_count = filter_word_index(base_index, structural_words)

                # Save a dedicated filtered JSON alongside the extracted JSON.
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

                ui.notify(f"Step 3 complete: removed {removed_count} words.", type="positive")
            except Exception as exc:
                step3_status.set_text(f"Filter error: {exc}")
                ui.notify(f"Filtering failed: {exc}", type="negative")

        ui.button(
            "Run Step 3: Filter JSON",
            on_click=run_step3_filter,
            icon="filter_alt",
        ).props("color=secondary size=lg").classes("w-full q-mt-sm")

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

        async def save_chapter_split_json() -> None:
            """Build first-appearance word counts per chapter and save as a new JSON file."""
            source_index = _get_source_word_index()
            if not source_index:
                ui.notify("Please run Step 2 first.", type="warning")
                return

            locators = extract_ordered_locators(source_index)
            if not chapters:
                ui.notify("Add at least one chapter first.", type="warning")
                return

            try:
                chapter_index = build_chapter_first_appearance_index(
                    word_index=source_index,
                    chapter_ranges=chapters,
                )
                src_stem = Path(state.get("selected_file") or "document").stem
                out_path = output_dir / f"{src_stem}_chapters.json"
                await asyncio.to_thread(save_chapter_index_json, chapter_index, out_path)

                state["chapter_index"] = chapter_index
                state["chapter_json_path"] = str(out_path)

                total_unique = sum(len(words) for words in chapter_index.values())
                chapter_download_btn.classes(remove="hidden")
                chapter_status.set_text(
                    f"Saved {len(chapter_index)} chapter(s), {total_unique} unique first-appearance words -> {out_path.name}"
                )
                _update_bounds_preview(locators)
                ui.notify(f"Saved {out_path.name}", type="positive")
            except Exception as exc:
                chapter_status.set_text(f"Error: {exc}")
                ui.notify(f"Failed to save chapter JSON: {exc}", type="negative")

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