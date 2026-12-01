"""Unified Page 1 Loader & Grounding Setup Pipeline.

Pipeline order:
1. Load source file (or upload a valid word-index .json to skip .txt + Ollama scan/extraction).
2. Extract .txt into `data/texts` (`TXT_DIR`) with `=== locator ===` headers.
3. Apply optional `safe_ocr` cleanup (no aggressive autocorrect).
4. Scan & fix .txt piece by piece via Ollama (configurable chunk size, preserving locators).
5. Create first word-index .json and filter out words from `granted_<lang>.json` (warns if absent).
6. Manual chapter split (start-only chapters, bounds preview, first-appearance index).
7. Categorize (`adjectives`, `nouns`, `verbs`, `adverbs`, `names`, `other`) and ground
   (`lemma`, `variants`, `explanation_<lang>`, `edge_cases_<lang>`, `translation(s)`,
   `explanation_en`, `edge_cases_en`, `semantic_keywords`) simultaneously word-for-word via Ollama.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from nicegui import events, ui

from config import (
    DEFAULT_SAVE_TXT,
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_TXT_CHUNK_CHARS,
    DEFAULT_USE_SAFE_OCR,
    JSON_SOURCE_LANGUAGE_KEY,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_GROUNDING_CONFIG,
    OLLAMA_TXT_SCAN_CONFIG,
    TXT_DIR,
)
from loading_functions import (
    build_chapter_first_appearance_index,
    build_word_index_from_segments,
    check_ollama_connection,
    compile_grounded_chapter_json,
    derive_chapter_ranges_from_starts,
    extract_document_to_txt,
    extract_ordered_locators,
    filter_word_index_by_granted,
    find_granted_json_for_language,
    load_granted_words,
    parse_edited_json_payload,
    parse_txt_segments,
    parse_uploaded_word_index_json,
    resolve_locator_input,
    save_json_file,
    scan_and_fix_txt_with_ollama,
    supported_extensions,
)


def _allowed_extensions_set() -> set[str]:
    return {ext.lower() for ext in supported_extensions()}


def _accept_attr_string() -> str:
    return ",".join(sorted(_allowed_extensions_set()))


async def _read_upload_payload(e: events.UploadEventArguments) -> tuple[str, bytes]:
    """Read filename and bytes from NiceGUI upload events."""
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


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "calculating..."
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem_secs = divmod(secs, 60)
    return f"{mins}m {rem_secs:02d}s"


def render_loader_page(
    upload_dir: Path,
    output_dir: Path,
    stop_words_dir: Path,
    txt_dir: Path = TXT_DIR,
) -> None:
    """Render the unified loader, chapter splitter, and Ollama grounding setup page."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_words_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    state = ui.context.client.storage
    state.setdefault("doc_lang", DEFAULT_SOURCE_LANGUAGE)
    state.setdefault("use_safe_ocr", DEFAULT_USE_SAFE_OCR)
    state.setdefault("save_txt", DEFAULT_SAVE_TXT)
    state.setdefault("txt_chunk_chars", DEFAULT_TXT_CHUNK_CHARS)

    state.setdefault("selected_file", "")
    state.setdefault("txt_file_path", "")
    state.setdefault("txt_scanned", False)

    state.setdefault("raw_word_index", {})
    state.setdefault("filtered_word_index", {})
    state.setdefault("filtered_json_path", "")
    state.setdefault("granted_file_path", "")

    state.setdefault("chapter_splits", [])
    state.setdefault("chapter_first_index", {})
    state.setdefault("grounded_chapter_data", {})
    state.setdefault("grounded_json_path", "")

    state.setdefault("ollama_url", OLLAMA_BASE_URL)
    state.setdefault("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"]))
    state.setdefault("grounding_model", str(OLLAMA_GROUNDING_CONFIG["model"]))

    state.setdefault("popup_target_key", "filtered_word_index")
    state.setdefault("popup_path_key", "filtered_json_path")

    txt_stop_event = threading.Event()
    ground_stop_event = threading.Event()

    # =========================================================================
    # REUSABLE JSON POPUP INSPECTOR & EDITOR
    # =========================================================================
    with ui.dialog() as json_dialog, ui.card().classes("w-full max-w-3xl q-pa-md"):
        popup_title = ui.label("JSON Inspector & Editor").classes("text-h6 font-bold")
        popup_meta = ui.label("").classes("text-caption text-grey-7 q-mb-xs")

        with ui.scroll_area().classes("w-full h-96 border rounded q-pa-xs"):
            json_editor = ui.textarea(
                label="Editable JSON",
                value="{}",
            ).props("autogrow outlined").classes("w-full font-mono text-xs")

        async def save_popup_edits() -> None:
            try:
                updated = parse_edited_json_payload(json_editor.value or "{}")
                target_key = state.get("popup_target_key", "filtered_word_index")
                path_key = state.get("popup_path_key", "filtered_json_path")

                state[target_key] = updated
                path_str = state.get(path_key, "")
                if path_str:
                    await asyncio.to_thread(save_json_file, updated, path_str)
                    ui.notify(f"Saved {Path(path_str).name}", type="positive")
                json_dialog.close()
            except Exception as exc:
                ui.notify(f"Invalid JSON: {exc}", type="negative")

        def download_popup_json() -> None:
            path_str = state.get(state.get("popup_path_key", "filtered_json_path"), "")
            if path_str and Path(path_str).exists():
                ui.download(path_str)
            else:
                ui.notify("No saved JSON file available for download.", type="warning")

        with ui.row().classes("w-full justify-end q-mt-md q-gutter-sm"):
            ui.button("Download JSON", on_click=download_popup_json, icon="download").props("outline")
            ui.button("Close", on_click=json_dialog.close).props("flat")
            ui.button("Save Changes", on_click=save_popup_edits, icon="save").props("color=primary")

    def open_json_popup(label: str, state_key: str, path_key: str) -> None:
        payload = state.get(state_key)
        if not payload:
            ui.notify(f"No JSON available yet for '{label}'.", type="warning")
            return
        state["popup_target_key"] = state_key
        state["popup_path_key"] = path_key
        file_name = Path(state.get(path_key) or f"{state_key}.json").name
        popup_title.set_text(f"JSON Inspector — {label}")
        popup_meta.set_text(f"File: {file_name}")
        json_editor.value = json.dumps(payload, ensure_ascii=False, indent=2)
        json_editor.update()
        json_dialog.open()

    ui.label("Unified Loader & Grounding Setup Pipeline").classes("text-h5 font-bold")
    ui.label(
        "1. Load file (or pre-extracted JSON) → 2. Extract .txt (data/texts) + Safe OCR → "
        "3. Ollama .txt scan → 4. Filtered word JSON → 5. Chapter split → 6. Ollama categorize & ground."
    ).classes("text-body2 text-grey-7 q-mb-md")

    # =========================================================================
    # STEP 1 & 2: FILE UPLOAD, SAFE OCR & .TXT EXTRACTION
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Steps 1 & 2 — Load File, Safe OCR & Extract .txt").classes("text-subtitle1 font-bold q-mb-xs")

        lang_options = {code: cfg["label"] for code, cfg in LANGUAGE_CONFIGS.items()}
        with ui.row().classes("w-full items-center q-gutter-sm q-mb-xs"):
            ui.select(
                options=lang_options,
                value=state.get("doc_lang", DEFAULT_SOURCE_LANGUAGE),
                label="Source Language",
                on_change=lambda e: state.update({"doc_lang": e.value}),
            ).classes("col")

            ui.switch(
                "Safe OCR (fix line-wrap hyphens; no aggressive autocorrect)",
                value=bool(state.get("use_safe_ocr", DEFAULT_USE_SAFE_OCR)),
                on_change=lambda e: state.update({"use_safe_ocr": bool(e.value)}),
            ).classes("col")

            ui.switch(
                "Save .txt to data/texts",
                value=bool(state.get("save_txt", DEFAULT_SAVE_TXT)),
                on_change=lambda e: state.update({"save_txt": bool(e.value)}),
            )

        file_status = ui.label("No source file loaded yet.").classes("text-body2 text-grey-8 q-mt-xs break-all")
        txt_status = ui.label(f"TXT output directory: {txt_dir}").classes("text-caption text-grey-7")

        async def _build_filtered_index_from_segments(
            segments: list[tuple[str, str]],
            stem: str,
        ) -> None:
            """Build word index from segments and apply granted_<lang>.json filter if present."""
            lang = str(state.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE).strip().lower()
            raw_idx = build_word_index_from_segments(segments)
            state["raw_word_index"] = raw_idx

            granted_path = find_granted_json_for_language(lang, stop_words_dir=stop_words_dir)
            if granted_path is not None:
                state["granted_file_path"] = str(granted_path)
                granted_words = await asyncio.to_thread(load_granted_words, granted_path)
                filtered_idx, removed_count = filter_word_index_by_granted(raw_idx, granted_words)
                out_path = output_dir / f"{stem}_filtered.json"
                await asyncio.to_thread(save_json_file, filtered_idx, out_path)
                state["filtered_word_index"] = filtered_idx
                state["filtered_json_path"] = str(out_path)
                filter_status.set_text(
                    f"Filtered using '{granted_path.name}': removed {removed_count} granted words, "
                    f"{len(filtered_idx)} remaining -> {out_path.name}"
                )
            else:
                state["granted_file_path"] = ""
                out_path = output_dir / f"{stem}_words.json"
                await asyncio.to_thread(save_json_file, raw_idx, out_path)
                state["filtered_word_index"] = raw_idx
                state["filtered_json_path"] = str(out_path)
                warn_msg = (
                    f"Warning: No granted JSON found in '{stop_words_dir}' for language '{lang}'. "
                    f"Saved unfiltered index ({len(raw_idx)} words) -> {out_path.name}"
                )
                filter_status.set_text(warn_msg)
                ui.notify(warn_msg, type="warning")

            rebuild_chapters_ui()

        async def handle_document_upload(e: events.UploadEventArguments) -> None:
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                staged_path = upload_dir / filename
                ext = staged_path.suffix.lower()

                if ext not in _allowed_extensions_set():
                    ui.notify(
                        f"Unsupported extension '{ext}'. Supported: {', '.join(sorted(_allowed_extensions_set()))}",
                        type="warning",
                    )
                    return

                staged_path.write_bytes(raw_bytes)
                state["selected_file"] = str(staged_path)
                state["txt_scanned"] = False
                state["chapter_splits"] = []
                state["chapter_first_index"] = {}
                state["grounded_chapter_data"] = {}
                state["grounded_json_path"] = ""

                file_status.set_text(f"Loaded source file: {staged_path.name}")
                txt_path, segments = await asyncio.to_thread(
                    extract_document_to_txt,
                    staged_path,
                    txt_dir,
                    bool(state.get("use_safe_ocr", DEFAULT_USE_SAFE_OCR)),
                )
                state["txt_file_path"] = str(txt_path)
                txt_status.set_text(f"Extracted {len(segments)} segments -> {txt_path}")

                await _build_filtered_index_from_segments(segments, staged_path.stem)
                ui.notify(f"Extracted '{txt_path.name}' and built word index.", type="positive")
            except Exception as exc:
                file_status.set_text(f"Error: {exc}")
                ui.notify(f"Document processing error: {exc}", type="negative")

        ui.upload(
            label="Upload Document (PDF, DOCX, EPUB, MD, TXT...)",
            on_upload=handle_document_upload,
            auto_upload=True,
            max_files=1,
        ).props(f"accept={_accept_attr_string()}").classes("w-full")

        ui.separator().classes("q-my-xs")

        async def handle_preextracted_json_upload(e: events.UploadEventArguments) -> None:
            """Allow uploading an already-extracted word index JSON to skip .txt + Ollama scan."""
            try:
                filename, raw_bytes = await _read_upload_payload(e)
                if Path(filename).suffix.lower() != ".json":
                    ui.notify("Please upload a .json file.", type="warning")
                    return

                word_index = parse_uploaded_word_index_json(raw_bytes.decode("utf-8"))
                stem = Path(filename).stem
                state["selected_file"] = filename
                state["txt_file_path"] = ""
                state["txt_scanned"] = True
                state["raw_word_index"] = word_index
                state["chapter_splits"] = []
                state["chapter_first_index"] = {}
                state["grounded_chapter_data"] = {}
                state["grounded_json_path"] = ""

                # Build segments from locator lists so granted filtering works identically.
                synthetic_segments = [
                    (loc, " ".join(w for w, locs in word_index.items() if loc in locs))
                    for loc in extract_ordered_locators(word_index)
                ]
                file_status.set_text(f"Loaded pre-extracted JSON: {filename} (skipped .txt + LLM scan)")
                txt_status.set_text("Skipped .txt extraction & Ollama scan (pre-extracted JSON uploaded).")
                await _build_filtered_index_from_segments(synthetic_segments, stem)
                ui.notify(f"Loaded pre-extracted index ({len(word_index)} words).", type="positive")
            except Exception as exc:
                ui.notify(f"Invalid pre-extracted JSON: {exc}", type="negative")

        ui.upload(
            label="Or Upload Pre-Extracted Word Index JSON (Skips .txt & LLM Scan)",
            on_upload=handle_preextracted_json_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full")

    # =========================================================================
    # STEP 3 & 4: OLLAMA PIECE-BY-PIECE .TXT SCAN & GRANTED JSON FILTER
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Steps 3 & 4 — Ollama .txt Piece-by-Piece Scan & Granted Filter").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )

        with ui.row().classes("w-full items-center q-gutter-sm"):
            ui.input(
                label="Ollama Base URL",
                value=state.get("ollama_url", OLLAMA_BASE_URL),
                on_change=lambda e: state.update({"ollama_url": str(e.value or OLLAMA_BASE_URL)}),
            ).classes("col")

            ui.input(
                label="TXT Scan Model",
                value=state.get("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"])),
                on_change=lambda e: state.update(
                    {"txt_scan_model": str(e.value or OLLAMA_TXT_SCAN_CONFIG["model"])}
                ),
            ).classes("col")

            ui.number(
                label="Chunk Size (chars)",
                value=int(state.get("txt_chunk_chars", DEFAULT_TXT_CHUNK_CHARS)),
                min=300,
                max=12000,
                step=100,
                on_change=lambda e: state.update(
                    {"txt_chunk_chars": int(e.value or DEFAULT_TXT_CHUNK_CHARS)}
                ),
            ).classes("w-40")

        txt_scan_status = ui.label("Idle. Extract a document first to scan its .txt piece by piece.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )
        txt_scan_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs hidden")
        txt_scan_metrics = ui.label("").classes("text-caption text-grey-7 q-mt-xs")

        async def run_txt_scan() -> None:
            txt_path_str = state.get("txt_file_path", "")
            if not txt_path_str or not Path(txt_path_str).exists():
                ui.notify("No extracted .txt file available (or pre-extracted JSON was loaded).", type="warning")
                return

            client = ui.context.client
            txt_stop_event.clear()
            scan_txt_btn.disable()
            stop_scan_btn.enable()
            txt_scan_progress.classes(remove="hidden")
            txt_scan_progress.value = 0.0

            lang = str(state.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE)
            chunk_chars = int(state.get("txt_chunk_chars", DEFAULT_TXT_CHUNK_CHARS))
            base_url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            scan_cfg = {
                **OLLAMA_TXT_SCAN_CONFIG,
                "model": str(state.get("txt_scan_model") or OLLAMA_TXT_SCAN_CONFIG["model"]).strip(),
            }

            def _on_chunk_progress(
                done: int, total: int, speed: float, eta: float | None, loc: str
            ) -> None:
                ratio = (done / total) if total > 0 else 1.0
                text = (
                    f"Piece {done}/{total} ({ratio * 100:.0f}%) | Near: {loc} | "
                    f"Speed: {speed:.2f} chunks/s | ETA: {_format_eta(eta)}"
                )

                def _apply() -> None:
                    txt_scan_progress.value = min(max(ratio, 0.0), 1.0)
                    txt_scan_metrics.set_text(text)

                with client:
                    _apply()

            try:
                txt_scan_status.set_text(f"Scanning {Path(txt_path_str).name} piece by piece...")
                _, segments, stopped = await asyncio.to_thread(
                    scan_and_fix_txt_with_ollama,
                    txt_path_str,
                    lang,
                    chunk_chars,
                    scan_cfg,
                    base_url,
                    txt_stop_event,
                    _on_chunk_progress,
                )
                state["txt_scanned"] = True
                stem = Path(state.get("selected_file") or Path(txt_path_str).stem).stem
                await _build_filtered_index_from_segments(segments, stem)
                msg = (
                    f"Stopped after partial .txt scan and rebuilt index ({Path(txt_path_str).name})."
                    if stopped
                    else f"Completed .txt scan and rebuilt index ({Path(txt_path_str).name})."
                )
                txt_scan_status.set_text(msg)
                ui.notify(msg, type="warning" if stopped else "positive")
            except Exception as exc:
                txt_scan_status.set_text(f"TXT scan error: {exc}")
                ui.notify(f"TXT scan failed: {exc}", type="negative")
            finally:
                txt_stop_event.clear()
                stop_scan_btn.disable()
                scan_txt_btn.enable()

        def stop_txt_scan() -> None:
            txt_stop_event.set()
            stop_scan_btn.disable()
            ui.notify("Stopping after current piece...", type="info")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            scan_txt_btn = ui.button(
                "Scan & Fix .txt with Ollama",
                on_click=run_txt_scan,
                icon="auto_fix_high",
            ).props("color=primary").classes("col")
            stop_scan_btn = ui.button(
                "Stop Scan",
                on_click=stop_txt_scan,
                icon="stop",
            ).props("color=negative outline").classes("col")
            stop_scan_btn.disable()

        ui.separator().classes("q-my-sm")
        filter_status = ui.label("No word index created yet.").classes("text-body2 text-grey-8")

        async def reapply_granted_filter() -> None:
            raw_idx = state.get("raw_word_index") or {}
            if not raw_idx:
                ui.notify("Load a document or JSON first.", type="warning")
                return
            lang = str(state.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE).strip().lower()
            stem = Path(state.get("selected_file") or "document").stem
            granted_path = find_granted_json_for_language(lang, stop_words_dir=stop_words_dir)
            if granted_path is None:
                msg = f"Warning: No granted JSON found in '{stop_words_dir}' for '{lang}'. Keeping unfiltered index."
                filter_status.set_text(msg)
                ui.notify(msg, type="warning")
                state["filtered_word_index"] = raw_idx
                rebuild_chapters_ui()
                return

            granted_words = await asyncio.to_thread(load_granted_words, granted_path)
            filtered_idx, removed = filter_word_index_by_granted(raw_idx, granted_words)
            out_path = output_dir / f"{stem}_filtered.json"
            await asyncio.to_thread(save_json_file, filtered_idx, out_path)
            state["filtered_word_index"] = filtered_idx
            state["filtered_json_path"] = str(out_path)
            filter_status.set_text(
                f"Filtered using '{granted_path.name}': removed {removed} words, "
                f"{len(filtered_idx)} remaining -> {out_path.name}"
            )
            rebuild_chapters_ui()
            ui.notify(f"Applied {granted_path.name} ({removed} removed).", type="positive")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button(
                "Apply Granted Filter",
                on_click=reapply_granted_filter,
                icon="filter_alt",
            ).props("outline").classes("col")
            ui.button(
                "Inspect Filtered Word JSON",
                on_click=lambda: open_json_popup(
                    "Filtered Word Index",
                    "filtered_word_index",
                    "filtered_json_path",
                ),
                icon="code",
            ).props("outline").classes("col")

    # =========================================================================
    # STEP 5: MANUAL CHAPTER SPLIT
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 5 — Manual Chapter Split").classes("text-subtitle1 font-bold q-mb-xs")
        ui.label(
            "Define chapter start positions (1..N or locator like 'page5'). Each chapter runs until "
            "the next chapter starts or the end of the text."
        ).classes("text-caption text-grey-7 q-mb-xs")

        chapters: list[dict[str, str]] = list(state.get("chapter_splits") or [])
        locator_info = ui.label("Load a document first to populate locators.").classes("text-caption text-grey-7")
        bounds_preview = ui.label("").classes("text-caption text-grey-8 q-mt-xs")
        chapters_container = ui.column().classes("w-full q-gutter-sm q-mt-xs")
        chapter_split_status = ui.label("Chapter first-appearance index not built yet.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )

        def _update_bounds(locators: list[str]) -> None:
            if not locators or not chapters:
                bounds_preview.set_text("")
                return
            ranges = derive_chapter_ranges_from_starts(chapters, locators)
            bounds_preview.set_text(
                "Computed ranges: " + " | ".join(f"{r['name']}: {r['start']} → {r['end']}" for r in ranges)
            )

        def rebuild_chapters_ui() -> None:
            nonlocal chapters
            word_idx = state.get("filtered_word_index") or state.get("raw_word_index") or {}
            locators = extract_ordered_locators(word_idx)
            chapters_container.clear()

            if not locators:
                locator_info.set_text("No locators available yet.")
                bounds_preview.set_text("")
                return

            if not chapters:
                chapters = [{"name": "chapter 1", "start": locators[0]}]
            state["chapter_splits"] = [dict(c) for c in chapters]
            locator_info.set_text(f"Locators: {len(locators)} ({locators[0]} … {locators[-1]})")

            with chapters_container:
                for idx, chap in enumerate(chapters):
                    with ui.card().classes("w-full q-pa-sm bg-grey-1"):
                        with ui.row().classes("w-full items-center q-gutter-xs"):
                            name_input = ui.input(
                                label=f"Chapter #{idx + 1} name",
                                value=chap.get("name", f"chapter {idx + 1}"),
                            ).classes("col")

                            def _on_name(e: events.ValueChangeEventArguments, i: int = idx) -> None:
                                if i < len(chapters):
                                    chapters[i]["name"] = str(e.value or "").strip() or f"chapter {i + 1}"
                                    state["chapter_splits"] = [dict(c) for c in chapters]
                                    _update_bounds(locators)

                            name_input.on_value_change(_on_name)

                            def _on_delete(i: int = idx) -> None:
                                if len(chapters) <= 1:
                                    ui.notify("Keep at least one chapter.", type="warning")
                                    return
                                chapters.pop(i)
                                state["chapter_splits"] = [dict(c) for c in chapters]
                                rebuild_chapters_ui()

                            ui.button(icon="delete", on_click=_on_delete).props("flat round color=negative")

                        with ui.row().classes("w-full items-center q-gutter-xs q-mt-xs"):
                            start_input = ui.input(
                                label=f"Start (1–{len(locators)} or e.g. {locators[0]})",
                                value=chap.get("start", locators[0]),
                            ).classes("col")

                            def _on_set_start(i: int = idx, inp: ui.input = start_input) -> None:
                                resolved = resolve_locator_input(str(inp.value or ""), locators)
                                if not resolved:
                                    ui.notify("Invalid locator or index.", type="warning")
                                    return
                                if i < len(chapters):
                                    chapters[i]["start"] = resolved
                                    state["chapter_splits"] = [dict(c) for c in chapters]
                                    inp.value = resolved
                                    inp.update()
                                    _update_bounds(locators)
                                    ui.notify(f"{chapters[i]['name']} starts at {resolved}", type="positive")

                            start_input.on("keydown.enter", lambda _, i=idx, b=start_input: _on_set_start(i, b))
                            ui.button(
                                "Set",
                                on_click=lambda _, i=idx, b=start_input: _on_set_start(i, b),
                            ).props("dense unelevated color=primary")

            _update_bounds(locators)

        def add_chapter() -> None:
            word_idx = state.get("filtered_word_index") or state.get("raw_word_index") or {}
            locators = extract_ordered_locators(word_idx)
            if not locators:
                ui.notify("Load a document first.", type="warning")
                return
            if not chapters:
                chapters.append({"name": "chapter 1", "start": locators[0]})
            next_num = len(chapters) + 1
            chapters.append({"name": f"chapter {next_num}", "start": locators[-1]})
            state["chapter_splits"] = [dict(c) for c in chapters]
            rebuild_chapters_ui()

        async def build_chapter_split_index() -> None:
            word_idx = state.get("filtered_word_index") or state.get("raw_word_index") or {}
            if not word_idx:
                ui.notify("Load and filter a document first.", type="warning")
                return
            if not chapters:
                ui.notify("Add at least one chapter.", type="warning")
                return

            chap_idx = await asyncio.to_thread(
                build_chapter_first_appearance_index,
                word_idx,
                chapters,
            )
            state["chapter_first_index"] = chap_idx
            total_words = sum(len(w_map) for w_map in chap_idx.values())
            chapter_split_status.set_text(
                f"Prepared {len(chap_idx)} chapter(s) with {total_words} unique first-appearance words."
            )
            ui.notify("Chapter split index ready for Ollama grounding.", type="positive")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Add Chapter", on_click=add_chapter, icon="add").props("outline").classes("col")
            ui.button("Build Chapter Split", on_click=build_chapter_split_index, icon="splitscreen").props(
                "color=secondary"
            ).classes("col")

        rebuild_chapters_ui()

    # =========================================================================
    # STEP 6: OLLAMA SIMULTANEOUS CATEGORIZATION & GROUNDING (WORD BY WORD)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 6 — Ollama Categorize & Ground Word-by-Word").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Categories: adjectives, nouns, verbs, adverbs, names, other. "
            "Fields: lemma, variants, explanation_<lang>, edge_cases_<lang>, "
            "translation(s), explanation_en, edge_cases_en, semantic_keywords."
        ).classes("text-caption text-grey-7 q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            ui.input(
                label="Grounding Model",
                value=state.get("grounding_model", str(OLLAMA_GROUNDING_CONFIG["model"])),
                on_change=lambda e: state.update(
                    {"grounding_model": str(e.value or OLLAMA_GROUNDING_CONFIG["model"])}
                ),
            ).classes("col")

            force_ground_switch = ui.switch("Re-ground already processed words", value=False)

        ground_status = ui.label("Idle. Build chapter split first, then start grounding.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )
        ground_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs hidden")
        ground_metrics = ui.label("").classes("text-caption text-grey-7 q-mt-xs")

        async def test_ollama_btn() -> None:
            url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            try:
                models = await asyncio.to_thread(check_ollama_connection, url)
                ground_status.set_text(f"Ollama online. Models: {', '.join(models) or 'none'}")
                ui.notify("Connected to Ollama!", type="positive")
            except Exception as exc:
                ground_status.set_text(str(exc))
                ui.notify(str(exc), type="negative")

        async def start_grounding() -> None:
            word_idx = state.get("filtered_word_index") or state.get("raw_word_index") or {}
            if not word_idx:
                ui.notify("No word index available.", type="warning")
                return

            chap_first_idx: dict[str, dict[str, int]] = state.get("chapter_first_index") or {}
            if not chap_first_idx:
                if not chapters:
                    ui.notify("Add at least one chapter first.", type="warning")
                    return
                chap_first_idx = await asyncio.to_thread(
                    build_chapter_first_appearance_index,
                    word_idx,
                    chapters,
                )
                state["chapter_first_index"] = chap_first_idx

            client = ui.context.client
            ground_stop_event.clear()
            start_ground_btn.disable()
            stop_ground_btn.enable()
            ground_progress.classes(remove="hidden")
            ground_progress.value = 0.0

            lang = str(state.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE).strip().lower()
            stem = Path(state.get("selected_file") or "document").stem
            out_path = output_dir / f"{stem}_grounded.json"
            existing_data: dict[str, Any] = state.get("grounded_chapter_data") or {}
            base_url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            g_cfg = {
                **OLLAMA_GROUNDING_CONFIG,
                "model": str(state.get("grounding_model") or OLLAMA_GROUNDING_CONFIG["model"]).strip(),
            }

            def _on_ground_progress(info: dict[str, Any]) -> None:
                done = int(info.get("done", 0))
                total = int(info.get("total", 1))
                ratio = (done / total) if total > 0 else 1.0
                metrics_str = (
                    f"{done}/{total} words ({ratio * 100:.0f}%) | "
                    f"{info.get('chapter', '')} → {info.get('category', '')} | "
                    f"Word: '{info.get('word', '')}' | "
                    f"Speed: {float(info.get('speed', 0.0)):.2f} w/s | "
                    f"ETA: {_format_eta(info.get('eta'))}"
                )

                def _apply() -> None:
                    ground_progress.value = min(max(ratio, 0.0), 1.0)
                    ground_metrics.set_text(metrics_str)
                    ground_status.set_text(f"Grounded {info.get('newly_processed', 0)} new word(s) -> {out_path.name}")

                with client:
                    _apply()

            try:
                compiled, newly_done, stopped = await asyncio.to_thread(
                    compile_grounded_chapter_json,
                    chap_first_idx,
                    out_path,
                    lang,
                    existing_data,
                    g_cfg,
                    base_url,
                    bool(force_ground_switch.value),
                    ground_stop_event,
                    _on_ground_progress,
                )
                state["grounded_chapter_data"] = compiled
                state["grounded_json_path"] = str(out_path)
                status_msg = (
                    f"Stopped after processing {newly_done} new word(s). Saved -> {out_path.name}"
                    if stopped
                    else f"Completed grounding ({newly_done} new word(s) processed). Saved -> {out_path.name}"
                )
                ground_status.set_text(status_msg)
                ui.notify(status_msg, type="warning" if stopped else "positive")
            except Exception as exc:
                ground_status.set_text(f"Grounding error: {exc}")
                ui.notify(f"Grounding failed: {exc}", type="negative")
            finally:
                ground_stop_event.clear()
                stop_ground_btn.disable()
                start_ground_btn.enable()

        def stop_grounding() -> None:
            ground_stop_event.set()
            stop_ground_btn.disable()
            ui.notify("Stopping after current word...", type="info")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Test Ollama", on_click=test_ollama_btn, icon="wifi_tethering").props("outline")
            start_ground_btn = ui.button(
                "Start Grounding",
                on_click=start_grounding,
                icon="play_arrow",
            ).props("color=primary").classes("col")
            stop_ground_btn = ui.button(
                "Stop",
                on_click=stop_grounding,
                icon="stop",
            ).props("color=negative outline").classes("col")
            stop_ground_btn.disable()

        ui.button(
            "Inspect Grounded JSON (Popup Editor)",
            on_click=lambda: open_json_popup(
                "Categorized & Grounded Chapter JSON",
                "grounded_chapter_data",
                "grounded_json_path",
            ),
            icon="code",
        ).props("outline").classes("w-full q-mt-xs")
