"""Unified NiceGUI UI for the full pipeline with step-by-step disk tracking,
.txt resume uploads at Step 3 and Steps 4-6, one-chapter-at-a-time processing with
one progress bar per chapter, and separate files for diff inspection vs. resumable state.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from nicegui import events, ui

from config import (
    DEFAULT_MAX_LINE_CHARS,
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_USE_SAFE_OCR,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_GROUNDING_CONFIG,
    OLLAMA_TXT_SCAN_CONFIG,
    TXT_DIR,
)
from loading_functions import (
    apply_chapter_split_and_save_txt,
    check_ollama_connection,
    derive_chapter_page_ranges,
    extract_first_txt_with_pages,
    find_granted_json,
    get_ordered_pages,
    load_granted_words,
    parse_edited_json_payload,
    parse_uploaded_chapter_lines_txt,
    process_chapters_one_by_one,
    resolve_page_input,
    save_json_file,
    safe_slug,
    supported_extensions,
)


def _allowed_extensions() -> set[str]:
    return {ext.lower() for ext in supported_extensions()}


def _accept_attr() -> str:
    return ",".join(sorted(_allowed_extensions()))


async def _read_upload(e: events.UploadEventArguments) -> tuple[str, bytes]:
    if hasattr(e, "file") and e.file is not None:
        return Path(e.file.name).name, await e.file.read()
    filename = Path(getattr(e, "name", "upload")).name
    content = getattr(e, "content", None)
    if content is None:
        raise ValueError("Upload event contained no content.")
    raw = content.read()
    data = await raw if asyncio.iscoroutine(raw) else raw
    return filename, data


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "calculating..."
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    return f"{mins}m {rem:02d}s"


def render_loader_page(
    upload_dir: Path,
    output_dir: Path,
    stop_words_dir: Path,
    txt_dir: Path = TXT_DIR,
) -> None:
    """Render the complete checkpoint-tracked pipeline UI."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_words_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    state = ui.context.client.storage
    state.setdefault("doc_lang", DEFAULT_SOURCE_LANGUAGE)
    state.setdefault("use_safe_ocr", DEFAULT_USE_SAFE_OCR)
    state.setdefault("max_line_chars", DEFAULT_MAX_LINE_CHARS)

    state.setdefault("doc_stem", "document")
    state.setdefault("selected_file", "")
    state.setdefault("pages_txt_path", "")
    state.setdefault("page_segments", [])  # list of [page_label, text]

    state.setdefault("chapter_defs", [])
    state.setdefault("split_lines_txt_path", "")
    state.setdefault("chapter_lines", {})  # {chapter_name: [sentence_lines]}

    state.setdefault("words_by_chapter", {})
    state.setdefault("grounded_chapter_data", {})

    state.setdefault("ollama_url", OLLAMA_BASE_URL)
    state.setdefault("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"]))
    state.setdefault("grounding_model", str(OLLAMA_GROUNDING_CONFIG["model"]))

    state.setdefault("popup_target_key", "grounded_chapter_data")
    state.setdefault("popup_path_key", "grounded_json_path")

    run_stop_event = threading.Event()
    per_chap_bars: dict[str, ui.linear_progress] = {}
    per_chap_labels: dict[str, ui.label] = {}

    def _notify(msg: str, kind: str = "info") -> None:
        """Send an explicit under-the-hood notification to the user."""
        ui.notify(msg, type=kind)

    # =========================================================================
    # POPUP JSON INSPECTOR & EDITOR
    # =========================================================================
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
                t_key = state.get("popup_target_key", "grounded_chapter_data")
                p_key = state.get("popup_path_key", "grounded_json_path")
                state[t_key] = updated
                p_str = state.get(p_key, "")
                if p_str:
                    await asyncio.to_thread(save_json_file, updated, p_str)
                    _notify(f"Saved edited JSON to '{Path(p_str).name}'.", "positive")
                json_dialog.close()
            except Exception as exc:
                _notify(f"Invalid JSON: {exc}", "negative")

        def download_popup_json() -> None:
            p_str = state.get(state.get("popup_path_key", "grounded_json_path"), "")
            if p_str and Path(p_str).exists():
                ui.download(p_str)
                _notify(f"Downloading '{Path(p_str).name}'.", "info")
            else:
                _notify("No saved JSON file found to download.", "warning")

        with ui.row().classes("w-full justify-end q-mt-md q-gutter-sm"):
            ui.button("Download JSON", on_click=download_popup_json, icon="download").props("outline")
            ui.button("Close", on_click=json_dialog.close).props("flat")
            ui.button("Save Changes", on_click=save_popup_json, icon="save").props("color=primary")

    def open_popup(label: str, state_key: str, default_filename: str) -> None:
        payload = state.get(state_key)
        if not payload:
            _notify(f"No JSON generated yet for '{label}'.", "warning")
            return
        stem = str(state.get("doc_stem") or "document")
        file_path = output_dir / default_filename.format(stem=stem)
        state["popup_target_key"] = state_key
        state["popup_path_key"] = str(file_path)
        popup_title.set_text(f"JSON Inspector — {label}")
        popup_meta.set_text(f"Disk file: {file_path.name}")
        json_editor.value = json.dumps(payload, ensure_ascii=False, indent=2)
        json_editor.update()
        json_dialog.open()

    ui.label("Checkpoint-Tracked Loader, Chapter Scanner & Grounding Pipeline").classes("text-h5 font-bold")
    ui.label(
        "Every step saves progress to disk so uploading a file can resume without recomputing."
    ).classes("text-body2 text-grey-7 q-mb-md")

    # =========================================================================
    # STEPS 1 & 2: UPLOAD SOURCE DOCUMENT -> EXTRACT FIRST .TXT WITH PAGES
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Steps 1 & 2 — Upload Document & Extract Page-Marked .txt").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )

        lang_opts = {code: cfg["label"] for code, cfg in LANGUAGE_CONFIGS.items()}
        with ui.row().classes("w-full items-center q-gutter-sm"):
            ui.select(
                options=lang_opts,
                value=state.get("doc_lang", DEFAULT_SOURCE_LANGUAGE),
                label="Source Language",
                on_change=lambda e: state.update({"doc_lang": e.value}),
            ).classes("col")

            ui.number(
                label="Max Chars / Line (middle-comma split)",
                value=int(state.get("max_line_chars", DEFAULT_MAX_LINE_CHARS)),
                min=50,
                max=2000,
                step=10,
                on_change=lambda e: state.update(
                    {"max_line_chars": int(e.value or DEFAULT_MAX_LINE_CHARS)}
                ),
            ).classes("w-52")

            ui.switch(
                "Safe OCR (no aggressive autocorrect)",
                value=bool(state.get("use_safe_ocr", DEFAULT_USE_SAFE_OCR)),
                on_change=lambda e: state.update({"use_safe_ocr": bool(e.value)}),
            )

        step12_log = ui.label(f"TXT dir: {txt_dir} | Waiting for document upload.").classes(
            "text-body2 text-grey-8 q-mt-xs break-all"
        )

        async def on_doc_upload(e: events.UploadEventArguments) -> None:
            try:
                filename, raw = await _read_upload(e)
                staged = upload_dir / filename
                ext = staged.suffix.lower()
                if ext not in _allowed_extensions():
                    _notify(f"Unsupported extension '{ext}'.", "warning")
                    return

                staged.write_bytes(raw)
                stem = staged.stem
                state["doc_stem"] = stem
                state["selected_file"] = str(staged)
                state["chapter_defs"] = []
                state["chapter_lines"] = {}
                state["split_lines_txt_path"] = ""
                state["words_by_chapter"] = {}
                state["grounded_chapter_data"] = {}

                _notify(f"Saved upload '{filename}' to {upload_dir}. Extracting pages...", "info")
                pages_txt, pages = await asyncio.to_thread(
                    extract_first_txt_with_pages,
                    staged,
                    txt_dir,
                    bool(state.get("use_safe_ocr", DEFAULT_USE_SAFE_OCR)),
                )
                state["pages_txt_path"] = str(pages_txt)
                state["page_segments"] = [[p, t] for p, t in pages]

                msg = f"Extracted {len(pages)} pages into '{pages_txt.name}'."
                step12_log.set_text(msg)
                rebuild_chapters_ui()
                _notify(msg, "positive")
            except Exception as exc:
                step12_log.set_text(f"Error: {exc}")
                _notify(f"Extraction failed: {exc}", "negative")

        ui.upload(
            label="Upload Source Document (PDF, DOCX, EPUB, MD, TXT...)",
            on_upload=on_doc_upload,
            auto_upload=True,
            max_files=1,
        ).props(f"accept={_accept_attr()}").classes("w-full")

    # =========================================================================
    # STEP 3: MANUAL CHAPTER SPLIT -> NEW .TXT + UPLOAD VALID .TXT TO RESUME
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Step 3 — Manual Chapter Split → Save New .txt (or Upload .txt to Resume)").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Split chapters using page numbers/labels, save as a new sentence-line .txt file, "
            "or upload a valid split/chapter .txt file to resume directly from here."
        ).classes("text-caption text-grey-7 q-mb-xs")

        chapters: list[dict[str, str]] = list(state.get("chapter_defs") or [])
        page_summary = ui.label("No page segments loaded yet.").classes("text-caption text-grey-7")
        range_preview = ui.label("").classes("text-caption text-grey-8 q-mt-xs")
        chapters_box = ui.column().classes("w-full q-gutter-sm q-mt-xs")
        step3_log = ui.label("Step 3 output .txt not created yet.").classes("text-body2 text-grey-8 q-mt-xs break-all")

        def _get_pages() -> list[tuple[str, str]]:
            raw = state.get("page_segments") or []
            return [(str(r[0]), str(r[1])) for r in raw if len(r) >= 2]

        def _refresh_ranges() -> None:
            ordered = get_ordered_pages(_get_pages())
            if not ordered or not chapters:
                range_preview.set_text("")
                return
            ranges = derive_chapter_page_ranges(chapters, ordered)
            range_preview.set_text(
                "Page ranges: " + " | ".join(f"{r['name']}: {r['start']} → {r['end']}" for r in ranges)
            )

        def rebuild_chapters_ui() -> None:
            nonlocal chapters
            ordered = get_ordered_pages(_get_pages())
            chapters_box.clear()

            if not ordered:
                page_summary.set_text("No pages loaded yet (or resumed directly from a split .txt).")
                range_preview.set_text("")
                return

            if not chapters:
                chapters = [{"name": "chapter 1", "start": ordered[0]}]
            state["chapter_defs"] = [dict(c) for c in chapters]
            page_summary.set_text(f"Pages: {len(ordered)} ({ordered[0]} … {ordered[-1]})")

            with chapters_box:
                for idx, chap in enumerate(chapters):
                    with ui.card().classes("w-full q-pa-sm bg-grey-1"):
                        with ui.row().classes("w-full items-center q-gutter-xs"):
                            name_inp = ui.input(
                                label=f"Chapter #{idx + 1} name",
                                value=str(chap.get("name", f"chapter {idx + 1}")),
                            ).classes("col")

                            def _on_name(e: events.ValueChangeEventArguments, i: int = idx) -> None:
                                if i < len(chapters):
                                    chapters[i]["name"] = str(e.value or "").strip() or f"chapter {i + 1}"
                                    state["chapter_defs"] = [dict(c) for c in chapters]
                                    _refresh_ranges()

                            name_inp.on_value_change(_on_name)

                            def _on_del(i: int = idx) -> None:
                                if len(chapters) <= 1:
                                    _notify("Keep at least one chapter.", "warning")
                                    return
                                chapters.pop(i)
                                state["chapter_defs"] = [dict(c) for c in chapters]
                                rebuild_chapters_ui()

                            ui.button(icon="delete", on_click=_on_del).props("flat round color=negative")

                        with ui.row().classes("w-full items-center q-gutter-xs q-mt-xs"):
                            start_inp = ui.input(
                                label=f"Start page (1–{len(ordered)} or e.g. {ordered[0]})",
                                value=str(chap.get("start", ordered[0])),
                            ).classes("col")

                            def _on_set(i: int = idx, box: ui.input = start_inp) -> None:
                                resolved = resolve_page_input(str(box.value or ""), ordered)
                                if not resolved:
                                    _notify("Enter a valid page number or page label.", "warning")
                                    return
                                if i < len(chapters):
                                    chapters[i]["start"] = resolved
                                    state["chapter_defs"] = [dict(c) for c in chapters]
                                    box.value = resolved
                                    box.update()
                                    _refresh_ranges()
                                    _notify(f"{chapters[i]['name']} starts at {resolved}.", "positive")

                            start_inp.on("keydown.enter", lambda _, i=idx, b=start_inp: _on_set(i, b))
                            ui.button("Set", on_click=lambda _, i=idx, b=start_inp: _on_set(i, b)).props(
                                "dense unelevated color=primary"
                            )

            _refresh_ranges()

        def add_chapter_row() -> None:
            ordered = get_ordered_pages(_get_pages())
            if not ordered:
                _notify("Upload a source document first to load pages.", "warning")
                return
            if not chapters:
                chapters.append({"name": "chapter 1", "start": ordered[0]})
            next_num = len(chapters) + 1
            chapters.append({"name": f"chapter {next_num}", "start": ordered[-1]})
            state["chapter_defs"] = [dict(c) for c in chapters]
            rebuild_chapters_ui()
            _notify(f"Added 'chapter {next_num}'.", "info")

        async def save_step3_new_txt() -> None:
            pages = _get_pages()
            if not pages:
                _notify("No page segments available. Upload a document or resume with a .txt.", "warning")
                return
            if not chapters:
                _notify("Add at least one chapter first.", "warning")
                return

            stem = str(state.get("doc_stem") or "document")
            new_txt_path = txt_dir / f"{stem}_split_lines.txt"
            max_chars = int(state.get("max_line_chars", DEFAULT_MAX_LINE_CHARS))

            _notify(f"Splitting chapters into sentence lines → '{new_txt_path.name}'...", "info")
            _, chap_lines, saved_path = await asyncio.to_thread(
                apply_chapter_split_and_save_txt,
                pages,
                chapters,
                new_txt_path,
                max_chars,
            )
            state["chapter_lines"] = chap_lines
            state["split_lines_txt_path"] = str(saved_path)

            total_lines = sum(len(ls) for ls in chap_lines.values())
            msg = f"Saved new split .txt '{saved_path.name}' ({len(chap_lines)} chapters, {total_lines} lines)."
            step3_log.set_text(msg)
            rebuild_per_chapter_bars(chap_lines)
            _notify(msg, "positive")

        async def on_resume_txt_upload(e: events.UploadEventArguments) -> None:
            """Upload a valid .txt file to resume from Step 3 (split lines ready for Step 4)."""
            try:
                filename, raw = await _read_upload(e)
                if Path(filename).suffix.lower() != ".txt":
                    _notify("Please upload a valid .txt file.", "warning")
                    return

                text = raw.decode("utf-8", errors="replace")
                parsed_chap_lines = parse_uploaded_chapter_lines_txt(text)

                staged_txt = txt_dir / filename
                staged_txt.write_text(text, encoding="utf-8")

                stem = Path(filename).stem.replace("_split_lines", "").replace("_after_llm", "")
                state["doc_stem"] = stem or "resumed_doc"
                state["split_lines_txt_path"] = str(staged_txt)
                state["chapter_lines"] = parsed_chap_lines

                total_lines = sum(len(ls) for ls in parsed_chap_lines.values())
                msg = (
                    f"Resumed from '{staged_txt.name}': loaded {len(parsed_chap_lines)} chapter(s) "
                    f"and {total_lines} sentence lines (skipped earlier steps)."
                )
                step3_log.set_text(msg)
                rebuild_per_chapter_bars(parsed_chap_lines)
                _notify(msg, "positive")
            except Exception as exc:
                _notify(f"Could not resume from .txt: {exc}", "negative")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Add Chapter", on_click=add_chapter_row, icon="add").props("outline").classes("col")
            ui.button(
                "Save Split as New .txt",
                on_click=save_step3_new_txt,
                icon="save_as",
            ).props("color=secondary").classes("col")

        ui.upload(
            label="Upload Valid .txt to Resume at Step 3 / Step 4",
            on_upload=on_resume_txt_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.txt").classes("w-full q-mt-xs")

        rebuild_chapters_ui()

    # =========================================================================
    # STEPS 4, 5 & 6: ONE CHAPTER AT A TIME (PER-CHAPTER BAR + DIFF & RESUME FILES)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Steps 4, 5 & 6 — Chapter-by-Chapter Scan, JSON Filter & Grounding").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Processes ONE chapter at a time with its own progress bar. Saves separate diff files "
            "(*_before_llm.txt, *_after_llm.txt, *.diff) and resumable checkpoint/JSON files (*_checkpoint.json, "
            "*_words_by_chapter.json, *_grounded.json)."
        ).classes("text-caption text-grey-7 q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            ui.input(
                label="Ollama Base URL",
                value=state.get("ollama_url", OLLAMA_BASE_URL),
                on_change=lambda e: state.update({"ollama_url": str(e.value or OLLAMA_BASE_URL)}),
            ).classes("col")

            ui.input(
                label="3-Line Scan Model",
                value=state.get("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"])),
                on_change=lambda e: state.update(
                    {"txt_scan_model": str(e.value or OLLAMA_TXT_SCAN_CONFIG["model"])}
                ),
            ).classes("col")

            ui.input(
                label="Grounding Model",
                value=state.get("grounding_model", str(OLLAMA_GROUNDING_CONFIG["model"])),
                on_change=lambda e: state.update(
                    {"grounding_model": str(e.value or OLLAMA_GROUNDING_CONFIG["model"])}
                ),
            ).classes("col")

        force_regen_switch = ui.switch("Re-ground already processed words", value=False)
        pipeline_log = ui.label("Idle. Ready to process chapters one by one.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )

        # Container holding ONE loading bar per chapter.
        chapter_bars_container = ui.column().classes("w-full q-gutter-sm q-mt-sm")

        def rebuild_per_chapter_bars(chap_lines_map: dict[str, list[str]]) -> None:
            per_chap_bars.clear()
            per_chap_labels.clear()
            chapter_bars_container.clear()

            if not chap_lines_map:
                return

            stem = str(state.get("doc_stem") or "document")
            with chapter_bars_container:
                for chap_name, lines in chap_lines_map.items():
                    c_slug = safe_slug(chap_name)
                    ckpt_file = output_dir / f"{stem}_{c_slug}_checkpoint.json"
                    ckpt_note = " | checkpoint found" if ckpt_file.exists() else ""

                    with ui.card().classes("w-full q-pa-sm bg-grey-1"):
                        lbl = ui.label(
                            f"{chap_name} ({len(lines)} lines) — waiting{ckpt_note}"
                        ).classes("text-caption font-bold text-grey-9")
                        bar = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs")
                        per_chap_labels[chap_name] = lbl
                        per_chap_bars[chap_name] = bar

        async def on_resume_chapter_txt_upload(e: events.UploadEventArguments) -> None:
            """Upload a valid .txt file to resume Steps 4-6 directly."""
            try:
                filename, raw = await _read_upload(e)
                if Path(filename).suffix.lower() != ".txt":
                    _notify("Please upload a valid .txt file.", "warning")
                    return

                text = raw.decode("utf-8", errors="replace")
                parsed_lines = parse_uploaded_chapter_lines_txt(text)
                staged = txt_dir / filename
                staged.write_text(text, encoding="utf-8")

                stem = Path(filename).stem.replace("_after_llm", "").replace("_split_lines", "")
                state["doc_stem"] = stem or "resumed_doc"
                state["chapter_lines"] = parsed_lines
                rebuild_per_chapter_bars(parsed_lines)

                msg = f"Loaded '{staged.name}' to resume Steps 4–6 ({len(parsed_lines)} chapter(s))."
                pipeline_log.set_text(msg)
                _notify(msg, "positive")
            except Exception as exc:
                _notify(f"Resume .txt upload failed: {exc}", "negative")

        ui.upload(
            label="Upload Valid .txt to Resume Steps 4–6",
            on_upload=on_resume_chapter_txt_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.txt").classes("w-full q-mt-xs")

        async def test_ollama() -> None:
            url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            _notify(f"Checking Ollama connection at {url}...", "info")
            try:
                models = await asyncio.to_thread(check_ollama_connection, url)
                msg = f"Ollama reachable. Available models: {', '.join(models) or 'none'}"
                pipeline_log.set_text(msg)
                _notify(msg, "positive")
            except Exception as exc:
                pipeline_log.set_text(str(exc))
                _notify(str(exc), "negative")

        async def start_chapter_pipeline() -> None:
            chap_lines_map: dict[str, list[str]] = dict(state.get("chapter_lines") or {})
            if not chap_lines_map:
                # If user split pages in Step 3 without clicking "Save Split as New .txt", do it now.
                pages = _get_pages()
                if pages:
                    stem = str(state.get("doc_stem") or "document")
                    new_txt = txt_dir / f"{stem}_split_lines.txt"
                    max_chars = int(state.get("max_line_chars", DEFAULT_MAX_LINE_CHARS))
                    _, chap_lines_map, saved_p = await asyncio.to_thread(
                        apply_chapter_split_and_save_txt,
                        pages,
                        chapters,
                        new_txt,
                        max_chars,
                    )
                    state["chapter_lines"] = chap_lines_map
                    state["split_lines_txt_path"] = str(saved_p)
                    _notify(f"Auto-saved split lines to '{saved_p.name}'.", "info")
                else:
                    _notify("Upload a document or a valid .txt file first.", "warning")
                    return

            rebuild_per_chapter_bars(chap_lines_map)

            client = ui.context.client
            run_stop_event.clear()
            start_btn.disable()
            stop_btn.enable()

            stem = str(state.get("doc_stem") or "document")
            lang = str(state.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE).strip().lower()
            max_chars = int(state.get("max_line_chars", DEFAULT_MAX_LINE_CHARS))
            base_url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()

            scan_cfg = {
                **OLLAMA_TXT_SCAN_CONFIG,
                "model": str(state.get("txt_scan_model") or OLLAMA_TXT_SCAN_CONFIG["model"]).strip(),
            }
            ground_cfg = {
                **OLLAMA_GROUNDING_CONFIG,
                "model": str(state.get("grounding_model") or OLLAMA_GROUNDING_CONFIG["model"]).strip(),
            }

            granted_path = find_granted_json(lang, stop_words_dir=stop_words_dir)
            granted_words: set[str] | None = None
            if granted_path is not None:
                granted_words = await asyncio.to_thread(load_granted_words, granted_path)
                _notify(f"Loaded granted filter '{granted_path.name}' ({len(granted_words)} words).", "info")
            else:
                warn = f"Warning: No granted JSON found in '{stop_words_dir}' for '{lang}'. Keeping all words."
                _notify(warn, "warning")

            def _on_chapter_progress(info: dict[str, Any]) -> None:
                chap_name = str(info.get("chapter") or "")
                c_idx = int(info.get("chapter_index") or 1)
                c_tot = int(info.get("chapter_total") or 1)
                stage = str(info.get("stage") or "")
                done = int(info.get("done") or 0)
                tot = max(int(info.get("total") or 1), 1)
                ratio = 1.0 if stage == "chapter_complete" else min(max(done / tot, 0.0), 1.0)
                speed = float(info.get("speed") or 0.0)
                eta_str = _format_eta(info.get("eta"))
                detail = str(info.get("detail") or "")

                bar_text = (
                    f"[{c_idx}/{c_tot}] {chap_name} — {stage}: {done}/{tot} ({ratio * 100:.0f}%) "
                    f"| {speed:.2f}/s | ETA {eta_str} | {detail}"
                )

                def _apply() -> None:
                    if chap_name in per_chap_bars:
                        per_chap_bars[chap_name].value = ratio
                    if chap_name in per_chap_labels:
                        per_chap_labels[chap_name].set_text(bar_text)
                    pipeline_log.set_text(bar_text)

                with client:
                    _apply()

            try:
                _notify("Starting chapter-by-chapter processing...", "info")
                words_by_chap, grounded_data, stopped = await asyncio.to_thread(
                    process_chapters_one_by_one,
                    stem,
                    chap_lines_map,
                    txt_dir,
                    output_dir,
                    granted_words,
                    lang,
                    max_chars,
                    scan_cfg,
                    ground_cfg,
                    base_url,
                    bool(force_regen_switch.value),
                    run_stop_event,
                    _on_chapter_progress,
                )
                state["words_by_chapter"] = words_by_chap
                state["grounded_chapter_data"] = grounded_data

                msg = (
                    f"Stopped cleanly and saved checkpoint/diff files for '{stem}'."
                    if stopped
                    else f"Completed all chapters for '{stem}'. Diff & grounded files saved."
                )
                pipeline_log.set_text(msg)
                _notify(msg, "warning" if stopped else "positive")
            except Exception as exc:
                pipeline_log.set_text(f"Error: {exc}")
                _notify(f"Pipeline error: {exc}", "negative")
            finally:
                run_stop_event.clear()
                stop_btn.disable()
                start_btn.enable()

        def request_stop() -> None:
            run_stop_event.set()
            stop_btn.disable()
            _notify("Stop requested — finishing current item and saving checkpoint...", "info")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Test Ollama", on_click=test_ollama, icon="wifi_tethering").props("outline")
            start_btn = ui.button(
                "Start Chapter-by-Chapter Pipeline",
                on_click=start_chapter_pipeline,
                icon="play_arrow",
            ).props("color=primary").classes("col")
            stop_btn = ui.button(
                "Stop & Save Checkpoint",
                on_click=request_stop,
                icon="stop",
            ).props("color=negative outline").classes("col")
            stop_btn.disable()

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button(
                "Inspect Chapter Word JSON",
                on_click=lambda: open_popup(
                    "First-Appearance Chapter Words",
                    "words_by_chapter",
                    "{stem}_words_by_chapter.json",
                ),
                icon="list_alt",
            ).props("outline").classes("col")

            ui.button(
                "Inspect Grounded JSON",
                on_click=lambda: open_popup(
                    "Categorized & Grounded Chapter JSON",
                    "grounded_chapter_data",
                    "{stem}_grounded.json",
                ),
                icon="code",
            ).props("outline").classes("col")

        initial_chap_lines: dict[str, list[str]] = state.get("chapter_lines") or {}
        if initial_chap_lines:
            rebuild_per_chapter_bars(initial_chap_lines)