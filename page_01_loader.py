"""Unified NiceGUI UI for:
- Steps 1 & 2: Upload document -> extract page-marked first .txt (safe OCR),
- Step 3: Manual chapter split by pages -> save new sentence-line .txt (or upload .txt to resume),
- Steps 4, 5 & 6 (no grounding): process ONE chapter at a time with one loading bar per chapter,
  writing `<stem>_<chap>_after_llm.txt` for diffing and `<stem>_<chap>_checkpoint.json` to resume
  next session, and building `<stem>_words_by_chapter.json` from `after_llm.txt` + `granted_<lang>.json`.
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
    safe_slug,
    save_json_file,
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
    """Render the pipeline UI with per-chapter progress bars, diff-ready after_llm.txt,
    checkpoint resume files, .txt resume uploads, and under-the-hood notifications.
    """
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

    state.setdefault("ollama_url", OLLAMA_BASE_URL)
    state.setdefault("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"]))

    run_stop_event = threading.Event()
    per_chap_bars: dict[str, ui.linear_progress] = {}
    per_chap_labels: dict[str, ui.label] = {}

    def _notify(msg: str, kind: str = "info") -> None:
        """Notify the user about what happens under the hood."""
        ui.notify(msg, type=kind)

    # =========================================================================
    # POPUP JSON INSPECTOR & EDITOR (WORDS_BY_CHAPTER.JSON)
    # =========================================================================
    with ui.dialog() as json_dialog, ui.card().classes("w-full max-w-3xl q-pa-md"):
        popup_title = ui.label("words_by_chapter.json Inspector").classes("text-h6 font-bold")
        popup_meta = ui.label("").classes("text-caption text-grey-7 q-mb-xs")

        with ui.scroll_area().classes("w-full h-96 border rounded q-pa-xs"):
            json_editor = ui.textarea(
                label="Editable JSON",
                value="{}",
            ).props("autogrow outlined").classes("w-full font-mono text-xs")

        async def save_popup_json() -> None:
            try:
                updated = parse_edited_json_payload(json_editor.value or "{}")
                state["words_by_chapter"] = updated
                stem = str(state.get("doc_stem") or "document")
                out_p = output_dir / f"{stem}_words_by_chapter.json"
                await asyncio.to_thread(save_json_file, updated, out_p)
                _notify(f"Saved '{out_p.name}' to disk.", "positive")
                json_dialog.close()
            except Exception as exc:
                _notify(f"Invalid JSON: {exc}", "negative")

        def download_popup_json() -> None:
            stem = str(state.get("doc_stem") or "document")
            out_p = output_dir / f"{stem}_words_by_chapter.json"
            if out_p.exists():
                ui.download(str(out_p))
                _notify(f"Downloading '{out_p.name}'.", "info")
            else:
                _notify("No words_by_chapter.json file found on disk yet.", "warning")

        with ui.row().classes("w-full justify-end q-mt-md q-gutter-sm"):
            ui.button("Download JSON", on_click=download_popup_json, icon="download").props("outline")
            ui.button("Close", on_click=json_dialog.close).props("flat")
            ui.button("Save Changes", on_click=save_popup_json, icon="save").props("color=primary")

    def open_words_json_popup() -> None:
        payload = state.get("words_by_chapter") or {}
        if not payload:
            _notify("No words_by_chapter.json generated yet.", "warning")
            return
        stem = str(state.get("doc_stem") or "document")
        out_p = output_dir / f"{stem}_words_by_chapter.json"
        popup_title.set_text("words_by_chapter.json Inspector")
        popup_meta.set_text(f"Disk file: {out_p.name}")
        json_editor.value = json.dumps(payload, ensure_ascii=False, indent=2)
        json_editor.update()
        json_dialog.open()

    ui.label("Chapter Word Indexer Pipeline").classes("text-h5 font-bold")
    ui.label(
        "1–2. Upload & extract page .txt → 3. Manual chapter split to new .txt (or resume via .txt) → "
        "4–6. One chapter at a time (3-line Ollama scan → after_llm.txt + checkpoint → words_by_chapter.json + granted filter)."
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

                _notify(f"Saved '{filename}' to {upload_dir}. Extracting page-marked .txt...", "info")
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
        ui.label("Step 3 — Manual Chapter Split → New .txt (or Upload .txt to Resume)").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Split chapters using page numbers/labels, save as a new sentence-line .txt file, "
            "or upload a valid .txt file to resume from here."
        ).classes("text-caption text-grey-7 q-mb-xs")

        chapters: list[dict[str, str]] = list(state.get("chapter_defs") or [])
        page_summary = ui.label("No page segments loaded yet.").classes("text-caption text-grey-7")
        range_preview = ui.label("").classes("text-caption text-grey-8 q-mt-xs")
        chapters_box = ui.column().classes("w-full q-gutter-sm q-mt-xs")
        step3_log = ui.label("Step 3 output .txt not created yet.").classes(
            "text-body2 text-grey-8 q-mt-xs break-all"
        )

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
                page_summary.set_text("No pages loaded yet (or resumed directly from a .txt).")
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
                _notify("No page segments loaded. Upload a document or resume with a .txt.", "warning")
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

        async def on_resume_from_step3_txt(e: events.UploadEventArguments) -> None:
            """Upload a valid .txt file to resume from Step 3."""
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
                    f"Resumed at Step 3 from '{staged_txt.name}': {len(parsed_chap_lines)} chapter(s), "
                    f"{total_lines} lines ready."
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
            label="Upload Valid .txt to Resume at Step 3",
            on_upload=on_resume_from_step3_txt,
            auto_upload=True,
            max_files=1,
        ).props("accept=.txt").classes("w-full q-mt-xs")

        rebuild_chapters_ui()

    # =========================================================================
    # STEPS 4, 5 & 6: ONE CHAPTER AT A TIME (NO GROUNDING, AFTER_LLM + CHECKPOINT)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("Steps 4, 5 & 6 — Chapter-by-Chapter 3-Line Scan & words_by_chapter.json").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Processes ONE chapter at a time with one progress bar per chapter. Saves "
            "*_<chap>_after_llm.txt (for diffing) and *_<chap>_checkpoint.json (to stop & resume "
            "next session), then builds *_words_by_chapter.json from after_llm.txt + granted_<lang>.json."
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
                    after_file = txt_dir / f"{stem}_{c_slug}_after_llm.txt"
                    status_bits: list[str] = []
                    if ckpt_file.exists():
                        status_bits.append("checkpoint saved")
                    if after_file.exists():
                        status_bits.append("after_llm.txt ready")
                    suffix = f" ({', '.join(status_bits)})" if status_bits else ""

                    with ui.card().classes("w-full q-pa-sm bg-grey-1"):
                        lbl = ui.label(
                            f"{chap_name} ({len(lines)} lines) — waiting{suffix}"
                        ).classes("text-caption font-bold text-grey-9")
                        bar = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs")
                        per_chap_labels[chap_name] = lbl
                        per_chap_bars[chap_name] = bar

        async def on_resume_steps_456_txt(e: events.UploadEventArguments) -> None:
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
            on_upload=on_resume_steps_456_txt,
            auto_upload=True,
            max_files=1,
        ).props("accept=.txt").classes("w-full q-mt-xs")

        async def test_ollama() -> None:
            url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            _notify(f"Checking Ollama at {url}...", "info")
            try:
                models = await asyncio.to_thread(check_ollama_connection, url)
                msg = f"Ollama reachable. Models: {', '.join(models) or 'none'}"
                pipeline_log.set_text(msg)
                _notify(msg, "positive")
            except Exception as exc:
                pipeline_log.set_text(str(exc))
                _notify(str(exc), "negative")

        async def start_chapter_pipeline() -> None:
            chap_lines_map: dict[str, list[str]] = dict(state.get("chapter_lines") or {})
            if not chap_lines_map:
                pages = _get_pages()
                if pages:
                    stem = str(state.get("doc_stem") or "document")
                    new_txt = txt_dir / f"{stem}_split_lines.txt"
                    max_chars = int(state.get("max_line_chars", DEFAULT_MAX_LINE_CHARS))
                    _notify(f"Auto-saving split lines to '{new_txt.name}'...", "info")
                    _, chap_lines_map, saved_p = await asyncio.to_thread(
                        apply_chapter_split_and_save_txt,
                        pages,
                        chapters,
                        new_txt,
                        max_chars,
                    )
                    state["chapter_lines"] = chap_lines_map
                    state["split_lines_txt_path"] = str(saved_p)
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

            granted_path = find_granted_json(lang, stop_words_dir=stop_words_dir)
            granted_words: set[str] | None = None
            if granted_path is not None:
                granted_words = await asyncio.to_thread(load_granted_words, granted_path)
                _notify(f"Applying granted filter '{granted_path.name}' ({len(granted_words)} words).", "info")
            else:
                _notify(
                    f"Warning: No granted JSON found in '{stop_words_dir}' for '{lang}'. Keeping all words.",
                    "warning",
                )

            def _on_chapter_progress(info: dict[str, Any]) -> None:
                chap_name = str(info.get("chapter") or "")
                c_idx = int(info.get("chapter_index") or 1)
                c_tot = int(info.get("chapter_total") or 1)
                done = int(info.get("done") or 0)
                tot = max(int(info.get("total") or 1), 1)
                ratio = 1.0 if info.get("completed") else min(max(done / tot, 0.0), 1.0)
                speed = float(info.get("speed") or 0.0)
                eta_str = _format_eta(info.get("eta"))
                detail = str(info.get("detail") or "")

                bar_text = (
                    f"[{c_idx}/{c_tot}] {chap_name}: {done}/{tot} lines ({ratio * 100:.0f}%) "
                    f"| {speed:.2f} l/s | ETA {eta_str} | {detail}"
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
                _notify("Processing chapters one by one via 3-line Ollama scan...", "info")
                words_by_chap, after_llm_map, stopped = await asyncio.to_thread(
                    process_chapters_one_by_one,
                    stem,
                    chap_lines_map,
                    txt_dir,
                    output_dir,
                    granted_words,
                    lang,
                    max_chars,
                    scan_cfg,
                    base_url,
                    run_stop_event,
                    _on_chapter_progress,
                )
                state["words_by_chapter"] = words_by_chap
                state["chapter_lines"] = after_llm_map

                words_json_file = output_dir / f"{stem}_words_by_chapter.json"
                msg = (
                    f"Stopped & saved checkpoint + '{words_json_file.name}' from after_llm.txt."
                    if stopped
                    else f"Completed chapters & saved '{words_json_file.name}' from after_llm.txt."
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
            _notify("Stopping after current line — checkpoint & words_by_chapter.json will be saved...", "info")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            ui.button("Test Ollama", on_click=test_ollama, icon="wifi_tethering").props("outline")
            start_btn = ui.button(
                "Start Chapter Pipeline",
                on_click=start_chapter_pipeline,
                icon="play_arrow",
            ).props("color=primary").classes("col")
            stop_btn = ui.button(
                "Stop & Save Checkpoint",
                on_click=request_stop,
                icon="stop",
            ).props("color=negative outline").classes("col")
            stop_btn.disable()

        ui.button(
            "Inspect words_by_chapter.json (Popup Editor)",
            on_click=open_words_json_popup,
            icon="list_alt",
        ).props("outline").classes("w-full q-mt-xs")

        initial_chap_lines: dict[str, list[str]] = state.get("chapter_lines") or {}
        if initial_chap_lines:
            rebuild_per_chapter_bars(initial_chap_lines)