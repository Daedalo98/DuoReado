"""NiceGUI Page 2 (/setup):
- User login (existing user_*.json dropdown + password) and account creation (salted PBKDF2),
- Book (*_words_by_chapter.json) selection or upload + chapter mastery breakdown & chapter picker,
- Configurable batching + two-stage Ollama enrichment (Stage 1 original -> Stage 2 English) with
  incremental saves to enriched_words_<lang>.json,
- Radial 8-choice touch drag-and-drop (both HTML5 drag/drop and mobile touchstart/touchmove/touchend
  hit-testing, plus tap-to-match fallback) word-matching game with instant green/red feedback,
  seen=5 first-encounter rule, immediate user_<username>.json saves, and a dedicated Previous Word
  card with explanations + "Report Previous Word" red-flag button.
"""

from __future__ import annotations

import asyncio
import math
import threading
from pathlib import Path
from typing import Any

from nicegui import events, ui

from config import (
    DEFAULT_SOURCE_LANGUAGE,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_STAGE1_ORIGINAL_CONFIG,
    OLLAMA_STAGE2_ENGLISH_CONFIG,
    OUTPUT_DIR,
    SETUP_BATCH_SIZE,
    SETUP_PERC_OLD_WORDS,
    TXT_DIR,
    USERS_DIR,
)
from loading_functions import normalize_word
from setup_functions import (
    authenticate_user,
    build_radial_options,
    build_training_batch,
    clamp_batch_size,
    clamp_perc_old_words,
    compute_chapter_mastery_summary,
    create_user_account,
    enrich_words_incrementally,
    flag_word_in_enriched_store,
    list_existing_users,
    list_words_by_chapter_files,
    load_enriched_words,
    load_user_profile,
    load_words_by_chapter_file,
    record_user_match_result,
    sanitize_username,
)


async def _read_upload_bytes(e: events.UploadEventArguments) -> tuple[str, bytes]:
    """Read uploaded filename and raw bytes across NiceGUI upload event variants."""
    if hasattr(e, "file") and e.file is not None:
        return Path(e.file.name).name, await e.file.read()
    filename = Path(getattr(e, "name", "upload.json")).name
    content = getattr(e, "content", None)
    if content is None:
        raise ValueError("Upload contained no file data.")
    raw = content.read()
    data = await raw if asyncio.iscoroutine(raw) else raw
    return filename, data


# 8 compass coordinates around a 100x100% arena (center is at 50%, 50%)
_RADIAL_POSITIONS: tuple[tuple[float, float], ...] = tuple(
    (
        round(50.0 + 36.0 * math.cos(math.radians(-90 + i * 45)), 2),
        round(50.0 + 36.0 * math.sin(math.radians(-90 + i * 45)), 2),
    )
    for i in range(8)
)


def render_setup_page(
    output_dir: Path = OUTPUT_DIR,
    users_dir: Path = USERS_DIR,
    txt_dir: Path = TXT_DIR,
) -> None:
    """Render Page 2 (/setup) with mobile-friendly touch controls and desktop layout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    users_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    page_client = ui.context.client
    state = page_client.storage
    state.setdefault("setup_lang", DEFAULT_SOURCE_LANGUAGE)
    state.setdefault("logged_in_user", "")
    state.setdefault("selected_book_path", "")
    state.setdefault("words_by_chapter", {})
    state.setdefault("selected_chapter", "__ALL__")
    state.setdefault("batch_size", SETUP_BATCH_SIZE)
    state.setdefault("perc_old_words", SETUP_PERC_OLD_WORDS)
    state.setdefault("ollama_url", OLLAMA_BASE_URL)
    state.setdefault("stage1_model", str(OLLAMA_STAGE1_ORIGINAL_CONFIG["model"]))
    state.setdefault("stage2_model", str(OLLAMA_STAGE2_ENGLISH_CONFIG["model"]))

    active_profile: dict[str, Any] | None = None
    active_enriched: dict[str, Any] = load_enriched_words(
        str(state.get("setup_lang") or DEFAULT_SOURCE_LANGUAGE),
        output_dir=output_dir,
    )
    current_batch: list[dict[str, Any]] = []
    batch_index: int = 0
    current_options: list[dict[str, Any]] = []
    previous_word_record: dict[str, Any] | None = None
    enrich_stop_event = threading.Event()
    advancing_lock = asyncio.Lock()

    def _notify(msg: str, kind: str = "info") -> None:
        with page_client:
            ui.notify(msg, type=kind)

    def _current_lang() -> str:
        return str(state.get("setup_lang") or DEFAULT_SOURCE_LANGUAGE).strip().lower()

    def _refresh_active_profile() -> dict[str, Any] | None:
        nonlocal active_profile
        uname = sanitize_username(str(state.get("logged_in_user") or ""))
        if not uname:
            active_profile = None
            return None
        try:
            active_profile = load_user_profile(uname, users_dir=users_dir)
            return active_profile
        except Exception:
            active_profile = None
            return None

    def _candidate_words_for_selection() -> dict[str, int]:
        wbc: dict[str, dict[str, int]] = dict(state.get("words_by_chapter") or {})
        if not wbc:
            return {}
        chosen = str(state.get("selected_chapter") or "__ALL__")
        if chosen == "__ALL__" or chosen not in wbc:
            merged: dict[str, int] = {}
            for chap_words in wbc.values():
                if not isinstance(chap_words, dict):
                    continue
                for w, freq in chap_words.items():
                    nw = normalize_word(w)
                    if nw:
                        merged[nw] = max(merged.get(nw, 0), int(freq or 1))
            return merged
        return {
            normalize_word(w): int(freq or 1)
            for w, freq in (wbc.get(chosen) or {}).items()
            if normalize_word(w)
        }

    # =========================================================================
    # SECTION 1: USER LOGIN & ACCOUNT CREATION
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("1. User Account & Login").classes("text-subtitle1 font-bold q-mb-xs")

        existing_users = list_existing_users(users_dir=users_dir)
        initial_user = str(state.get("logged_in_user") or "")
        auth_status = ui.label(
            f"Logged in as '{initial_user}'."
            if initial_user and initial_user in existing_users
            else "Not logged in. Log in or create a user to track mastery."
        ).classes("text-body2 text-grey-8 q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            lang_opts = {code: cfg["label"] for code, cfg in LANGUAGE_CONFIGS.items()}
            lang_select = ui.select(
                options=lang_opts,
                value=_current_lang(),
                label="Source Language",
            ).classes("w-full sm:w-56")

            user_select = ui.select(
                options=existing_users,
                value=initial_user if initial_user in existing_users else None,
                label="Existing User (user_*.json)",
            ).classes("col")

        password_input = ui.input(
            label="Password",
            password=True,
            password_toggle_button=True,
        ).classes("w-full q-mt-xs")

        def _on_lang_change(e: events.ValueChangeEventArguments) -> None:
            nonlocal active_enriched
            new_lang = str(e.value or DEFAULT_SOURCE_LANGUAGE).strip().lower()
            state["setup_lang"] = new_lang
            active_enriched = load_enriched_words(new_lang, output_dir=output_dir)
            refresh_chapter_mastery_ui()
            refresh_previous_word_card(previous_word_record)
            _notify(f"Switched language to '{new_lang}'.", "info")

        lang_select.on_value_change(_on_lang_change)

        async def handle_login() -> None:
            nonlocal active_profile
            selected_u = str(user_select.value or "").strip()
            pw = str(password_input.value or "")
            if not selected_u:
                _notify("Select an existing user from the dropdown.", "warning")
                return
            try:
                prof = await asyncio.to_thread(
                    authenticate_user, selected_u, pw, users_dir=users_dir
                )
                active_profile = prof
                state["logged_in_user"] = prof["username"]
                password_input.value = ""
                password_input.update()
                user_file = users_dir / f"user_{prof['username']}.json"
                msg = f"Logged in as '{prof['username']}' ({user_file.name})."
                auth_status.set_text(msg)
                refresh_chapter_mastery_ui()
                _notify(msg, "positive")
            except Exception as exc:
                _notify(f"Login failed: {exc}", "negative")

        with ui.row().classes("w-full q-gutter-sm q-mt-sm"):
            ui.button("Log In", on_click=handle_login, icon="login").props("color=primary").classes("col")

        with ui.expansion("Create New User Account", icon="person_add").classes("w-full q-mt-sm"):
            new_user_inp = ui.input(label="New Username (e.g. alice)").classes("w-full q-mb-xs")
            new_pass_inp = ui.input(
                label="New Password (min 4 chars)",
                password=True,
                password_toggle_button=True,
            ).classes("w-full q-mb-xs")

            async def submit_new_user() -> None:
                nonlocal active_profile
                try:
                    prof, saved_p = await asyncio.to_thread(
                        create_user_account,
                        str(new_user_inp.value or ""),
                        str(new_pass_inp.value or ""),
                        users_dir=users_dir,
                    )
                    active_profile = prof
                    state["logged_in_user"] = prof["username"]
                    new_user_inp.value = ""
                    new_pass_inp.value = ""
                    new_user_inp.update()
                    new_pass_inp.update()
                    users_now = list_existing_users(users_dir=users_dir)
                    user_select.options = users_now
                    user_select.value = prof["username"]
                    user_select.update()
                    msg = f"Created & logged in as '{prof['username']}' ({saved_p.name})."
                    auth_status.set_text(msg)
                    refresh_chapter_mastery_ui()
                    _notify(msg, "positive")
                except Exception as exc:
                    _notify(f"Create user error: {exc}", "negative")

            ui.button("Create Account", on_click=submit_new_user, icon="check").props(
                "color=secondary unelevated"
            ).classes("w-full")

    # =========================================================================
    # SECTION 2: BOOK (*_WORDS_BY_CHAPTER.JSON) & CHAPTER MASTERY SELECTION
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("2. Book Selection & Chapter Mastery").classes("text-subtitle1 font-bold q-mb-xs")

        book_files = list_words_by_chapter_files(output_dir=output_dir)
        book_options = {str(p): p.name for p in book_files}
        book_status = ui.label("Select a *_words_by_chapter.json file or upload one.").classes(
            "text-body2 text-grey-8 q-mb-xs break-all"
        )

        with ui.row().classes("w-full items-center q-gutter-sm"):
            book_select = ui.select(
                options=book_options,
                value=state.get("selected_book_path") if str(state.get("selected_book_path")) in book_options else None,
                label="Available *_words_by_chapter.json",
            ).classes("col")

            chapter_select = ui.select(
                options={"__ALL__": "All chapters in order"},
                value=str(state.get("selected_chapter") or "__ALL__"),
                label="Training Chapter",
            ).classes("w-full sm:w-60")

        mastery_container = ui.column().classes("w-full q-gutter-xs q-mt-sm")

        def refresh_chapter_mastery_ui() -> None:
            prof = _refresh_active_profile()
            wbc: dict[str, dict[str, int]] = dict(state.get("words_by_chapter") or {})
            chap_opts: dict[str, str] = {"__ALL__": "All chapters in order"}
            for c_name in wbc:
                chap_opts[c_name] = c_name
            chapter_select.options = chap_opts
            cur_chap = str(state.get("selected_chapter") or "__ALL__")
            chapter_select.value = cur_chap if cur_chap in chap_opts else "__ALL__"
            chapter_select.update()

            mastery_container.clear()
            if not wbc:
                mastery_container.update()
                return

            summaries = compute_chapter_mastery_summary(wbc, prof, lang=_current_lang())
            with mastery_container:
                for s in summaries:
                    with ui.card().classes("w-full q-pa-xs q-px-sm bg-grey-1"):
                        ui.label(
                            f"{s['chapter']}: {s['seen_words']}/{s['total_words']} words seen "
                            f"| Avg mastery: {s['avg_mastery_pct']}% "
                            f"({s['unseen_words']} unseen)"
                        ).classes("text-caption font-medium text-grey-9")
            mastery_container.update()

        async def load_selected_book(path_str: str | None) -> None:
            if not path_str:
                return
            try:
                p = Path(path_str)
                loaded = await asyncio.to_thread(load_words_by_chapter_file, p)
                state["selected_book_path"] = str(p)
                state["words_by_chapter"] = loaded
                state["selected_chapter"] = "__ALL__"
                total_w = sum(len(v) for v in loaded.values())
                msg = f"Loaded '{p.name}' ({len(loaded)} chapters, {total_w} indexed words)."
                book_status.set_text(msg)
                refresh_chapter_mastery_ui()
                _notify(msg, "positive")
            except Exception as exc:
                _notify(f"Failed to load book JSON: {exc}", "negative")

        book_select.on_value_change(lambda e: asyncio.create_task(load_selected_book(e.value)))
        chapter_select.on_value_change(
            lambda e: state.update({"selected_chapter": str(e.value or "__ALL__")})
        )

        async def on_book_upload(e: events.UploadEventArguments) -> None:
            try:
                fname, raw = await _read_upload_bytes(e)
                target = output_dir / fname
                target.write_bytes(raw)
                updated_files = list_words_by_chapter_files(output_dir=output_dir)
                book_select.options = {str(p): p.name for p in updated_files}
                book_select.value = str(target)
                book_select.update()
                await load_selected_book(str(target))
            except Exception as exc:
                _notify(f"Book JSON upload failed: {exc}", "negative")

        ui.upload(
            label="Upload *_words_by_chapter.json",
            on_upload=on_book_upload,
            auto_upload=True,
            max_files=1,
        ).props("accept=.json").classes("w-full q-mt-xs")

    # =========================================================================
    # SECTION 3: BATCH SETTINGS & TWO-STAGE OLLAMA ENRICHMENT (STAGES 1 & 2)
    # =========================================================================
    with ui.card().classes("w-full q-pa-md q-mb-md"):
        ui.label("3. Batch Settings & Two-Stage Ollama Enrichment").classes(
            "text-subtitle1 font-bold q-mb-xs"
        )
        ui.label(
            "Stage 1 analyzes category, lemma, variations & original-language explanation; "
            "Stage 2 generates English translations & explanation. Saved incrementally to "
            "enriched_words_<lang>.json."
        ).classes("text-caption text-grey-7 q-mb-xs")

        with ui.row().classes("w-full items-center q-gutter-sm"):
            batch_num = ui.number(
                label="Batch Size (min 8)",
                value=clamp_batch_size(state.get("batch_size", SETUP_BATCH_SIZE)),
                min=8,
                max=100,
                step=1,
            ).classes("w-full sm:w-44")

            old_pct_num = ui.number(
                label="% Old Words (0–100)",
                value=clamp_perc_old_words(state.get("perc_old_words", SETUP_PERC_OLD_WORDS)),
                min=0,
                max=100,
                step=5,
            ).classes("w-full sm:w-48")

        def _sync_batch_params() -> None:
            b = clamp_batch_size(batch_num.value or SETUP_BATCH_SIZE)
            p = clamp_perc_old_words(
                old_pct_num.value if old_pct_num.value is not None else SETUP_PERC_OLD_WORDS
            )
            state["batch_size"] = b
            state["perc_old_words"] = p
            batch_num.value = b
            old_pct_num.value = p

        batch_num.on_value_change(lambda _: _sync_batch_params())
        old_pct_num.on_value_change(lambda _: _sync_batch_params())

        with ui.expansion("Ollama Stage 1 & Stage 2 Models", icon="tune").classes("w-full q-mt-xs"):
            ui.input(
                label="Ollama Base URL",
                value=str(state.get("ollama_url") or OLLAMA_BASE_URL),
                on_change=lambda e: state.update({"ollama_url": str(e.value or OLLAMA_BASE_URL)}),
            ).classes("w-full q-mb-xs")
            ui.input(
                label="Stage 1 Model (Original Language)",
                value=str(state.get("stage1_model") or OLLAMA_STAGE1_ORIGINAL_CONFIG["model"]),
                on_change=lambda e: state.update(
                    {"stage1_model": str(e.value or OLLAMA_STAGE1_ORIGINAL_CONFIG["model"])}
                ),
            ).classes("w-full q-mb-xs")
            ui.input(
                label="Stage 2 Model (English)",
                value=str(state.get("stage2_model") or OLLAMA_STAGE2_ENGLISH_CONFIG["model"]),
                on_change=lambda e: state.update(
                    {"stage2_model": str(e.value or OLLAMA_STAGE2_ENGLISH_CONFIG["model"])}
                ),
            ).classes("w-full")

        enrich_status = ui.label("Idle. Ready for two-stage word enrichment.").classes(
            "text-body2 text-grey-8 q-mt-xs"
        )
        enrich_bar = ui.linear_progress(value=0.0, show_value=False).classes("w-full q-mt-xs")

        async def run_two_stage_enrichment() -> None:
            nonlocal active_enriched
            _sync_batch_params()
            candidates = _candidate_words_for_selection()
            if not candidates:
                _notify("Load a *_words_by_chapter.json book first.", "warning")
                return

            lang = _current_lang()
            base_url = str(state.get("ollama_url") or OLLAMA_BASE_URL).strip()
            s1_cfg = {
                **OLLAMA_STAGE1_ORIGINAL_CONFIG,
                "model": str(
                    state.get("stage1_model") or OLLAMA_STAGE1_ORIGINAL_CONFIG["model"]
                ).strip(),
            }
            s2_cfg = {
                **OLLAMA_STAGE2_ENGLISH_CONFIG,
                "model": str(
                    state.get("stage2_model") or OLLAMA_STAGE2_ENGLISH_CONFIG["model"]
                ).strip(),
            }

            enrich_stop_event.clear()
            enrich_btn.disable()
            stop_enrich_btn.enable()

            def _on_prog(info: dict[str, Any]) -> None:
                done = int(info.get("done") or 0)
                tot = max(int(info.get("total") or 1), 1)
                ratio = min(max(done / tot, 0.0), 1.0)
                word_txt = str(info.get("word") or "")
                saved_fn = str(info.get("saved_file") or "")
                line = f"Enriched {done}/{tot} ({ratio * 100:.0f}%) — '{word_txt}' → {saved_fn}"

                def _ui_update() -> None:
                    enrich_bar.value = ratio
                    enrich_status.set_text(line)
                    enrich_bar.update()
                    enrich_status.update()

                with page_client:
                    _ui_update()

            try:
                _notify("Starting two-stage Ollama enrichment (highest-frequency words first)...", "info")
                store, count, was_stopped = await asyncio.to_thread(
                    enrich_words_incrementally,
                    list(candidates.items()),
                    lang,
                    output_dir,
                    s1_cfg,
                    s2_cfg,
                    base_url,
                    enrich_stop_event,
                    _on_prog,
                )
                active_enriched = store
                msg = (
                    f"Stopped after {count} word(s); saved incrementally to enriched_words_{lang}.json."
                    if was_stopped
                    else f"Completed {count} new word enrichment(s) in enriched_words_{lang}.json."
                )
                enrich_status.set_text(msg)
                enrich_status.update()
                _notify(msg, "warning" if was_stopped else "positive")
            except Exception as exc:
                enrich_status.set_text(f"Enrichment error: {exc}")
                enrich_status.update()
                _notify(f"Enrichment error: {exc}", "negative")
            finally:
                enrich_stop_event.clear()
                stop_enrich_btn.disable()
                enrich_btn.enable()

        def request_stop_enrichment() -> None:
            enrich_stop_event.set()
            stop_enrich_btn.disable()
            _notify("Stopping enrichment after current word (progress already saved)...", "info")

        with ui.row().classes("w-full q-gutter-sm q-mt-xs"):
            enrich_btn = ui.button(
                "Enrich Unenriched Words",
                on_click=run_two_stage_enrichment,
                icon="auto_awesome",
            ).props("color=primary").classes("col")
            stop_enrich_btn = ui.button(
                "Stop Enrichment",
                on_click=request_stop_enrichment,
                icon="stop",
            ).props("color=negative outline").classes("col")
            stop_enrich_btn.disable()

    # =========================================================================
    # SECTION 4: RADIAL 8-OPTION TOUCH DRAG-AND-DROP WORD-MATCHING GAME
    # =========================================================================
    with ui.card().classes("w-full q-pa-md"):
        with ui.row().classes("w-full items-center justify-between q-mb-xs"):
            ui.label("4. Radial Word Match (Touch Drag & Tap)").classes("text-subtitle1 font-bold")
            start_batch_btn = ui.button(
                "New Batch",
                icon="refresh",
            ).props("dense unelevated color=secondary")

        feedback_banner = ui.label(
            "Press 'New Batch' to start matching words. Drag a translation onto the center word or tap it."
        ).classes("text-body2 text-grey-9 q-pa-xs q-mb-sm rounded bg-grey-2 w-full")

        # Radial Arena: 8 translation nodes arranged around the central prompt/drop target
        arena = ui.element("div").style(
            "position: relative; width: 100%; height: 420px; touch-action: none; user-select: none;"
        ).classes("rounded bg-grey-1 border q-pa-xs q-mb-md")

        with arena:
            center_card = ui.card().style(
                "position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); "
                "width: 150px; min-height: 110px; z-index: 2;"
            ).classes("q-pa-sm text-center bg-blue-1 border-2 border-primary flex flex-col justify-center")
            center_card.props('data-drop-target="true"')

            with center_card:
                center_word_lbl = ui.label("—").classes("text-h6 font-bold text-primary break-words")
                center_meta_lbl = ui.label("Drop or tap choice").classes(
                    "text-caption text-grey-8"
                )

            options_layer = ui.element("div").style(
                "position: absolute; inset: 0; z-index: 3; pointer-events: none;"
            )

        # Dedicated Previous Word card (created once at page build time; updated in-place)
        with ui.card().classes("w-full q-pa-sm bg-grey-1 border"):
            ui.label("Previous Word").classes("text-caption font-bold text-uppercase text-grey-7")
            prev_word_title = ui.label("None yet").classes("text-subtitle1 font-bold text-grey-9")
            prev_word_meta = ui.label("").classes("text-caption text-grey-7")
            prev_word_en_exp = ui.label("").classes("text-body2 text-grey-9 q-mt-xs")
            prev_word_orig_exp = ui.label("").classes("text-caption text-grey-8 q-mt-xs italic")

            async def report_previous_word() -> None:
                nonlocal active_enriched, previous_word_record
                if not previous_word_record:
                    _notify("No previous word in this session to report yet.", "warning")
                    return
                w_to_flag = str(previous_word_record.get("word") or "")
                chap_ctx = str(state.get("selected_chapter") or "__ALL__")
                reporter = sanitize_username(str(state.get("logged_in_user") or "guest"))
                lang = _current_lang()
                try:
                    _, saved_path = await asyncio.to_thread(
                        flag_word_in_enriched_store,
                        active_enriched,
                        w_to_flag,
                        lang=lang,
                        reported_by=reporter,
                        chapter=chap_ctx,
                        note="Reported via Report Previous Word button.",
                        output_dir=output_dir,
                    )
                    previous_word_record["flagged"] = True
                    refresh_previous_word_card(previous_word_record, flagged_now=True)
                    _notify(f"Flagged previous word '{w_to_flag}' in {saved_path.name}.", "negative")
                except Exception as exc:
                    _notify(f"Failed to flag previous word: {exc}", "negative")

            ui.button(
                "Report Previous Word",
                on_click=report_previous_word,
                icon="flag",
            ).props("unelevated").classes("w-full q-mt-sm bg-red-700 text-white font-bold")

        def refresh_previous_word_card(
            rec: dict[str, Any] | None = None,
            was_correct: bool | None = None,
            chosen_label: str = "",
            flagged_now: bool = False,
        ) -> None:
            target = rec if rec is not None else previous_word_record
            with page_client:
                if not target:
                    prev_word_title.set_text("None yet")
                    prev_word_meta.set_text("")
                    prev_word_en_exp.set_text("")
                    prev_word_orig_exp.set_text("")
                else:
                    w = str(target.get("word") or "")
                    lemma = str(target.get("lemma") or w)
                    cat = str(target.get("category") or "noun")
                    trans = str(target.get("primary_translation") or "")
                    en_exp = str(target.get("explanation_en") or "").strip()
                    orig_exp = str(target.get("explanation_original") or "").strip()

                    status_bits: list[str] = [f"Lemma: {lemma}", f"Category: {cat}"]
                    if was_correct is True:
                        status_bits.append("✓ Correct")
                    elif was_correct is False:
                        status_bits.append(f"✗ Picked '{chosen_label}'")
                    if flagged_now or target.get("flagged"):
                        status_bits.append("⚑ Flagged")

                    prev_word_title.set_text(f"{w}  →  {trans}")
                    prev_word_meta.set_text(" | ".join(status_bits))
                    prev_word_en_exp.set_text(
                        f"English: {en_exp}" if en_exp else "English: (not enriched yet — run Stage 1 & 2)"
                    )
                    prev_word_orig_exp.set_text(
                        f"Original: {orig_exp}" if orig_exp else ""
                    )

                prev_word_title.update()
                prev_word_meta.update()
                prev_word_en_exp.update()
                prev_word_orig_exp.update()

        # Invisible trigger input so mobile touchmove/touchend drop onto center_card invokes Python cleanly
        touch_drop_trigger = ui.input().style("display: none;")

        async def _on_touch_drop_trigger(e: events.ValueChangeEventArguments) -> None:
            raw_val = str(e.value or "").strip()
            if not raw_val:
                return
            touch_drop_trigger.value = ""
            touch_drop_trigger.update()
            try:
                idx = int(raw_val.split(":")[0])
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < len(current_options):
                opt = current_options[idx]
                await handle_choice_submitted(bool(opt["is_correct"]), str(opt["label"]))

        touch_drop_trigger.on_value_change(_on_touch_drop_trigger)

        async def _handle_center_drop() -> None:
            raw_idx = await ui.run_javascript("window.__radialDraggedIdx ?? -1;")
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < len(current_options):
                opt = current_options[idx]
                await handle_choice_submitted(bool(opt["is_correct"]), str(opt["label"]))

        center_card.on("dragover.prevent", lambda _: None)
        center_card.on(
            "drop.prevent",
            lambda _: asyncio.create_task(_handle_center_drop()),
        )

        def _render_current_round() -> None:
            nonlocal current_options
            with page_client:
                options_layer.clear()

                if not current_batch or batch_index >= len(current_batch):
                    center_card.classes(remove="bg-green-2 bg-red-2 border-positive border-negative")
                    center_card.classes(add="bg-blue-1 border-primary")
                    center_word_lbl.set_text("Batch Complete")
                    center_meta_lbl.set_text("Tap 'New Batch' to continue.")
                    center_word_lbl.update()
                    center_meta_lbl.update()
                    center_card.update()
                    options_layer.update()
                    return

                item = current_batch[batch_index]
                word = str(item["word"])
                cat = str(item.get("category") or "noun")
                pos_txt = f"{batch_index + 1}/{len(current_batch)} • {cat}"

                center_card.classes(remove="bg-green-2 bg-red-2 border-positive border-negative")
                center_card.classes(add="bg-blue-1 border-primary")
                center_word_lbl.set_text(word)
                center_meta_lbl.set_text(pos_txt)

                current_options = build_radial_options(
                    current_item=item,
                    batch=current_batch,
                    pool_words=_candidate_words_for_selection(),
                    enriched_store=active_enriched,
                )

                with options_layer:
                    for opt_idx, opt in enumerate(current_options):
                        label_str = str(opt["label"])
                        is_right = bool(opt["is_correct"])
                        left_pct, top_pct = _RADIAL_POSITIONS[opt_idx % 8]

                        btn = ui.button(
                            label_str,
                            on_click=lambda _, r=is_right, chosen_lbl=label_str: asyncio.create_task(
                                handle_choice_submitted(r, chosen_lbl)
                            ),
                        ).props("unelevated dense").style(
                            f"position: absolute; left: {left_pct}%; top: {top_pct}%; "
                            "transform: translate(-50%, -50%); pointer-events: auto; "
                            "max-width: 118px; min-height: 44px; line-height: 1.15; "
                            "touch-action: none;"
                        ).classes("text-caption sm:text-body2 font-medium normal-case shadow-2")

                        btn.props(f'draggable="true" data-opt-index="{opt_idx}"')
                        btn.on(
                            "dragstart",
                            lambda _, idx=opt_idx: ui.run_javascript(
                                f"window.__radialDraggedIdx = {idx};"
                            ),
                        )

                center_word_lbl.update()
                center_meta_lbl.update()
                center_card.update()
                options_layer.update()

                # Attach mobile finger-drag handler (touchstart -> touchmove -> touchend hit-test on center target)
                trigger_id = touch_drop_trigger.id
                ui.run_javascript(
                    f"""
                    (() => {{
                      const nodes = document.querySelectorAll('[data-opt-index]');
                      const target = document.querySelector('[data-drop-target="true"]');
                      if (!target) return;
                      nodes.forEach((el) => {{
                        el.dataset.touchBound = '0';
                        let startX = 0, startY = 0, moved = false;
                        el.addEventListener('touchstart', (ev) => {{
                          if (!ev.touches || !ev.touches.length) return;
                          startX = ev.touches[0].clientX;
                          startY = ev.touches[0].clientY;
                          moved = false;
                          el.style.zIndex = '20';
                        }}, {{ passive: true }});
                        el.addEventListener('touchmove', (ev) => {{
                          if (!ev.touches || !ev.touches.length) return;
                          const dx = ev.touches[0].clientX - startX;
                          const dy = ev.touches[0].clientY - startY;
                          if (Math.hypot(dx, dy) > 8) moved = true;
                          el.style.transform = `translate(calc(-50% + ${{dx}}px), calc(-50% + ${{dy}}px))`;
                        }}, {{ passive: true }});
                        el.addEventListener('touchend', (ev) => {{
                          el.style.transform = 'translate(-50%, -50%)';
                          el.style.zIndex = '';
                          if (!moved || !ev.changedTouches || !ev.changedTouches.length) return;
                          const t = ev.changedTouches[0];
                          const rect = target.getBoundingClientRect();
                          const inside = (
                            t.clientX >= rect.left - 12 && t.clientX <= rect.right + 12 &&
                            t.clientY >= rect.top - 12 && t.clientY <= rect.bottom + 12
                          );
                          if (inside) {{
                            const inp = document.getElementById('c{trigger_id}');
                            if (inp) {{
                              inp.value = el.dataset.optIndex + ':' + Date.now();
                              inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
                              inp.dispatchEvent(new Event('change', {{ bubbles: true }}));
                            }}
                          }}
                        }}, {{ passive: true }});
                      }});
                    }})();
                    """
                )

        async def handle_choice_submitted(is_correct: bool, chosen_label: str) -> None:
            nonlocal batch_index, previous_word_record, active_profile, active_enriched
            if advancing_lock.locked() or not current_batch or batch_index >= len(current_batch):
                return

            async with advancing_lock:
                item = dict(current_batch[batch_index])
                word = str(item["word"])
                lemma = str(item.get("lemma") or word)
                correct_ans = str(item.get("primary_translation") or "")

                # Reload enriched store so any newly enriched word explanations are picked up
                active_enriched = load_enriched_words(_current_lang(), output_dir=output_dir)
                latest_ew = (active_enriched.get("words") or {}).get(normalize_word(word))
                if isinstance(latest_ew, dict):
                    for k in ("lemma", "category", "explanation_en", "explanation_original", "flagged"):
                        if k in latest_ew and latest_ew[k] is not None:
                            item[k] = latest_ew[k]

                with page_client:
                    center_card.classes(
                        remove="bg-blue-1 bg-green-2 bg-red-2 border-primary border-positive border-negative"
                    )
                    feedback_banner.classes(remove="bg-grey-2 bg-red-2 bg-green-2")
                    if is_correct:
                        center_card.classes(add="bg-green-2 border-positive")
                        feedback_banner.classes(add="bg-green-2")
                        feedback_banner.set_text(f"Correct! '{word}' → '{correct_ans}'")
                    else:
                        center_card.classes(add="bg-red-2 border-negative")
                        feedback_banner.classes(add="bg-red-2")
                        feedback_banner.set_text(
                            f"Wrong (picked '{chosen_label}'). '{word}' = '{correct_ans}'"
                        )
                    center_card.update()
                    feedback_banner.update()

                prof = _refresh_active_profile()
                if prof is not None:
                    try:
                        updated_stat, u_path = await asyncio.to_thread(
                            record_user_match_result,
                            prof,
                            _current_lang(),
                            word,
                            lemma,
                            is_correct,
                            users_dir,
                        )
                        active_profile = prof
                        _notify(
                            f"Saved '{word}' (seen={updated_stat['seen']}, correct={updated_stat['correct']}) → {u_path.name}",
                            "positive" if is_correct else "info",
                        )
                    except Exception as exc:
                        _notify(f"Could not save user progress: {exc}", "negative")
                else:
                    _notify("Not logged in — match not saved to a user file.", "warning")

                previous_word_record = dict(item)
                refresh_previous_word_card(
                    previous_word_record,
                    was_correct=is_correct,
                    chosen_label=chosen_label,
                )

                await asyncio.sleep(0.8)
                batch_index += 1
                _render_current_round()
                refresh_chapter_mastery_ui()

        async def start_new_batch() -> None:
            nonlocal current_batch, batch_index, active_enriched
            _sync_batch_params()
            candidates = _candidate_words_for_selection()
            if not candidates:
                _notify("Select or upload a *_words_by_chapter.json file first.", "warning")
                return

            prof = _refresh_active_profile()
            active_enriched = load_enriched_words(_current_lang(), output_dir=output_dir)

            batch = await asyncio.to_thread(
                build_training_batch,
                candidates,
                prof,
                active_enriched,
                _current_lang(),
                int(state.get("batch_size", SETUP_BATCH_SIZE)),
                float(state.get("perc_old_words", SETUP_PERC_OLD_WORDS)),
            )
            current_batch = batch
            batch_index = 0
            with page_client:
                feedback_banner.classes(remove="bg-green-2 bg-red-2")
                feedback_banner.classes(add="bg-grey-2")
                feedback_banner.set_text(
                    f"Loaded batch of {len(current_batch)} words (old/new mix: {state.get('perc_old_words')}%)."
                )
                feedback_banner.update()
            _render_current_round()
            _notify(f"Started new batch ({len(current_batch)} words).", "info")

        start_batch_btn.on_click(lambda: asyncio.create_task(start_new_batch()))

    # Initial hydration when page opens
    refresh_chapter_mastery_ui()
    refresh_previous_word_card(None)