"""Page 3 (/training): Step 3 controlled sentence gap-fill & translation practice.

Features:
- Thread-safe background sentence generator (zero `st.session_state` access inside worker threads,
  eliminating `missing ScriptRunContext` warnings).
- Live step-by-step under-the-hood telemetry (`@st.fragment(run_every=1.5)` + persistent event log):
  1. Stopping any running Page 2 enrichment thread,
  2. Loading saved mistake sentences & pre-generated sentence buffer from `user_<username>.json`,
  3. Ranking top-half well-known words vs. bottom lesser-known words & loading `granted_<lang>.json`,
  4. Ollama Sentence Model generation + vocabulary validation retries,
  5. Ollama Translation Model generation (1 right + 7 wrong English translations),
  6. Buffer enqueue/pop, exact `seen`/`correct` stat updates, mistake queue updates, and flagging.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from config import (
    DATA_DIR,
    DEFAULT_SOURCE_LANGUAGE,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_STEP3_SENTENCE_CONFIG,
    OLLAMA_STEP3_TRANSLATE_CONFIG,
    STEP3_GEN_RETRIES,
    STEP3_MIN_KNOWN_WORDS,
    STEP3_SENTENCE_BUFFER_MAX,
    USERS_DIR,
    STOP_WORDS_DIR,
    language_folder_name, 
    shared_language_data_dir, 
    shared_enriched_words_file, 
    shared_granted_words_file,
)

from paths import ensure_user_workspace, user_granted, user_jsons
from setup_functions import load_enriched_words, load_user_profile
from streamlit_auth import current_user
from training_functions import (
    apply_gap_result,
    apply_translation_result,
    collect_user_vocab_entries,
    enqueue_generated_sentence,
    generate_training_sentence_item,
    get_step3_generated_buffer,
    get_step3_mistakes,
    load_step3_granted_words,
    pop_next_generated_sentence,
    save_flagged_sentence,
    split_top_and_bottom_vocab,
    stop_enrichment_for_user,
)

username = current_user()
if not username:
    st.warning("Please log in on the home page first.")
    st.stop()

ensure_user_workspace(username)

MAX_LOG_ENTRIES = 80

ss = st.session_state
ss.setdefault("train_lang", ss.get("setup_lang") or ss.get("doc_lang") or DEFAULT_SOURCE_LANGUAGE)
ss.setdefault("train_active", False)
ss.setdefault("train_stage", "gap")  # "gap" | "translate" | "summary"
ss.setdefault("train_current_item", None)
ss.setdefault("train_mistake_queue", [])
ss.setdefault("train_gap_answered", False)
ss.setdefault("train_gap_correct", False)
ss.setdefault("train_gap_choice", "")
ss.setdefault("train_trans_answered", False)
ss.setdefault("train_trans_correct", False)
ss.setdefault("train_trans_choice", "")
ss.setdefault("train_flagged", False)
ss.setdefault("train_warning", "")
ss.setdefault("train_session_stats", {"completed": 0, "gap_correct": 0, "trans_correct": 0})

OUTPUT_DIR = user_jsons(username)
GRANTED_DIR = user_granted(username)

_granted_file = shared_granted_words_file(ss.train_lang, data_dir=DATA_DIR, legacy_granted_dir=STOP_WORDS_DIR)
GRANTED_DIR = _granted_file.parent if _granted_file else shared_language_data_dir(ss.train_lang, data_dir=DATA_DIR, create=False)
ENRICHED_DIR = shared_enriched_words_file(ss.train_lang, data_dir=DATA_DIR, legacy_output_dir=OUTPUT_DIR, create_dir=True).parent

# Thread-safe plain-Python shared state (never touches st.session_state inside background threads)
if "train_bg_state" not in ss:
    ss["train_bg_state"] = {
        "lock": threading.Lock(),
        "running": False,
        "step": "Idle",
        "detail": "Waiting to start session.",
        "buffer_count": 0,
        "buffer_max": int(STEP3_SENTENCE_BUFFER_MAX),
        "generated_total": 0,
        "last_target": "",
        "last_error": "",
        "used_targets": set(),
        "events": [],
    }
ss.setdefault("train_gen_stop_event", threading.Event())
ss.setdefault("train_gen_thread", None)


def _push_event(bg_state: dict[str, Any], phase: str, message: str, level: str = "info") -> None:
    """Thread-safely append a timestamped under-the-hood trace event."""
    ts = datetime.now().strftime("%H:%M:%S")
    with bg_state["lock"]:
        bg_state["step"] = phase
        bg_state["detail"] = message
        events: list[dict[str, str]] = bg_state["events"]
        events.append({"time": ts, "phase": phase, "message": message, "level": level})
        if len(events) > MAX_LOG_ENTRIES:
            del events[: len(events) - MAX_LOG_ENTRIES]


def _log_ui(phase: str, message: str, level: str = "info") -> None:
    """Record a main-thread under-the-hood trace event."""
    _push_event(ss["train_bg_state"], phase=phase, message=message, level=level)


def _start_bg_sentence_generator(lang: str) -> None:
    """Continuously generate up to `STEP3_SENTENCE_BUFFER_MAX` unseen sentences in a daemon thread."""
    prev_ev = ss.get("train_gen_stop_event")
    if isinstance(prev_ev, threading.Event):
        prev_ev.set()

    stop_ev = threading.Event()
    ss["train_gen_stop_event"] = stop_ev

    bg_state: dict[str, Any] = ss["train_bg_state"]
    ollama_url = str(ss.get("ollama_url") or OLLAMA_BASE_URL)
    sent_model = str(ss.get("train_gen_model") or OLLAMA_STEP3_SENTENCE_CONFIG["model"])
    trans_model = str(ss.get("train_trans_model") or OLLAMA_STEP3_TRANSLATE_CONFIG["model"])

    sent_cfg = {**OLLAMA_STEP3_SENTENCE_CONFIG, "model": sent_model}
    trans_cfg = {**OLLAMA_STEP3_TRANSLATE_CONFIG, "model": trans_model}

    granted = load_step3_granted_words(lang, user_granted_dir=GRANTED_DIR)
    enriched = load_enriched_words(lang, output_dir=OUTPUT_DIR)

    with bg_state["lock"]:
        bg_state["running"] = True
        bg_state["last_error"] = ""
        bg_state["buffer_max"] = int(STEP3_SENTENCE_BUFFER_MAX)

    _push_event(
        bg_state,
        "BG Generator Init",
        f"Started background thread (sentence model: `{sent_model}`, translation model: `{trans_model}`, "
        f"granted pool: {len(granted)} words, target buffer: {STEP3_SENTENCE_BUFFER_MAX}).",
        "info",
    )

    def _bg_worker() -> None:
        try:
            while not stop_ev.is_set():
                try:
                    prof = load_user_profile(username, users_dir=USERS_DIR)
                    buf = get_step3_generated_buffer(prof, lang)
                    with bg_state["lock"]:
                        bg_state["buffer_count"] = len(buf)
                        used_snapshot = set(bg_state["used_targets"])

                    if len(buf) >= int(STEP3_SENTENCE_BUFFER_MAX):
                        _push_event(
                            bg_state,
                            "BG Buffer Full",
                            f"Buffer full ({len(buf)}/{STEP3_SENTENCE_BUFFER_MAX} sentences ready in userfile). Pausing 1.5s...",
                            "info",
                        )
                        stop_ev.wait(timeout=1.5)
                        continue

                    entries = collect_user_vocab_entries(prof, lang=lang, granted_words=granted)
                    top_half, bottom_pool = split_top_and_bottom_vocab(entries)
                    _push_event(
                        bg_state,
                        "BG Step 1/3 · Vocab Pool",
                        f"Ranked {len(entries)} user words (top half: {len(top_half)}, bottom pool: {len(bottom_pool)}, "
                        f"already used targets: {len(used_snapshot)}). Selecting 16 top + 1 bottom target...",
                        "info",
                    )

                    _push_event(
                        bg_state,
                        "BG Step 2/3 · Ollama Generate",
                        f"Calling `{sent_model}` (up to {STEP3_GEN_RETRIES} strict retries) + `{trans_model}` for translation & 7 distractors...",
                        "info",
                    )

                    item = generate_training_sentence_item(
                        profile=prof,
                        lang=lang,
                        granted_words=granted,
                        enriched_store=enriched,
                        used_target_words=used_snapshot,
                        sentence_config=sent_cfg,
                        translate_config=trans_cfg,
                        base_url=ollama_url,
                    )

                    if stop_ev.is_set():
                        # Still safe to save valid work to buffer before exiting
                        pass

                    tw = str(item.get("target_word") or "")
                    with bg_state["lock"]:
                        if tw:
                            bg_state["used_targets"].add(tw)
                        bg_state["last_target"] = tw
                        bg_state["generated_total"] = int(bg_state["generated_total"]) + 1
                        bg_state["last_error"] = ""

                    n_buf = enqueue_generated_sentence(username, lang, item, users_dir=USERS_DIR)
                    with bg_state["lock"]:
                        bg_state["buffer_count"] = n_buf

                    _push_event(
                        bg_state,
                        "BG Step 3/3 · Saved to Buffer",
                        f"Generated & validated sentence for target `{tw}` (lemma `{item.get('target_lemma', '')}`). "
                        f"Saved to `user_{username}.json` buffer ({n_buf}/{STEP3_SENTENCE_BUFFER_MAX}).",
                        "success",
                    )
                except Exception as exc:
                    with bg_state["lock"]:
                        bg_state["last_error"] = str(exc)
                    _push_event(
                        bg_state,
                        "BG Generator Warning",
                        f"{exc} — retrying in 2.5s...",
                        "warning",
                    )
                    stop_ev.wait(timeout=2.5)
        finally:
            with bg_state["lock"]:
                bg_state["running"] = False
            _push_event(bg_state, "BG Stopped", "Background sentence generator thread stopped.", "info")

    th = threading.Thread(target=_bg_worker, daemon=True)
    th.start()
    ss["train_gen_thread"] = th


def _stop_bg_sentence_generator() -> None:
    ev = ss.get("train_gen_stop_event")
    if isinstance(ev, threading.Event) and not ev.is_set():
        ev.set()
        _log_ui("Session Stop", "Signaled background sentence generator to stop.", "info")


def _load_next_card(lang: str) -> None:
    """Pick next card: 1) saved mistake queue, 2) unseen buffer in userfile, 3) generate on-demand."""
    ss.train_warning = ""
    ss.train_stage = "gap"
    ss.train_gap_answered = False
    ss.train_gap_correct = False
    ss.train_gap_choice = ""
    ss.train_trans_answered = False
    ss.train_trans_correct = False
    ss.train_trans_choice = ""
    ss.train_flagged = False

    # 1. Old mistakes first
    if ss.train_mistake_queue:
        nxt = dict(ss.train_mistake_queue.pop(0))
        nxt["is_mistake_review"] = True
        ss.train_current_item = nxt
        _log_ui(
            "Queue · Mistake Review",
            f"Loaded previous mistake sentence for `{nxt.get('target_word', '')}` "
            f"({len(ss.train_mistake_queue)} mistake(s) remaining in queue).",
            "warning",
        )
        return

    # 2. Pre-generated unseen buffer in userfile
    buffered = pop_next_generated_sentence(username, lang, users_dir=USERS_DIR)
    if buffered is not None:
        buffered["is_mistake_review"] = False
        ss.train_current_item = buffered
        prof = load_user_profile(username, users_dir=USERS_DIR)
        rem_buf = len(get_step3_generated_buffer(prof, lang))
        bg_state = ss["train_bg_state"]
        with bg_state["lock"]:
            bg_state["buffer_count"] = rem_buf
        _log_ui(
            "Queue · Buffered Sentence",
            f"Popped pre-generated sentence for `{buffered.get('target_word', '')}` from `user_{username}.json` "
            f"({rem_buf}/{STEP3_SENTENCE_BUFFER_MAX} left in buffer).",
            "success",
        )
        return

    # 3. On-demand synchronous generation if buffer is currently empty
    _log_ui(
        "Queue · On-Demand Generation",
        "Mistake queue and buffer are both empty — generating a new sentence synchronously via Ollama...",
        "info",
    )
    try:
        prof = load_user_profile(username, users_dir=USERS_DIR)
        granted = load_step3_granted_words(lang, user_granted_dir=GRANTED_DIR)
        enriched = load_enriched_words(lang, output_dir=OUTPUT_DIR)
        sent_cfg = {
            **OLLAMA_STEP3_SENTENCE_CONFIG,
            "model": str(ss.get("train_gen_model") or OLLAMA_STEP3_SENTENCE_CONFIG["model"]),
        }
        trans_cfg = {
            **OLLAMA_STEP3_TRANSLATE_CONFIG,
            "model": str(ss.get("train_trans_model") or OLLAMA_STEP3_TRANSLATE_CONFIG["model"]),
        }
        bg_state = ss["train_bg_state"]
        with bg_state["lock"]:
            used_snapshot = set(bg_state["used_targets"])

        item = generate_training_sentence_item(
            profile=prof,
            lang=lang,
            granted_words=granted,
            enriched_store=enriched,
            used_target_words=used_snapshot,
            sentence_config=sent_cfg,
            translate_config=trans_cfg,
            base_url=str(ss.get("ollama_url") or OLLAMA_BASE_URL),
        )
        tw = str(item.get("target_word") or "")
        if tw:
            with bg_state["lock"]:
                bg_state["used_targets"].add(tw)
        ss.train_current_item = item
        _log_ui(
            "Queue · Generated Live",
            f"Generated sentence for target `{tw}` (lemma `{item.get('target_lemma', '')}`).",
            "success",
        )
    except Exception as exc:
        ss.train_current_item = None
        ss.train_warning = str(exc)
        _log_ui("Queue · Generation Failed", str(exc), "error")


def _start_training_session(lang: str) -> None:
    _log_ui("Session Start · Step 1/4", f"Starting Step 3 training session for language `{lang}`...", "info")

    # 1. Stop enrichment if ongoing
    stopped_enrich = stop_enrichment_for_user(username, lang=lang, session_state=ss)
    if stopped_enrich:
        _log_ui(
            "Session Start · Step 2/4",
            "Detected active Page 2 word enrichment — signaled background enrichment thread to stop.",
            "warning",
        )
    else:
        _log_ui(
            "Session Start · Step 2/4",
            "Checked for active Page 2 enrichment — none running.",
            "info",
        )

    bg_state = ss["train_bg_state"]
    with bg_state["lock"]:
        bg_state["used_targets"] = set()
        bg_state["generated_total"] = 0
        bg_state["last_error"] = ""

    ss.train_active = True
    ss.train_session_stats = {"completed": 0, "gap_correct": 0, "trans_correct": 0}

    # 2. Load previous mistakes for this language
    prof = load_user_profile(username, users_dir=USERS_DIR)
    mistakes = get_step3_mistakes(prof, lang)
    buf = get_step3_generated_buffer(prof, lang)
    ss.train_mistake_queue = mistakes
    _log_ui(
        "Session Start · Step 3/4",
        f"Loaded `user_{username}.json` for `{lang}`: found {len(mistakes)} saved mistake(s) "
        f"and {len(buf)} pre-generated sentence(s) in buffer.",
        "info",
    )

    # 3. Start background sentence generator
    _log_ui(
        "Session Start · Step 4/4",
        "Launching continuous background sentence generator & serving first card...",
        "info",
    )
    _start_bg_sentence_generator(lang)
    _load_next_card(lang)


def _stop_training_session(lang: str) -> None:
    _stop_bg_sentence_generator()
    cur = ss.get("train_current_item")
    if cur and not ss.train_gap_answered and not cur.get("is_mistake_review"):
        n_buf = enqueue_generated_sentence(username, lang, cur, users_dir=USERS_DIR)
        _log_ui(
            "Session Stop · Preserved Card",
            f"Returned unanswered card (`{cur.get('target_word', '')}`) to userfile buffer ({n_buf}/{STEP3_SENTENCE_BUFFER_MAX}).",
            "info",
        )
    elif cur and not ss.train_gap_answered and cur.get("is_mistake_review"):
        _log_ui(
            "Session Stop · Preserved Mistake",
            f"Unanswered mistake card (`{cur.get('target_word', '')}`) remains saved in `step3_mistakes` for next session.",
            "info",
        )
    ss.train_active = False
    ss.train_current_item = None
    ss.train_stage = "summary"
    _log_ui("Session Stopped", "Training session ended.", "success")


# ───────────────────────── Live Under-the-Hood Monitor Fragment ─────────────────────────
@st.fragment(run_every=1.5)
def _under_the_hood_fragment() -> None:
    """Live-refreshing status monitor showing background generation & step-by-step operations."""
    bg_state = ss["train_bg_state"]
    with bg_state["lock"]:
        running = bool(bg_state["running"])
        step = str(bg_state["step"])
        detail = str(bg_state["detail"])
        buf_cnt = int(bg_state["buffer_count"])
        buf_max = int(bg_state["buffer_max"])
        gen_tot = int(bg_state["generated_total"])
        last_target = str(bg_state["last_target"])
        last_err = str(bg_state["last_error"])
        events_snapshot = list(bg_state["events"])

    # Sync live buffer count from disk if idle
    if not running:
        try:
            prof = load_user_profile(username, users_dir=USERS_DIR)
            buf_cnt = len(get_step3_generated_buffer(prof, ss.train_lang))
        except Exception:
            pass

    badge = "🟢 Generator Running" if running else "⚪ Generator Idle"
    st.markdown(f"**{badge}** • Buffer: **{buf_cnt}/{buf_max}** • Generated this session: **{gen_tot}**")
    st.progress(min(buf_cnt / max(buf_max, 1), 1.0))
    st.caption(f"**Current action (`{step}`):** {detail}")
    if last_target:
        st.caption(f"Last generated target word: `{last_target}`")
    if last_err:
        st.warning(f"Background generator notice: {last_err}")

    with st.expander(f"📜 Step-by-step execution log ({len(events_snapshot)} events)", expanded=False):
        if not events_snapshot:
            st.caption("No events yet.")
        else:
            for ev in reversed(events_snapshot[-25:]):
                icon = {"success": "✅", "warning": "⚠️", "error": "❌"}.get(ev["level"], "🔹")
                st.markdown(f"`{ev['time']}` {icon} **[{ev['phase']}]** {ev['message']}")


# ───────────────────────── Sidebar Controls ─────────────────────────
with st.sidebar:
    st.header("🏋️ Step 3 Controls")
    chosen_lang = st.selectbox(
        "Language",
        options=list(LANGUAGE_CONFIGS.keys()),
        format_func=lambda c: LANGUAGE_CONFIGS[c]["label"],
        index=list(LANGUAGE_CONFIGS.keys()).index(ss.train_lang)
        if ss.train_lang in LANGUAGE_CONFIGS
        else 0,
        key="train_lang_select",
    )
    if chosen_lang != ss.train_lang:
        if ss.train_active:
            _stop_training_session(ss.train_lang)
        ss.train_lang = chosen_lang
        _log_ui("Language Changed", f"Switched active language to `{chosen_lang}`.", "info")
        st.rerun()

    st.text_input(
        "Ollama URL",
        value=str(ss.get("ollama_url") or OLLAMA_BASE_URL),
        key="ollama_url",
    )
    st.text_input(
        "Sentence model",
        value=str(ss.get("train_gen_model") or OLLAMA_STEP3_SENTENCE_CONFIG["model"]),
        key="train_gen_model",
    )
    st.text_input(
        "Translation model",
        value=str(ss.get("train_trans_model") or OLLAMA_STEP3_TRANSLATE_CONFIG["model"]),
        key="train_trans_model",
    )

    if ss.train_active:
        if st.button("⏹ Stop Session", type="secondary", use_container_width=True, key="stop_s3_btn"):
            _stop_training_session(ss.train_lang)
            st.rerun()
    else:
        if st.button("▶ Start Session", type="primary", use_container_width=True, key="start_s3_btn"):
            _start_training_session(ss.train_lang)
            st.rerun()


# ───────────────────────── Main View ─────────────────────────
lang = ss.train_lang
lang_label = LANGUAGE_CONFIGS.get(lang, {}).get("label", lang)
granted_set = load_step3_granted_words(lang, user_granted_dir=GRANTED_DIR)

st.title("🧩 Step 3: Sentence Gap & Translation Training")
st.caption(f"Language: **{lang_label}** • Allowed granted words: **{len(granted_set)}**")

# Live Under-the-Hood Status Panel (always visible)
with st.container(border=True):
    st.subheader("🔍 Under-the-Hood Activity")
    _under_the_hood_fragment()

if not ss.train_active:
    prof = load_user_profile(username, users_dir=USERS_DIR)
    vocab_entries = collect_user_vocab_entries(prof, lang=lang, granted_words=granted_set)
    top_half, bottom_pool = split_top_and_bottom_vocab(vocab_entries)
    mistakes_cnt = len(get_step3_mistakes(prof, lang))
    buf_cnt = len(get_step3_generated_buffer(prof, lang))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Tracked user words", f"{len(vocab_entries)} (min {STEP3_MIN_KNOWN_WORDS})")
    with c2:
        st.metric("Saved mistakes", mistakes_cnt)
    with c3:
        st.metric("Buffered unseen sentences", f"{buf_cnt}/{STEP3_SENTENCE_BUFFER_MAX}")
    with c4:
        st.metric("Completed this session", ss.train_session_stats.get("completed", 0))

    if len(vocab_entries) < int(STEP3_MIN_KNOWN_WORDS):
        st.warning(
            f"You currently have **{len(vocab_entries)}** non-granted words in `user_{username}.json` for `{lang}` "
            f"(minimum **{STEP3_MIN_KNOWN_WORDS}** required). Practice more words on **2. Setup** to expand your vocabulary."
        )
    else:
        st.caption(
            f"Vocabulary split ready: **{len(top_half)}** well-known words (top half) • "
            f"**{len(bottom_pool)}** lesser-known target words (bottom half)."
        )

    if ss.train_stage == "summary" and ss.train_session_stats.get("completed", 0) > 0:
        st.success(
            f"Session stopped — Completed **{ss.train_session_stats['completed']}** sentence(s) "
            f"(Gap right: **{ss.train_session_stats['gap_correct']}**, "
            f"Translation right: **{ss.train_session_stats['trans_correct']}**)."
        )

    st.info(
        "Click **▶ Start Session** in the sidebar to:"
        "1. Stop any running Page 2 enrichment,"
        "2. Review saved mistakes first,"
        "3. Use pre-generated sentences from your userfile buffer,"
        "4. Continuously generate new gap + translation sentences in the background."
    )
    st.stop()


# Active session card view
item = ss.get("train_current_item")
if not item:
    if ss.train_warning:
        st.warning(f"⚠️ {ss.train_warning}")
    if st.button("🔄 Try next sentence", type="primary", key="retry_s3_card"):
        _load_next_card(lang)
        st.rerun()
    st.stop()

# Top action bar: Red Flag button + card metadata
top_c1, top_c2 = st.columns([1, 3])
with top_c1:
    flag_pressed = st.button(
        "🚩 Flag Sentence",
        type="primary",
        disabled=bool(ss.train_flagged),
        use_container_width=True,
        key=f"flag_s3_{item.get('id', '')}_{ss.train_stage}",
    )
with top_c2:
    badge = "🔁 Mistake Review" if item.get("is_mistake_review") else "✨ Practice Sentence"
    rem_mistakes = len(ss.train_mistake_queue)
    st.caption(
        f"{badge} • Target lemma: `{item.get('target_lemma', '')}` • "
        f"Remaining mistakes in queue: **{rem_mistakes}**"
    )

if flag_pressed:
    try:
        saved_flag_path = save_flagged_sentence(
            username=username,
            lang=lang,
            item=item,
            user_gap_choice=ss.train_gap_choice,
            step_where_flagged=ss.train_stage,
            user_translation_choice=ss.train_trans_choice,
            data_dir=DATA_DIR,
        )
        ss.train_flagged = True
        _log_ui(
            "Flagged Sentence",
            f"Saved flagged sentence for `{item.get('target_word', '')}` (step: `{ss.train_stage}`) to `{saved_flag_path.name}`.",
            "warning",
        )
        st.toast(f"Flagged sentence saved to {saved_flag_path.name}")
        st.rerun()
    except Exception as exc:
        _log_ui("Flag Error", f"Could not save flagged sentence: {exc}", "error")
        st.error(f"Could not save flagged sentence: {exc}")

if ss.train_flagged:
    st.caption("🚩 Flagged and saved to `flagged_sentences_<lang>.json`.")

# Sentence display card (blue before answer, green on correct gap, red on wrong gap)
if not ss.train_gap_answered:
    box_bg, box_border = "#eef4ff", "#3b6cf6"
    gap_html = "<span style='text-decoration:underline;font-weight:800;'>___</span>"
elif ss.train_gap_correct:
    correct_lbl = str(item.get("correct_gap_form") or item.get("target_word") or "")
    box_bg, box_border = "#dcfce7", "#16a34a"
    gap_html = (
        f"<span style='background:#bbf7d0;color:#14532d;padding:2px 8px;"
        f"border-radius:6px;font-weight:800;'>{correct_lbl}</span>"
    )
else:
    correct_lbl = str(item.get("correct_gap_form") or item.get("target_word") or "")
    box_bg, box_border = "#fee2e2", "#dc2626"
    gap_html = (
        f"<span style='background:#fecaca;color:#7f1d1d;padding:2px 8px;"
        f"border-radius:6px;font-weight:800;'>{correct_lbl}</span>"
    )


raw_gap_text = str(item.get("sentence_with_gap") or "")
if "_____" in raw_gap_text:
    rendered_gap_sentence = raw_gap_text.replace("_____", gap_html, 1)
else:
    rendered_gap_sentence = raw_gap_text.replace("___", gap_html, 1)

st.markdown(
    f"""
    <div style="padding:16px;text-align:center;background:{box_bg};
                border:2px solid {box_border};border-radius:12px;margin:8px 0 12px 0;">
        <div style="font-size:1.35em;font-weight:700;color:#0f172a;line-height:1.5;">
            {rendered_gap_sentence}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Step A: Fill the gap (8 choices in 2x4 grid)
if ss.train_stage == "gap":
    st.subheader("1. Select the word to fill the gap")
    gap_opts = list(item.get("gap_options") or [])
    for row in range(2):
        cols = st.columns(4)
        for col in range(4):
            oi = row * 4 + col
            if oi >= len(gap_opts):
                break
            opt = gap_opts[oi]
            lbl = str(opt.get("label") or "")
            is_ok = bool(opt.get("is_correct"))
            with cols[col]:
                if st.button(
                    lbl,
                    key=f"gap_opt_{item.get('id', '')}_{oi}",
                    disabled=ss.train_gap_answered,
                    use_container_width=True,
                ):
                    ss.train_gap_answered = True
                    ss.train_gap_correct = is_ok
                    ss.train_gap_choice = lbl
                    prof = load_user_profile(username, users_dir=USERS_DIR)
                    apply_gap_result(
                        profile=prof,
                        lang=lang,
                        item=item,
                        is_gap_correct=is_ok,
                        granted_words=granted_set,
                        users_dir=USERS_DIR,
                    )
                    non_granted_words = [
                        w for w in (item.get("sentence_words") or []) if w not in granted_set
                    ]
                    if is_ok:
                        _log_ui(
                            "Gap Answered · Correct",
                            f"Selected `{lbl}` (correct). Boosted target word `{item.get('target_word', '')}` "
                            f"(seen +1, correct +1) in `user_{username}.json`. Granted & context words untouched.",
                            "success",
                        )
                    else:
                        _log_ui(
                            "Gap Answered · Wrong",
                            f"Selected `{lbl}` instead of `{item.get('correct_gap_form', '')}`. "
                            f"Applied penalty (seen +1, correct +0) to {len(non_granted_words)} non-granted word(s): "
                            f"{', '.join(non_granted_words)}. Sentence queued for mistake archive.",
                            "error",
                        )
                    st.rerun()

    if ss.train_gap_answered:
        correct_lbl = str(item.get("correct_gap_form") or item.get("target_word") or "")
        non_granted_words = [w for w in (item.get("sentence_words") or []) if w not in granted_set]
        if ss.train_gap_correct:
            st.success(
                f"✓ Correct! Gap word: **{correct_lbl}** "
                f"(Updated `{item.get('target_word', '')}`: seen +1, correct +1)."
            )
        else:
            st.error(
                f"✗ You picked **{ss.train_gap_choice}** — correct word: **{correct_lbl}** "
                f"(Penalty seen +1, correct +0 applied to non-granted words: {', '.join(non_granted_words)})."
            )

        if st.button("Proceed to Translation →", type="primary", key=f"to_trans_{item.get('id', '')}"):
            ss.train_stage = "translate"
            _log_ui("Stage Transition", "Moved to Step 2: whole-sentence English translation.", "info")
            st.rerun()

# Step B: Translate the completed sentence (8 choices in 2x4 grid)
elif ss.train_stage == "translate":
    st.markdown(f"**Completed sentence:** {item.get('completed_sentence', '')}")
    st.subheader("2. Select the correct English translation")

    trans_opts = list(item.get("translation_options") or [])
    for row in range(2):
        cols = st.columns(4)
        for col in range(4):
            oi = row * 4 + col
            if oi >= len(trans_opts):
                break
            opt = trans_opts[oi]
            lbl = str(opt.get("label") or "")
            is_ok = bool(opt.get("is_correct"))
            with cols[col]:
                if st.button(
                    lbl,
                    key=f"tr_opt_{item.get('id', '')}_{oi}",
                    disabled=ss.train_trans_answered,
                    use_container_width=True,
                ):
                    ss.train_trans_answered = True
                    ss.train_trans_correct = is_ok
                    ss.train_trans_choice = lbl
                    prof = load_user_profile(username, users_dir=USERS_DIR)
                    apply_translation_result(
                        profile=prof,
                        lang=lang,
                        item=item,
                        is_translation_correct=is_ok,
                        gap_was_correct=bool(ss.train_gap_correct),
                        granted_words=granted_set,
                        users_dir=USERS_DIR,
                    )
                    ss.train_session_stats["completed"] = int(ss.train_session_stats.get("completed", 0)) + 1
                    if ss.train_gap_correct:
                        ss.train_session_stats["gap_correct"] = int(ss.train_session_stats.get("gap_correct", 0)) + 1
                    if is_ok:
                        ss.train_session_stats["trans_correct"] = int(ss.train_session_stats.get("trans_correct", 0)) + 1

                    non_granted_words = [
                        w for w in (item.get("sentence_words") or []) if w not in granted_set
                    ]
                    overall_ok = bool(ss.train_gap_correct and is_ok)
                    if is_ok and overall_ok:
                        _log_ui(
                            "Translation Answered · Correct",
                            f"Selected correct translation. No extra stat penalty applied; "
                            f"sentence cleared/removed from `step3_mistakes` in `user_{username}.json`.",
                            "success",
                        )
                    elif is_ok and not overall_ok:
                        _log_ui(
                            "Translation Answered · Correct (Gap Missed Earlier)",
                            f"Selected correct translation (no extra translation penalty), "
                            f"but sentence remains saved in `step3_mistakes` because the gap was missed.",
                            "warning",
                        )
                    else:
                        _log_ui(
                            "Translation Answered · Wrong",
                            f"Selected wrong translation. Applied penalty (seen +1, correct +0) to "
                            f"{len(non_granted_words)} non-granted word(s) and saved sentence to `step3_mistakes`.",
                            "error",
                        )
                    st.rerun()

    if ss.train_trans_answered:
        right_tr = str(item.get("translation_en") or "")
        non_granted_words = [w for w in (item.get("sentence_words") or []) if w not in granted_set]
        if ss.train_trans_correct:
            if ss.train_gap_correct:
                st.success(
                    f"✓ Correct translation: **{right_tr}** "
                    "(No userfile penalty; removed from mistakes if previously missed)."
                )
            else:
                st.success(
                    f"✓ Correct translation: **{right_tr}** "
                    "(No translation penalty; kept in mistakes because gap was wrong)."
                )
        else:
            st.error(
                f"✗ You picked **{ss.train_trans_choice}** — correct translation: **{right_tr}** "
                f"(Penalty seen +1, correct +0 applied to non-granted words: {', '.join(non_granted_words)}; "
                "saved to mistakes)."
            )

        if st.button("Next Sentence →", type="primary", key=f"next_s3_{item.get('id', '')}"):
            _load_next_card(lang)
            st.rerun()