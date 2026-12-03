"""Setup page (/setup): enrichment in sidebar (background) + compact game."""
from __future__ import annotations

import threading
import time
import json
import streamlit as st

from config import (
    DEFAULT_SOURCE_LANGUAGE,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_STAGE1_ORIGINAL_CONFIG,
    OLLAMA_STAGE2_ENGLISH_CONFIG,
    SETUP_BATCH_SIZE,
    SETUP_PERC_OLD_WORDS,
    USERS_DIR,
    DATA_DIR,
    language_folder_name, 
    shared_language_data_dir, 
    shared_enriched_words_file, 
    shared_granted_words_file,
)

from loading_functions import normalize_word
from training_functions import clear_active_enrichment, register_active_enrichment

from paths import ensure_user_workspace, user_jsons
from setup_functions import (
    build_radial_options,
    build_training_batch,
    clamp_batch_size,
    clamp_perc_old_words,
    compute_chapter_mastery_summary,
    enrich_words_incrementally,
    flag_word_in_enriched_store,
    get_user_word_stats,
    list_words_by_chapter_files,
    load_enriched_words,
    load_user_profile,
    load_words_by_chapter_file,
    record_user_match_result,
    enriched_words_file_path,
)
from streamlit_auth import current_user


# ───────────────────────── auth + workspace ─────────────────────────
username = current_user()
if not username:
    st.warning("Please log in on the home page first.")
    st.stop()

ensure_user_workspace(username)
OUTPUT_DIR = user_jsons(username)

ss = st.session_state
ss.setdefault("setup_lang", DEFAULT_SOURCE_LANGUAGE)
ss.setdefault("selected_book_path", "")
ss.setdefault("words_by_chapter", {})
ss.setdefault("selected_chapter", "__ALL__")
ss.setdefault("batch_size", SETUP_BATCH_SIZE)
ss.setdefault("perc_old_words", SETUP_PERC_OLD_WORDS)
ss.setdefault("ollama_url", OLLAMA_BASE_URL)
ss.setdefault("stage1_model", str(OLLAMA_STAGE1_ORIGINAL_CONFIG["model"]))
ss.setdefault("stage2_model", str(OLLAMA_STAGE2_ENGLISH_CONFIG["model"]))
ss.setdefault("game_batch", [])
ss.setdefault("game_index", 0)
ss.setdefault("game_answered", False)
ss.setdefault("game_result", None)
ss.setdefault("game_flagged", False)
ss.setdefault("game_options_key", "")
ss.setdefault("game_options", [])
ss.setdefault("game_notice", None)
ss.setdefault("batch_diag", None)
ss.setdefault("enrich_progress", {
    "running": False, "done": 0, "total": 0, "word": "", "saved_file": "",
    "error": "", "stopped": False, "done_final": 0, "finished_at": None,
})
ss.setdefault("enrich_stop_event", threading.Event())
ss.setdefault("enrich_thread", None)


# ───────────────────────── helpers ─────────────────────────
def _refresh_profile() -> dict:
    return load_user_profile(username, users_dir=USERS_DIR)


def _shared_enriched_file(lang: str):
    """Return path to `data/<language>/enriched_words.json`, creating its folder if needed."""
    p = shared_enriched_words_file(lang, data_dir=DATA_DIR, legacy_output_dir=OUTPUT_DIR, create_dir=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _candidate_words() -> dict[str, int]:
    wbc = ss.words_by_chapter or {}
    if not wbc:
        return {}
    if ss.selected_chapter == "__ALL__" or ss.selected_chapter not in wbc:
        merged: dict[str, int] = {}
        for chap_words in wbc.values():
            for w, freq in chap_words.items():
                nw = normalize_word(w)
                if nw:
                    merged[nw] = max(merged.get(nw, 0), int(freq or 1))
        return merged
    return {
        normalize_word(w): int(f or 1)
        for w, f in wbc[ss.selected_chapter].items() if normalize_word(w)
    }


def _is_enriched(word: str, enriched_store: dict) -> bool:
    entry = (enriched_store.get("words") or {}).get(normalize_word(word)) or {}
    return bool(entry.get("translations_en"))


def _is_new(word: str, profile: dict | None) -> bool:
    stats = get_user_word_stats(profile, lang=ss.setup_lang, word=word) if profile else None
    return stats is None or stats["seen"] <= 0


def _build_game_batch(enriched_candidates: dict[str, int], prof: dict | None) -> None:
    enriched = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
    ss.game_batch = build_training_batch(
        enriched_candidates, prof, enriched, ss.setup_lang,
        int(ss.batch_size), float(ss.perc_old_words),
    )
    ss.game_index = 0
    ss.game_answered = False
    ss.game_result = None
    ss.game_flagged = False
    ss.game_options_key = ""
    ss.game_options = []


def _handle_new_batch_request() -> None:
    ss.batch_diag = None
    ss.game_notice = None
    prof = _refresh_profile()
    enriched = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
    all_candidates = _candidate_words()
    if not all_candidates:
        ss.game_notice = "No words available. Load a book first."
        return
    enriched_candidates = {w: f for w, f in all_candidates.items() if _is_enriched(w, enriched)}
    if not enriched_candidates:
        ss.game_notice = "No enriched words yet. Start enrichment in the sidebar."
        return

    size = clamp_batch_size(ss.batch_size)
    want_new = size - int(round(size * clamp_perc_old_words(ss.perc_old_words) / 100.0))
    new_e = sum(1 for w in enriched_candidates if _is_new(w, prof))
    unenriched_count = len(all_candidates) - len(enriched_candidates)

    if new_e >= want_new:
        _build_game_batch(enriched_candidates, prof)
    elif unenriched_count > 0:
        ss.batch_diag = {
            "want_new": want_new,
            "have_new": new_e,
            "have_old": len(enriched_candidates) - new_e,
            "unenriched": unenriched_count,
        }
        ss.game_batch = []
        ss.game_index = 0
    else:
        _build_game_batch(enriched_candidates, prof)
        ss.game_notice = (
            f"All {len(enriched_candidates)} words enriched. Only {new_e} new word(s) "
            f"available (wanted {want_new}). Using lesser-known old words."
        )


def _build_anyway() -> None:
    ss.batch_diag = None
    prof = _refresh_profile()
    enriched = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
    all_candidates = _candidate_words()
    enriched_candidates = {w: f for w, f in all_candidates.items() if _is_enriched(w, enriched)}
    if enriched_candidates:
        _build_game_batch(enriched_candidates, prof)
        ss.game_notice = (
            f"Built batch with {len(enriched_candidates)} enriched word(s). "
            "Mix may not match requested percentage."
        )


def _start_enrichment_bg() -> None:
    if ss.enrich_progress.get("running"):
        return
    all_candidates = _candidate_words()
    if not all_candidates:
        ss.enrich_progress["error"] = "No candidates. Load a book first."
        return

    lang = ss.setup_lang
    stop_ev = threading.Event()
    prog = {
        "running": True, "done": 0, "total": 0, "word": "", "saved_file": "",
        "error": "", "stopped": False, "done_final": 0, "finished_at": None,
    }
    ss.enrich_progress = prog
    ss.enrich_stop_event = stop_ev
    s1_cfg = {**OLLAMA_STAGE1_ORIGINAL_CONFIG, "model": ss.stage1_model}
    s2_cfg = {**OLLAMA_STAGE2_ENGLISH_CONFIG, "model": ss.stage2_model}
    base_url = ss.ollama_url
    candidates_list = list(all_candidates.items())

    def _worker() -> None:
        try:
            def cb(info: dict) -> None:
                prog["done"] = info["done"]
                prog["total"] = info["total"]
                prog["word"] = info["word"]
                prog["saved_file"] = info["saved_file"]

            _, count, stopped = enrich_words_incrementally(
                candidates_list, lang, OUTPUT_DIR, s1_cfg, s2_cfg, base_url, stop_ev, cb,
            )
            prog["done_final"] = count
            prog["stopped"] = stopped
        except Exception as exc:
            prog["error"] = str(exc)
        finally:
            prog["running"] = False
            prog["finished_at"] = time.time()
            clear_active_enrichment(username, lang)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    ss.enrich_thread = t
    register_active_enrichment(username, lang, stop_ev, t)


# ───────────────────────── sidebar fragment ─────────────────────────

@st.fragment(run_every=1.5)
def _enrichment_status_fragment() -> None:
    prog = ss.enrich_progress
    if prog.get("running"):
        st.progress(min(prog["done"] / max(prog["total"], 1), 1.0))
        st.caption(f"{prog['done']}/{prog['total']} — `{prog['word']}`")
    elif prog.get("error"):
        st.error(prog["error"])
    elif prog.get("finished_at"):
        status = "stopped" if prog.get("stopped") else "complete"
        st.success(f"Last run: {prog.get('done_final', 0)} word(s) enriched ({status})")

    # Always show the file's current on-disk size + mtime so saves are visible
    try:
        f = _shared_enriched_file(ss.setup_lang)
        if f.exists():
            import datetime as _dt
            mt = _dt.datetime.fromtimestamp(f.stat().st_mtime).strftime("%H:%M:%S")
            n = len(json.loads(f.read_text(encoding="utf-8")).get("words", {}))
            st.caption(f"💾 On disk (`{f.name}`): {n} word(s) — saved at {mt}")
    except Exception:
        pass

# ───────────────────────── sidebar: enrichment ─────────────────────────
with st.sidebar:
    st.header("⚡ Enrichment")
    _enrichment_status_fragment()

    prog = ss.enrich_progress
    if prog.get("running"):
        if st.button("🛑 Stop enrichment", use_container_width=True, key="sb_stop"):
            ss.enrich_stop_event.set()
            st.rerun()
    else:
        ss.ollama_url = st.text_input("Ollama URL", value=ss.ollama_url, key="sb_ollama")
        ss.stage1_model = st.text_input("Stage 1 model", value=ss.stage1_model, key="sb_s1")
        ss.stage2_model = st.text_input("Stage 2 model", value=ss.stage2_model, key="sb_s2")
        if st.button("🚀 Start enrichment", type="primary",
                     use_container_width=True, key="sb_start"):
            _start_enrichment_bg()
            st.rerun()

    try:
        _e = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
        _n = sum(1 for v in (_e.get("words") or {}).values() if v.get("translations_en"))
    except Exception:
        pass


# ───────────────────────── main ─────────────────────────
st.title("🎓 Setup & Word Matching")


# 1. Language & Book
with st.container(border=True):
    st.subheader("1. Language & Book")

    lang = st.selectbox(
        "Source language",
        options=list(LANGUAGE_CONFIGS.keys()),
        format_func=lambda c: LANGUAGE_CONFIGS[c]["label"],
        index=list(LANGUAGE_CONFIGS.keys()).index(ss.setup_lang)
        if ss.setup_lang in LANGUAGE_CONFIGS else 0,
        key="main_lang",
    )
    if lang != ss.setup_lang:
        ss.setup_lang = lang
        ss.words_by_chapter = {}
        ss.selected_book_path = ""
        st.rerun()

    book_files = list_words_by_chapter_files(output_dir=OUTPUT_DIR)
    if book_files:
        opts = {str(p): p.name for p in book_files}
        default = ss.selected_book_path if ss.selected_book_path in opts else list(opts)[0]
        chosen = st.selectbox(
            "Book",
            options=list(opts),
            format_func=lambda p: opts[p],
            index=list(opts).index(default),
            key="main_book",
        )
        if chosen != ss.selected_book_path:
            try:
                ss.words_by_chapter = load_words_by_chapter_file(chosen)
                ss.selected_book_path = chosen
                ss.selected_chapter = "__ALL__"
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        st.info("No books yet. Process a document on the Loader page.")

    with st.expander("Upload a `*_words_by_chapter.json`"):
        f = st.file_uploader("Book JSON", type=["json"], key="book_upload")
        if f is not None and st.button("Load uploaded book", key="book_load"):
            target = OUTPUT_DIR / f.name
            target.write_bytes(f.getvalue())
            try:
                ss.words_by_chapter = load_words_by_chapter_file(target)
                ss.selected_book_path = str(target)
                ss.selected_chapter = "__ALL__"
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


# 2. Chapter Mastery (collapsible)
if ss.words_by_chapter:
    with st.expander("📊 Chapter Mastery", expanded=False):
        profile = _refresh_profile()
        summaries = compute_chapter_mastery_summary(
            ss.words_by_chapter, profile, ss.setup_lang
        )
        for s in summaries:
            st.caption(
                f"**{s['chapter']}** — {s['seen_words']}/{s['total_words']} seen "
                f"| avg {s['avg_mastery_pct']}% | {s['unseen_words']} unseen"
            )
        chap_opts = {"__ALL__": "All chapters (merged)"}
        for c in ss.words_by_chapter:
            chap_opts[c] = c
        ss.selected_chapter = st.selectbox(
            "Training chapter",
            options=list(chap_opts),
            format_func=lambda k: chap_opts[k],
            index=list(chap_opts).index(ss.selected_chapter)
            if ss.selected_chapter in chap_opts else 0,
            key="main_chap",
        )

# 3. Word Match — compact, no-scroll layout
st.subheader("3. Word Match")

with st.expander("⚙️ Batch settings", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        ss.batch_size = clamp_batch_size(st.number_input(
            "Batch size (min 8)", 8, 100, int(ss.batch_size), 1, key="main_bsize",
        ))
    with c2:
        ss.perc_old_words = clamp_perc_old_words(st.number_input(
            "% old words", 0.0, 100.0, float(ss.perc_old_words), 5.0, key="main_pct",
        ))

# Pending diagnostic
diag = ss.get("batch_diag")
if diag:
    enrich_running = ss.enrich_progress.get("running")
    st.warning(
        f"⚠️ Not enough **new** words ready: **{diag['have_new']}/{diag['want_new']}** "
        f"(+{diag['have_old']} old enriched). "
        f"**{diag['unenriched']}** word(s) can still be enriched."
    )
    if enrich_running:
        st.info("Enrichment is running in the sidebar — wait for it, then retry.")
    else:
        st.caption("Start enrichment in the sidebar, or build a partial batch below.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Build with available words", use_container_width=True, key="diag_build"):
            _build_anyway()
            st.rerun()
    with c2:
        if st.button("Dismiss warning", use_container_width=True, key="diag_dismiss"):
            ss.batch_diag = None
            st.rerun()

if ss.get("game_notice"):
    st.info(ss.game_notice)
    if st.button("Dismiss", key="notice_dismiss"):
        ss.game_notice = None
        st.rerun()

batch = ss.game_batch
idx = ss.game_index

if not batch or idx >= len(batch):
    if batch and idx >= len(batch):
        st.success("🎉 Batch complete!")
    if st.button("🎯 New batch", type="primary", key="new_batch"):
        _handle_new_batch_request()
        st.rerun()
else:
    item = batch[idx]
    word = str(item["word"])
    total = len(batch)

    # ── 1) Word card (top) ──────────────────────────────────────────────
    if ss.game_answered and ss.game_result:
        if ss.game_result["is_correct"]:
            bg, border, icon = "#dcfce7", "#16a34a", "✓"
        else:
            bg, border, icon = "#fee2e2", "#dc2626", "✗"
    else:
        bg, border, icon = "#eef4ff", "#3b6cf6", ""

    st.markdown(
        f"""
        <div style="padding:10px;text-align:center;background:{bg};
                    border:2px solid {border};border-radius:12px;margin-bottom:6px;">
            <div style="font-size:1.7em;font-weight:800;color:#1e293b;">
                {icon} {word}
            </div>
            <div style="color:#64748b;font-size:0.85em;">
                {item.get('category','noun')} • {idx + 1}/{total}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 2) Flag + Next — always visible at top, disabled until answered ──
    c1, c2 = st.columns(2)
    with c1:
        flag_clicked = st.button(
            "🚩 Report",
            disabled=(not ss.game_answered) or ss.game_flagged,
            use_container_width=True,
            key=f"flag_{idx}",
        )
    with c2:
        next_clicked = st.button(
            "Next word →",
            type="primary",
            disabled=not ss.game_answered,
            use_container_width=True,
            key=f"next_{idx}",
        )

    # ── 3) Options 2×4 ──────────────────────────────────────────────────
    options_key = f"{idx}_{word}"
    if ss.game_options_key != options_key:
        prof = _refresh_profile()
        enriched = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
        ss.game_options = build_radial_options(
            item, batch, _candidate_words(), enriched
        )
        ss.game_options_key = options_key
    options = ss.game_options

    for row in range(2):
        cols = st.columns(4)
        for col in range(4):
            oi = row * 4 + col
            if oi >= len(options):
                break
            opt = options[oi]
            with cols[col]:
                if st.button(
                    opt["label"],
                    key=f"opt_{idx}_{oi}",
                    disabled=ss.game_answered,
                    use_container_width=True,
                ):
                    ss.game_answered = True
                    ss.game_result = {
                        "is_correct": bool(opt["is_correct"]),
                        "chosen": str(opt["label"]),
                    }
                    try:
                        record_user_match_result(
                            _refresh_profile(), ss.setup_lang, word,
                            str(item.get("lemma") or word),
                            bool(opt["is_correct"]), users_dir=USERS_DIR,
                        )
                    except Exception as exc:
                        st.error(f"Could not save: {exc}")
                    st.rerun()

    # ── 4) Feedback + explanation (bottom — scroll if needed) ───────────
    if ss.game_answered:
        correct_ans = str(item.get("primary_translation") or "")
        if ss.game_result and ss.game_result["is_correct"]:
            st.markdown(f"✅ Correct — **{correct_ans}**")
        else:
            picked = ss.game_result["chosen"] if ss.game_result else ""
            st.markdown(f"❌ Picked **{picked}** — correct: **{correct_ans}**")

        detail_parts: list[str] = []
        if item.get("lemma") and item["lemma"] != word:
            detail_parts.append(f"lemma: `{item['lemma']}`")
        if item.get("explanation_en"):
            detail_parts.append(str(item["explanation_en"]))
        if detail_parts:
            st.caption(" • ".join(detail_parts))
        if ss.game_flagged:
            st.caption("⚑ Flagged.")

    # ── 5) Action handlers ──────────────────────────────────────────────
    if flag_clicked:
        try:
            enriched = load_enriched_words(ss.setup_lang, output_dir=OUTPUT_DIR)
            flag_word_in_enriched_store(
                enriched, word, lang=ss.setup_lang,
                reported_by=username, chapter=ss.selected_chapter,
                note="Flagged from matching game.",
                output_dir=OUTPUT_DIR,
            )
            ss.game_flagged = True
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    if next_clicked:
        ss.game_index = idx + 1
        ss.game_answered = False
        ss.game_result = None
        ss.game_flagged = False
        ss.game_options_key = ""
        ss.game_options = []
        st.rerun()