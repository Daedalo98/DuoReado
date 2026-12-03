"""Loader page: upload → extract pages → chapter split → per-chapter 3-line scan.

Diagnostics:
- After extraction: per-page char counts + total, so empty pages are visible.
- After "Save Split .txt": persistent stats + preview, no auto-rerun.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datetime import datetime, timezone

from setup_functions import (
    append_manual_correction,
    enriched_words_file_path,
    list_flagged_words,
    replace_enriched_word_entry,
)

import streamlit as st

from config import (
    DEFAULT_MAX_LINE_CHARS,
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_USE_SAFE_OCR,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_TXT_SCAN_CONFIG,
    STOP_WORDS_DIR,
    DATA_DIR,
    language_folder_name, 
    shared_language_data_dir, 
    shared_enriched_words_file, 
    shared_granted_words_file,
)

from loading_functions import (
    apply_chapter_split_and_save_txt,
    check_ollama_connection,
    derive_chapter_page_ranges,
    extract_first_txt_with_pages,
    find_granted_json,
    get_ordered_pages,
    load_granted_words,
    parse_uploaded_chapter_lines_txt,
    process_one_chapter,
    rebuild_words_index_from_disk,
    resolve_page_input,
    safe_slug,
    supported_extensions,
)
from paths import (
    ensure_user_workspace,
    user_granted,
    user_jsons,
    user_texts,
    user_uploads,
)
from streamlit_auth import current_user


# ---------------------------------------------------------------------------
# Auth + workspace
# ---------------------------------------------------------------------------
username = current_user()
if not username:
    st.warning("Please log in on the home page first.")
    st.stop()

ensure_user_workspace(username)
UPLOAD_DIR = user_uploads(username)
TXT_DIR = user_texts(username)
OUTPUT_DIR = user_jsons(username)
USER_GRANTED_DIR = user_granted(username)

ss = st.session_state
ss.setdefault("doc_lang", DEFAULT_SOURCE_LANGUAGE)
ss.setdefault("use_safe_ocr", DEFAULT_USE_SAFE_OCR)
ss.setdefault("max_line_chars", DEFAULT_MAX_LINE_CHARS)
ss.setdefault("doc_stem", "document")
ss.setdefault("page_segments", [])
ss.setdefault("chapter_defs", [])
ss.setdefault("chapter_lines", {})
ss.setdefault("ollama_url", OLLAMA_BASE_URL)
ss.setdefault("txt_scan_model", str(OLLAMA_TXT_SCAN_CONFIG["model"]))
ss.setdefault("last_save_result", None)


def _page_diag(segments: list[list[str]]) -> dict[str, Any]:
    """Per-page char counts + total; used to surface empty pages."""
    rows = []
    total = 0
    for label, text in segments:
        n = len(str(text or "").strip())
        total += n
        rows.append((label, n))
    return {
        "count": len(segments),
        "total_chars": total,
        "empty": [lbl for lbl, n in rows if n == 0],
        "rows": rows,
    }


def _find_granted(lang: str) -> Path | None:
    """Find `granted_<lang>.json` in `data/<language>/` (with fallback to `STOP_WORDS_DIR`)."""
    found = shared_granted_words_file(lang, data_dir=DATA_DIR, legacy_granted_dir=STOP_WORDS_DIR)
    if found is not None:
        return found
    return find_granted_json(lang, stop_words_dir=STOP_WORDS_DIR)


def _fmt_translation(entry: dict) -> str:
    """One-line preview of a word entry's primary translation."""
    tr = entry.get("translations_en") or []
    if isinstance(tr, list) and tr:
        return str(tr[0])
    if isinstance(tr, str) and tr:
        return tr
    return "—"


st.title("📄 Document Loader")

# =============================================================================
# 1. Upload & extract pages
# =============================================================================
st.header("1. Upload & Extract Page-Marked .txt")

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        lang = st.selectbox(
            "Source language",
            options=list(LANGUAGE_CONFIGS.keys()),
            format_func=lambda c: LANGUAGE_CONFIGS[c]["label"],
            index=list(LANGUAGE_CONFIGS.keys()).index(ss.doc_lang)
            if ss.doc_lang in LANGUAGE_CONFIGS else 0,
        )
        ss.doc_lang = lang
    with c2:
        ss.max_line_chars = int(st.number_input(
            "Max chars / line", 50, 2000, int(ss.max_line_chars), 10
        ))
    with c3:
        ss.use_safe_ocr = st.checkbox("Safe OCR", value=bool(ss.use_safe_ocr))

    accepted = [e.lstrip(".") for e in supported_extensions()]
    up = st.file_uploader("Source document", type=accepted, key="src_uploader")

    if up is not None and st.button("Extract pages", type="primary"):
        with st.spinner("Extracting…"):
            staged = UPLOAD_DIR / up.name
            staged.write_bytes(up.getvalue())
            stem = staged.stem
            ss.doc_stem = stem
            ss.chapter_defs = []
            ss.chapter_lines = {}
            ss["last_save_result"] = None
            pages_txt, pages = extract_first_txt_with_pages(
                staged, TXT_DIR, bool(ss.use_safe_ocr)
            )
            ss.page_segments = [[p, t] for p, t in pages]
            ss["last_extract_result"] = {
                "pages": len(pages),
                "pages_txt": pages_txt.name,
                "chars": sum(len((t or "").strip()) for _, t in pages),
                "empty_pages": [p for p, t in pages if not (t or "").strip()],
            }
            st.rerun()

    # Persistent extraction diagnostic
    er = ss.get("last_extract_result")
    if er:
        diag = _page_diag(ss.page_segments)
        if er["chars"] == 0:
            st.error(
                f"⚠️ Extracted {er['pages']} pages but **0 characters**. "
                "This document has no extractable text layer (likely a scanned image PDF). "
                "The `.txt` will be empty and any split will be empty too."
            )
        elif len(er["empty_pages"]) == er["pages"]:
            st.warning(
                f"⚠️ All {er['pages']} pages are empty (no extractable text)."
            )
        else:
            st.success(
                f"Extracted {er['pages']} pages, {er['chars']:,} chars → `{er['pages_txt']}`"
            )
            if er["empty_pages"]:
                st.warning(
                    f"{len(er['empty_pages'])} empty page(s): "
                    + ", ".join(er["empty_pages"][:8])
                    + ("…" if len(er["empty_pages"]) > 8 else "")
                )
        with st.expander("Page content diagnostic"):
            for label, n in diag["rows"]:
                st.write(f"`{label}` — {n:,} chars")

# =============================================================================
# 2. Chapter split
# =============================================================================
st.header("2. Chapter Split")

ordered_pages = get_ordered_pages(
    [(str(p), str(t)) for p, t in ss.page_segments]
)

with st.container(border=True):
    if not ordered_pages:
        st.info("Upload a document first, or resume from an existing `.txt` below.")
    else:
        st.caption(f"{len(ordered_pages)} pages — **{ordered_pages[0]} → {ordered_pages[-1]}**")

        if not ss.chapter_defs:
            ss.chapter_defs = [{"name": "chapter 1", "start": ordered_pages[0]}]

        for idx, chap in enumerate(list(ss.chapter_defs)):
            with st.expander(f"Chapter #{idx + 1}: {chap['name']}", expanded=True):
                c1, c2, c3 = st.columns([3, 2, 1])
                with c1:
                    nm = st.text_input(
                        "Name", value=chap["name"], key=f"chap_name_{idx}"
                    )
                    ss.chapter_defs[idx]["name"] = (nm or f"chapter {idx + 1}").strip()
                with c2:
                    raw = st.text_input(
                        "Start page", value=chap["start"], key=f"chap_start_{idx}"
                    )
                    resolved = resolve_page_input(raw, ordered_pages)
                    if resolved:
                        ss.chapter_defs[idx]["start"] = resolved
                    elif raw:
                        st.caption(f"⚠️ '{raw}' is not a page in this document — keeping '{chap['start']}'.")
                with c3:
                    if st.button(
                        "Delete",
                        key=f"chap_del_{idx}",
                        disabled=len(ss.chapter_defs) <= 1,
                        use_container_width=True,
                    ):
                        ss.chapter_defs.pop(idx)
                        st.rerun()

        if ss.chapter_defs:
            ranges = derive_chapter_page_ranges(ss.chapter_defs, ordered_pages)
            st.caption("Ranges: " + " | ".join(
                f"**{r['name']}**: {r['start']} → {r['end']}" for r in ranges
            ))

        c1, c2 = st.columns(2)
        with c1:
            if st.button("➕ Add chapter", use_container_width=True):
                n = len(ss.chapter_defs) + 1
                ss.chapter_defs.append({"name": f"chapter {n}", "start": ordered_pages[-1]})
                st.rerun()
        with c2:
            if st.button("💾 Save Split .txt", type="primary", use_container_width=True):
                target = TXT_DIR / f"{ss.doc_stem}_split_lines.txt"
                ranges, chap_lines, saved = apply_chapter_split_and_save_txt(
                    [(p, t) for p, t in ss.page_segments],
                    ss.chapter_defs,
                    target,
                    int(ss.max_line_chars),
                )
                ss.chapter_lines = chap_lines
                total = sum(len(v) for v in chap_lines.values())
                size_bytes = saved.stat().st_size if saved.exists() else 0

                per_chapter = {
                    name: {
                        "lines": len(lines),
                        "chars": sum(len(l) for l in lines),
                    }
                    for name, lines in chap_lines.items()
                }
                preview_lines: list[str] = []
                try:
                    preview_lines = saved.read_text(encoding="utf-8").splitlines()[:30]
                except Exception:
                    pass

                ss["last_save_result"] = {
                    "name": saved.name,
                    "chapters": len(chap_lines),
                    "total_lines": total,
                    "size_bytes": size_bytes,
                    "per_chapter": per_chapter,
                    "ranges": ranges,
                    "preview": "\n".join(preview_lines),
                }
                # No st.rerun(): keep the diagnostics visible

        # Persistent save diagnostic
        sr = ss.get("last_save_result")
        if sr:
            if sr["total_lines"] == 0:
                st.error(
                    f"⚠️ `{sr['name']}` was written but contains **0 text lines**. "
                    "This usually means the source pages had no extractable text "
                    "or none of your chapter ranges contain any non-empty page."
                )
                st.write("**Chapter breakdown:**")
                for name, stats in sr["per_chapter"].items():
                    st.write(f"- `{name}` — {stats['lines']} lines, {stats['chars']:,} chars")
                st.write("**Ranges actually used:**")
                for r in sr["ranges"]:
                    st.write(f"- `{r['name']}`: {r['start']} → {r['end']}")
            elif sr["size_bytes"] < 200:
                st.warning(
                    f"`{sr['name']}` is only {sr['size_bytes']} bytes "
                    f"({sr['total_lines']} lines, {sr['chapters']} chapters). "
                    "Double-check the preview below."
                )
            else:
                st.success(
                    f"Saved `{sr['name']}` — "
                    f"{sr['chapters']} chapter(s), {sr['total_lines']:,} lines, "
                    f"{sr['size_bytes']:,} bytes"
                )
            with st.expander("Per-chapter breakdown"):
                for name, stats in sr["per_chapter"].items():
                    st.write(
                        f"**{name}** — {stats['lines']:,} lines, "
                        f"{stats['chars']:,} chars"
                    )
            with st.expander("First 30 lines of saved file"):
                st.code(sr["preview"], language="text")

# =============================================================================
# 3. Resume from .txt (single uploader)
# =============================================================================
st.header("3. Resume From Existing .txt")

with st.container(border=True):
    st.caption(
        "Upload a `*_split_lines.txt` or `*_after_llm.txt`. "
        "Chapter markers (`--- CHAPTER: … ---`) drive parsing; otherwise a single chapter is assumed."
    )
    rtxt = st.file_uploader("Resume .txt", type=["txt"], key="resume_txt")
    if rtxt is not None and st.button("Load Resume .txt"):
        try:
            text = rtxt.getvalue().decode("utf-8", errors="replace")
            parsed = parse_uploaded_chapter_lines_txt(text)
            stem = (
                Path(rtxt.name).stem
                .replace("_split_lines", "")
                .replace("_after_llm", "")
            )
            ss.doc_stem = stem or "resumed_doc"
            ss.chapter_lines = parsed
            ss["last_save_result"] = None
            (TXT_DIR / rtxt.name).write_text(text, encoding="utf-8")
            total = sum(len(v) for v in parsed.values())
            st.success(f"Loaded {len(parsed)} chapter(s), {total:,} lines from `{rtxt.name}`.")
        except Exception as exc:
            st.error(f"Could not parse .txt: {exc}")

# =============================================================================
# 4. Per-chapter 3-line scan (chunked — one chapter per click)
# =============================================================================
st.header("4. Process Chapters (3-Line Ollama Scan)")

with st.container(border=True):
    c1, c2 = st.columns(2)
    with c1:
        ss.ollama_url = st.text_input("Ollama URL", value=ss.ollama_url)
    with c2:
        ss.txt_scan_model = st.text_input("Scan model", value=ss.txt_scan_model)
    if st.button("Test Ollama"):
        try:
            models = check_ollama_connection(ss.ollama_url)
            st.success(f"OK — models: {', '.join(models) or '(none)'}")
        except Exception as exc:
            st.error(str(exc))

if not ss.chapter_lines:
    st.info("Save a chapter split or resume from .txt above.")
else:
    stem = ss.doc_stem
    lang_code = (ss.doc_lang or DEFAULT_SOURCE_LANGUAGE).lower()
    scan_cfg = {
        **OLLAMA_TXT_SCAN_CONFIG,
        "model": ss.txt_scan_model.strip() or OLLAMA_TXT_SCAN_CONFIG["model"],
    }

    granted_path = _find_granted(lang_code)
    granted_words = None
    if granted_path:
        granted_words = load_granted_words(granted_path)
        st.caption(f"Granted filter: `{granted_path.name}` ({len(granted_words)} words)")
    else:
        st.caption("⚠️ No `granted_<lang>.json` found — no word filter applied.")
        with st.expander("Upload a `granted_<lang>.json`"):
            gfile = st.file_uploader("Granted JSON", type=["json"], key="granted_upload")
            if gfile is not None and st.button("Save granted file"):
                target_dir = shared_language_data_dir(lang_code, data_dir=DATA_DIR, create=True)
                out_file = target_dir / gfile.name
                out_file.write_bytes(gfile.getvalue())
                st.success(f"Saved to `{out_file}`")
                st.rerun()

    chap_names = list(ss.chapter_lines.keys())
    num_chapters = len(chap_names)

    st.subheader("Chapter status")
    for chap_idx, chap_name in enumerate(chap_names, start=1):
        c_slug = safe_slug(chap_name)
        after_path = TXT_DIR / f"{stem}_{c_slug}_after_llm.txt"
        ckpt_path = OUTPUT_DIR / f"{stem}_{c_slug}_checkpoint.json"
        total_lines = len([l for l in ss.chapter_lines[chap_name] if l.strip()])

        ckpt: dict = {}
        if ckpt_path.exists():
            try:
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            except Exception:
                ckpt = {}
        done = int(ckpt.get("lines_done") or 0)
        completed = bool(ckpt.get("completed"))

        with st.container(border=True):
            col_a, col_b, col_c = st.columns([4, 2, 1])
            with col_a:
                st.markdown(f"**{chap_idx}. {chap_name}**")
                if completed:
                    st.caption(f"✅ Complete — {done}/{total_lines} lines")
                elif done > 0:
                    st.caption(f"⏳ In progress — {done}/{total_lines} lines (checkpoint)")
                else:
                    st.caption(f"○ Not started — {total_lines} lines")
            with col_b:
                if total_lines:
                    st.progress(min(done / total_lines, 1.0))
            with col_c:
                if st.button(
                    "▶ Process" if not completed else "↻ Redo",
                    key=f"proc_{chap_idx}",
                    disabled=completed,
                    use_container_width=True,
                ):
                    status = st.status(f"Processing '{chap_name}'…", expanded=True)
                    bar = st.progress(0.0)
                    detail = st.empty()

                    def _cb(info: dict, _bar=bar, _detail=detail) -> None:
                        d, t = info["done"], max(info["total"], 1)
                        _bar.progress(min(d / t, 1.0))
                        _detail.text(f"{d}/{t} — {info['detail']}")

                    try:
                        process_one_chapter(
                            stem=stem,
                            chap_name=chap_name,
                            chap_idx=chap_idx,
                            num_chapters=num_chapters,
                            chapter_lines=ss.chapter_lines[chap_name],
                            txt_dir=TXT_DIR,
                            output_dir=OUTPUT_DIR,
                            source_language=lang_code,
                            max_line_chars=int(ss.max_line_chars),
                            txt_scan_config=scan_cfg,
                            base_url=ss.ollama_url,
                            progress_callback=_cb,
                        )
                        rebuild_words_index_from_disk(
                            stem, ss.chapter_lines, TXT_DIR, OUTPUT_DIR, granted_words
                        )
                        status.update(
                            label=f"✓ '{chap_name}' complete", state="complete"
                        )
                        st.rerun()
                    except Exception as exc:
                        status.update(label=f"✗ {exc}", state="error")

# =============================================================================
# 5. words_by_chapter.json — inline editor
# =============================================================================
st.header("5. words_by_chapter.json")

stem = ss.doc_stem
words_path = OUTPUT_DIR / f"{stem}_words_by_chapter.json"

if not words_path.exists():
    st.info("Will appear after processing at least one chapter.")
else:
    raw = words_path.read_text(encoding="utf-8")
    st.download_button(
        "⬇ Download words_by_chapter.json",
        data=raw,
        file_name=words_path.name,
        mime="application/json",
    )
    with st.expander("Edit & save JSON", expanded=False):
        edited = st.text_area("JSON", value=raw, height=400, key="words_json_editor")
        if st.button("💾 Save JSON", type="primary"):
            try:
                parsed = json.loads(edited)
                if not isinstance(parsed, (dict, list)):
                    raise ValueError("Top-level must be an object or array.")
                words_path.write_text(
                    json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                st.success("Saved.")
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")


# =============================================================================
# 6. Flagged Words Management
# =============================================================================
st.header("6. Flagged Words Management")
st.caption(
    "Fix a flagged word, save the correction, and unflag it in one step. "
    "Every correction is appended to `manual_corrections.json` as a training pair."
)

# Discover any enriched_words_<lang>.json in this user's workspace

# Discover shared enriched word files per language
enriched_files: list[Path] = []
for code in LANGUAGE_CONFIGS.keys():
    ef = shared_enriched_words_file(code, data_dir=DATA_DIR, legacy_output_dir=OUTPUT_DIR, create_dir=False)
    if ef.exists() and ef not in enriched_files:
        enriched_files.append(ef)

with st.container(border=True):
    if not enriched_files:
        st.info(
            "No `enriched_words_<lang>.json` in your workspace yet. "
            "Enrich words on the Setup page first."
        )
    else:
        # Pick language
        lang_codes = [p.stem.replace("enriched_words_", "") for p in enriched_files]
        if len(lang_codes) > 1:
            pref = (
                ss.get("setup_lang")
                or ss.get("doc_lang")
                or lang_codes[0]
            )
            default_idx = lang_codes.index(pref) if pref in lang_codes else 0
            active_lang = st.selectbox(
                "Enriched file (language)",
                options=lang_codes,
                index=default_idx,
                format_func=lambda c: (
                    f"{LANGUAGE_CONFIGS.get(c, {}).get('label', c)} — enriched_words_{c}.json"
                ),
                key="flagged_lang_pick",
            )
        else:
            active_lang = lang_codes[0]

        corrections_path = OUTPUT_DIR / "manual_corrections.json"

        # Small stats row
        flagged = list_flagged_words(active_lang, output_dir=OUTPUT_DIR)
        n_corr = 0
        if corrections_path.exists():
            try:
                n_corr = len(
                    json.loads(corrections_path.read_text(encoding="utf-8"))
                    .get("corrections", [])
                )
            except Exception:
                n_corr = 0

        c1, c2 = st.columns(2)
        with c1:
            st.metric("🚩 Flagged words", len(flagged))
        with c2:
            st.metric("📝 Corrections recorded", n_corr)

        if corrections_path.exists():
            st.download_button(
                "⬇ Download manual_corrections.json",
                data=corrections_path.read_bytes(),
                file_name="manual_corrections.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()

        if not flagged:
            st.success(f"No flagged words in `enriched_words_{active_lang}.json`. 🎉")
        else:
            ss.setdefault("flagged_edit_word", "")

            flagged_words = sorted(flagged.keys())
            # No `key=` so a shrinking list (after unflag) never errors on stale value
            selected = st.radio(
                "Pick a flagged word to review",
                options=flagged_words,
                index=(
                    flagged_words.index(ss.flagged_edit_word)
                    if ss.flagged_edit_word in flagged_words else 0
                ),
                horizontal=False,
                format_func=lambda w: (
                    f"{w}  →  {_fmt_translation(flagged[w])}"
                ),
            )
            ss.flagged_edit_word = selected

            entry = flagged[selected]
            reports = entry.get("flag_reports") or []
            if reports:
                with st.expander(f"📋 Flag reports ({len(reports)})", expanded=False):
                    for r in reports:
                        st.markdown(
                            f"- `{r.get('timestamp', '?')}` — "
                            f"by **{r.get('reported_by', '?')}** "
                            f"(chapter: `{r.get('chapter', '') or '—'}`)  \n"
                            f"  _{r.get('note', '')}_"
                        )

            st.markdown(f"**Edit the entry for `{selected}`** (raw JSON):")
            edited = st.text_area(
                "Entry JSON",
                value=json.dumps(entry, ensure_ascii=False, indent=2),
                height=340,
                key=f"flagged_editor_{active_lang}_{selected}",
                label_visibility="collapsed",
            )

            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "💾 Save correction & unflag",
                    type="primary",
                    use_container_width=True,
                    key=f"unflag_{active_lang}_{selected}",
                ):
                    try:
                        new_entry = json.loads(edited)
                        if not isinstance(new_entry, dict):
                            raise ValueError("Entry must be a JSON object.")
                        # Preserve reports + always clear the flag
                        new_entry["flag_reports"] = reports
                        new_entry["flagged"] = False

                        # 1) Replace in enriched_words_<lang>.json (atomic, locked)
                        replace_enriched_word_entry(
                            selected, new_entry, active_lang, OUTPUT_DIR
                        )

                        # 2) Append training pair to manual_corrections.json (atomic, locked)
                        append_manual_correction(
                            {
                                "word": selected,
                                "language": active_lang,
                                "corrected_at": datetime.now(timezone.utc).isoformat(
                                    timespec="seconds"
                                ),
                                "corrected_by": username,
                                "reports": reports,
                                "original": entry,        # flagged entry as found
                                "corrected": new_entry,   # user's fixed entry
                            },
                            OUTPUT_DIR,
                        )

                        ss.flagged_edit_word = ""
                        st.success(
                            f"Saved '{selected}'. Unflagged and recorded a correction "
                            f"in `manual_corrections.json`."
                        )
                        st.rerun()
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON: {exc}")
                    except Exception as exc:
                        st.error(f"Save failed: {exc}")

            with c2:
                if st.button(
                    "🗑 Unflag without recording",
                    use_container_width=True,
                    key=f"skip_{active_lang}_{selected}",
                ):
                    try:
                        cleared = dict(entry)
                        cleared["flagged"] = False
                        replace_enriched_word_entry(
                            selected, cleared, active_lang, OUTPUT_DIR
                        )
                        ss.flagged_edit_word = ""
                        st.success(
                            f"Unflagged '{selected}' without adding a training pair."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))