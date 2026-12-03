"""Backend helpers for Page 3 (/training): Step 3 sentence gap & translation practice.

Implements:
1. Cross-page enrichment stop registry + `stop_enrichment_for_user(...)` so starting Step 3
   immediately halts any running Page 2 enrichment thread for that user/language.
2. Userfile vocabulary ranking (top half vs bottom by mastery ratio `correct/seen`, breaking
   ties with fewer `correct`) and granted-word loading (`granted_<lang>.json`).
3. Strict vocabulary validation & retry loop (up to `STEP3_GEN_RETRIES` attempts, then warning
   suggesting vocabulary expansion) using 16 random top-half words + 1 distinct bottom target
   word + `granted_<lang>.json` words.
4. Two-model Ollama generation:
   - Model/config 1 (`OLLAMA_STEP3_SENTENCE_CONFIG`): gap sentence + target/distractor forms.
   - Model/config 2 (`OLLAMA_STEP3_TRANSLATE_CONFIG`): 1 correct English translation + 7 wrong ones.
5. Background sentence buffer (up to `STEP3_SENTENCE_BUFFER_MAX` unseen sentences per user/lang
   persisted in `user_<username>.json`), mistake queue (`step3_mistakes` per lang), and flagged
   sentence archive (`DATA_DIR / flagged_sentences_<lang>.json`).
6. Exact `seen` / `correct` updates for gap and translation steps while keeping granted words out
   of the userfile and stat updates.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    DATA_DIR,
    DEFAULT_SOURCE_LANGUAGE,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_STEP3_SENTENCE_CONFIG,
    OLLAMA_STEP3_TRANSLATE_CONFIG,
    OLLAMA_TIMEOUT_SECONDS,
    STEP3_ERROR_STUDY_MAX,
    STEP3_GEN_RETRIES,
    STEP3_LENIENT_MIN_SENTENCE_WORDS,
    STEP3_MAX_SENTENCE_WORDS,
    STEP3_MIN_KNOWN_WORDS,
    STEP3_MIN_SENTENCE_WORDS,
    STEP3_OPTION_COUNT,
    STEP3_SENTENCE_BUFFER_MAX,
    STEP3_TRANSLATE_RETRIES,
    STOP_WORDS_DIR,
    USERS_DIR,
)
from loading_functions import (
    find_granted_json,
    load_granted_words,
    normalize_word,
    tokenize_text,
)
from setup_functions import (
    _atomic_write_json,
    _enriched_lock,
    _user_lock,
    load_enriched_words,
    load_user_profile,
    record_user_match_result,
    sanitize_username,
    save_user_profile,
)

# =============================================================================
# 1. ENRICHMENT STOP REGISTRY (CROSS-PAGE SAFE)
# =============================================================================

_ACTIVE_ENRICHMENT: dict[tuple[str, str], dict[str, Any]] = {}
_ACTIVE_ENRICHMENT_GUARD = threading.Lock()


def register_active_enrichment(
    username: str,
    lang: str,
    stop_event: threading.Event | None,
    thread: threading.Thread | None = None,
) -> None:
    """Register an active enrichment run so other pages/sessions can stop it cleanly."""
    uname = sanitize_username(username)
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    if not uname:
        return
    with _ACTIVE_ENRICHMENT_GUARD:
        _ACTIVE_ENRICHMENT[(uname, lang_code)] = {
            "stop_event": stop_event,
            "thread": thread,
            "updated_at": time.time(),
        }


def clear_active_enrichment(username: str, lang: str) -> None:
    """Clear enrichment registry entry once finished or stopped."""
    uname = sanitize_username(username)
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    with _ACTIVE_ENRICHMENT_GUARD:
        _ACTIVE_ENRICHMENT.pop((uname, lang_code), None)


def stop_enrichment_for_user(
    username: str,
    lang: str | None = None,
    session_state: Any = None,
    join_timeout: float = 0.25,
) -> bool:
    """Signal any running Page 2 enrichment thread to stop. Returns True if something was signaled."""
    uname = sanitize_username(username)
    lang_code = (lang or "").strip().lower()
    signaled = False

    if session_state is not None:
        ev = session_state.get("enrich_stop_event")
        prog = session_state.get("enrich_progress")
        if isinstance(ev, threading.Event) and not ev.is_set():
            ev.set()
            signaled = True
        if isinstance(prog, dict) and prog.get("running"):
            prog["stopped"] = True
            signaled = True

    with _ACTIVE_ENRICHMENT_GUARD:
        targets = [
            key
            for key in _ACTIVE_ENRICHMENT
            if key[0] == uname and (not lang_code or key[1] == lang_code)
        ]
        entries = [_ACTIVE_ENRICHMENT[k] for k in targets]

    for entry in entries:
        ev = entry.get("stop_event")
        th = entry.get("thread")
        if isinstance(ev, threading.Event) and not ev.is_set():
            ev.set()
            signaled = True
        if isinstance(th, threading.Thread) and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=max(0.0, float(join_timeout)))

    return signaled


# =============================================================================
# 2. USER VOCABULARY POOLS & GRANTED WORDS
# =============================================================================

def load_step3_granted_words(
    lang: str,
    user_granted_dir: str | Path | None = None,
    stop_words_dir: str | Path = STOP_WORDS_DIR,
) -> set[str]:
    """Load allowed granted words for `lang` from user workspace first, then shared STOP_WORDS_DIR."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    candidates: list[Path] = []
    if user_granted_dir is not None:
        ug = Path(user_granted_dir)
        for name in (f"granted_{lang_code}.json", f"{lang_code}_granted.json", "granted.json"):
            p = ug / name
            if p.is_file():
                candidates.append(p)
                break
    shared = find_granted_json(lang_code, stop_words_dir=stop_words_dir)
    if shared is not None and shared not in candidates:
        candidates.append(shared)

    allowed: set[str] = set()
    for p in candidates:
        try:
            allowed.update(load_granted_words(p))
        except Exception:
            pass
    return allowed


def collect_user_vocab_entries(
    profile: dict[str, Any],
    lang: str,
    granted_words: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Collect vocabulary entries from `profile["languages"][lang]`, excluding granted words.

    Mastery ratio is `correct / max(seen, 1)`. Entries are sorted by highest mastery ratio
    first, breaking ties with FEWER `correct` (and deterministically by word).
    """
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    granted = {normalize_word(w) for w in (granted_words or set()) if normalize_word(w)}
    lang_tree = (profile.get("languages") or {}).get(lang_code) or {}
    if not isinstance(lang_tree, dict):
        return []

    by_word: dict[str, dict[str, Any]] = {}
    for raw_lemma, forms in lang_tree.items():
        if not isinstance(forms, dict):
            continue
        norm_lemma = normalize_word(str(raw_lemma)) or str(raw_lemma).strip().lower()
        for raw_form, stats in forms.items():
            if not isinstance(stats, dict):
                continue
            nw = normalize_word(str(raw_form))
            if not nw or nw in granted:
                continue
            seen = int(stats.get("seen") or 0)
            correct = int(stats.get("correct") or 0)
            if seen <= 0:
                continue
            ratio = correct / max(seen, 1)
            prev = by_word.get(nw)
            if prev is None or seen > prev["seen"] or (seen == prev["seen"] and correct > prev["correct"]):
                by_word[nw] = {
                    "word": nw,
                    "lemma": norm_lemma or nw,
                    "seen": seen,
                    "correct": correct,
                    "ratio": ratio,
                }

    entries = list(by_word.values())
    # Highest mastery ratio first; tie-break by fewer `correct` (as specified).
    entries.sort(key=lambda e: (-e["ratio"], e["correct"], e["word"]))
    return entries


def split_top_and_bottom_vocab(
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ranked user vocabulary into top half (best-known) and bottom (lesser-known).

    `entries` arrives sorted highest mastery ratio first (ties broken by fewer `correct`).
    """
    if not entries:
        return [], []
    if len(entries) == 1:
        return list(entries), list(entries)
    mid = max(1, len(entries) // 2)
    top_half = list(entries[:mid])
    bottom_pool = list(entries[mid:]) if mid < len(entries) else list(entries)
    bottom_pool.sort(key=lambda e: (e["ratio"], e["correct"], e["word"]))
    return top_half, bottom_pool


def pick_sentence_word_selection(
    profile: dict[str, Any],
    lang: str,
    granted_words: set[str] | None = None,
    used_target_words: set[str] | None = None,
    top_k: int = 16,
    min_known_words: int = STEP3_MIN_KNOWN_WORDS,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Select 16 random words from the top half + 1 distinct word from the bottom."""
    r = rng or random
    entries = collect_user_vocab_entries(profile, lang=lang, granted_words=granted_words)
    if len(entries) < int(min_known_words):
        raise ValueError(
            f"Not enough vocabulary in userfile for '{lang}' ({len(entries)}/{int(min_known_words)} required). "
            "Expand your vocabulary on the Setup page first."
        )

    top_half, bottom_pool = split_top_and_bottom_vocab(entries)
    used_targets = {normalize_word(w) for w in (used_target_words or set()) if normalize_word(w)}

    available_targets = [e for e in bottom_pool if e["word"] not in used_targets]
    if not available_targets:
        raise ValueError(
            "All lesser-known words from the bottom pool have already been used as gap targets "
            "in this session. Stop and start a new session or expand your vocabulary."
        )

    target_entry = r.choice(available_targets)
    top_candidates = [e["word"] for e in top_half if e["word"] != target_entry["word"]]
    if len(top_candidates) < top_k:
        extra = [e["word"] for e in entries if e["word"] != target_entry["word"] and e["word"] not in top_candidates]
        top_candidates.extend(extra)

    sampled_top = r.sample(top_candidates, k=min(int(top_k), len(top_candidates)))
    return {
        "target": target_entry,
        "top_words": sampled_top,
        "top_half_count": len(top_half),
        "bottom_count": len(bottom_pool),
    }


# =============================================================================
# 3. OLLAMA CALLS, GAP SENTENCE VALIDATION & 8-OPTION BUILDERS
# =============================================================================

def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from Ollama.")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from Ollama.")
    return parsed


def _call_step3_ollama(
    prompt: str,
    step_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/generate"
    model = str(step_config.get("model") or OLLAMA_STEP3_SENTENCE_CONFIG["model"])
    system_prompt = str(step_config.get("system_prompt") or "")
    options = dict(step_config.get("options") or {})

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if "think" in step_config:
        payload["think"] = bool(step_config["think"])

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wrapper = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Ollama request failed ({base_url}): {exc}") from exc

    return _extract_json_dict(str(wrapper.get("response") or ""))


def _ensure_single_gap(raw_sentence: str, target_word: str, target_form: str) -> tuple[str, str, str]:
    """Normalize gap marker (`___`) in `raw_sentence` and return `(gap_sentence, completed_sentence, ans_form)`."""
    s = re.sub(r"\s+", " ", (raw_sentence or "").strip())
    ans = normalize_word(target_form) or normalize_word(target_word)
    if not ans:
        raise ValueError("Missing target word/form.")

    s = re.sub(r"_{2,}|\[\s*gap\s*\]|\(\s*gap\s*\)", "___", s, flags=re.IGNORECASE)

    if "___" not in s:
        pattern = re.compile(rf"{re.escape(ans)}", flags=re.IGNORECASE)
        if pattern.search(s):
            s = pattern.sub("___", s, count=1)
        else:
            t_norm = normalize_word(target_word)
            t_pat = re.compile(rf"{re.escape(t_norm)}", flags=re.IGNORECASE)
            if t_norm and t_pat.search(s):
                s = t_pat.sub("___", s, count=1)
            else:
                raise ValueError("Generated sentence does not contain a gap (`___`) for target word.")

    parts = s.split("___")
    if len(parts) > 2:
        s = parts[0] + "___" + ans.join(parts[1:])

    completed = s.replace("___", ans, 1)
    return s, completed, ans


def _validate_sentence_vocabulary(
    completed_sentence: str,
    allowed_words: set[str],
    min_words: int,
    max_words: int,
) -> tuple[bool, str, list[str]]:
    """Verify sentence length and ensure every token is in `allowed_words`."""
    tokens = tokenize_text(completed_sentence)
    if len(tokens) < min_words:
        return False, f"Sentence too short ({len(tokens)} < {min_words} words).", tokens
    if len(tokens) > max_words:
        return False, f"Sentence too long ({len(tokens)} > {max_words} words).", tokens

    disallowed = [tok for tok in tokens if tok not in allowed_words]
    if disallowed:
        return False, f"Disallowed words used: {', '.join(sorted(set(disallowed)))}", tokens
    return True, "", tokens


def build_gap_options_from_userfile(
    correct_form: str,
    target_lemma: str,
    profile: dict[str, Any],
    lang: str,
    granted_words: set[str] | None = None,
    enriched_store: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Build 8 gap options: 1 correct surface form + 7 distractors from DIFFERENT lemmas in userfile."""
    r = rng or random
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    granted = {normalize_word(w) for w in (granted_words or set()) if normalize_word(w)}
    correct_norm = normalize_word(correct_form)
    t_lemma_norm = normalize_word(target_lemma)
    enriched_words = (enriched_store or {}).get("words") or {}

    lang_tree = (profile.get("languages") or {}).get(lang_code) or {}
    candidate_forms: list[str] = []
    seen_labels: set[str] = {correct_norm}

    other_lemma_forms: list[str] = []
    for raw_lem, forms in lang_tree.items():
        if not isinstance(forms, dict):
            continue
        lem_norm = normalize_word(str(raw_lem))
        if lem_norm == t_lemma_norm:
            continue
        for raw_form, stats in forms.items():
            if not isinstance(stats, dict) or int(stats.get("seen") or 0) <= 0:
                continue
            nf = normalize_word(str(raw_form))
            if not nf or nf in granted or nf in seen_labels:
                continue
            e_lem = normalize_word(str((enriched_words.get(nf) or {}).get("lemma") or lem_norm))
            if e_lem == t_lemma_norm:
                continue
            other_lemma_forms.append(nf)

    r.shuffle(other_lemma_forms)
    for nf in other_lemma_forms:
        if len(candidate_forms) >= STEP3_OPTION_COUNT - 1:
            break
        if nf not in seen_labels:
            seen_labels.add(nf)
            candidate_forms.append(nf)

    idx = 1
    while len(candidate_forms) < STEP3_OPTION_COUNT - 1:
        placeholder = f"word_{idx}"
        if placeholder not in seen_labels:
            seen_labels.add(placeholder)
            candidate_forms.append(placeholder)
        idx += 1

    options = [{"label": correct_norm, "is_correct": True}] + [
        {"label": f, "is_correct": False} for f in candidate_forms[: STEP3_OPTION_COUNT - 1]
    ]
    r.shuffle(options)
    return options


def generate_training_sentence_item(
    profile: dict[str, Any],
    lang: str,
    granted_words: set[str] | None = None,
    enriched_store: dict[str, Any] | None = None,
    used_target_words: set[str] | None = None,
    sentence_config: dict[str, Any] | None = None,
    translate_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Generate one validated gap sentence + 8 gap options + 8 translation options."""
    r = rng or random
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    lang_label = LANGUAGE_CONFIGS.get(lang_code, {}).get("label", lang_code)
    granted = {normalize_word(w) for w in (granted_words or set()) if normalize_word(w)}

    selection = pick_sentence_word_selection(
        profile=profile,
        lang=lang_code,
        granted_words=granted,
        used_target_words=used_target_words,
        top_k=16,
        min_known_words=STEP3_MIN_KNOWN_WORDS,
        rng=r,
    )
    target_entry = selection["target"]
    target_word = target_entry["word"]
    target_lemma = target_entry["lemma"]
    top_words = selection["top_words"]

    all_user_words = {e["word"] for e in collect_user_vocab_entries(profile, lang_code, granted)}
    allowed_words: set[str] = set(all_user_words) | set(granted) | {target_word, target_lemma}

    s_cfg = sentence_config or OLLAMA_STEP3_SENTENCE_CONFIG
    t_cfg = translate_config or OLLAMA_STEP3_TRANSLATE_CONFIG

    last_reason = ""
    gap_sentence = ""
    completed_sentence = ""
    correct_form = target_word
    tokens: list[str] = []

    max_attempts = int(STEP3_GEN_RETRIES) + 1
    for attempt in range(1, max_attempts + 1):
        lenient = attempt > int(STEP3_GEN_RETRIES)
        min_w = STEP3_LENIENT_MIN_SENTENCE_WORDS if lenient else STEP3_MIN_SENTENCE_WORDS

        prompt = f"""Language: {lang_label} ({lang_code})
Target lesser-known word (MUST appear as the single gap `___`): "{target_word}" (lemma: "{target_lemma}")
Preferred well-known words (pick a natural subset, do not force all): {", ".join(top_words)}
Allowed function/helper words from granted list (optional): {", ".join(sorted(list(granted))[:40]) or "(none)"}
Sentence length: {min_w} to {STEP3_MAX_SENTENCE_WORDS} words.

Strict rules:
1. Write ONE natural sentence in {lang_label} with a single gap `___` where the target word belongs.
2. Every word in the completed sentence MUST come from the allowed pool (well-known user words, granted words, or inflected form of "{target_lemma}"). Do NOT invent outside words.
3. Return STRICT JSON only:
   {{"sentence": "... ___ ...", "target_form": "<inflected word filling ___>", "context_words": ["..."]}}"""

        try:
            data = _call_step3_ollama(prompt=prompt, step_config=s_cfg, base_url=base_url)
            raw_sent = str(data.get("sentence") or "")
            raw_form = str(data.get("target_form") or target_word)
            g_sent, c_sent, c_form = _ensure_single_gap(raw_sent, target_word, raw_form)
            attempt_allowed = set(allowed_words) | {c_form}
            ok, reason, toks = _validate_sentence_vocabulary(
                completed_sentence=c_sent,
                allowed_words=attempt_allowed,
                min_words=min_w,
                max_words=STEP3_MAX_SENTENCE_WORDS,
            )
            if ok:
                gap_sentence = g_sent
                completed_sentence = c_sent
                correct_form = c_form
                tokens = toks
                break
            last_reason = reason
        except Exception as exc:
            last_reason = str(exc)

    if not completed_sentence:
        raise RuntimeError(
            f"Could not generate a valid sentence for '{target_word}' after {STEP3_GEN_RETRIES} attempts "
            f"({last_reason}). Expand your vocabulary on the Setup page to generate more sentences."
        )

    correct_translation = f"[{completed_sentence}]"
    wrong_translations: list[str] = []
    for _ in range(max(1, int(STEP3_TRANSLATE_RETRIES))):
        try:
            t_data = _call_step3_ollama(
                prompt=f"""Source language: {lang_label} ({lang_code})
Sentence: "{completed_sentence}"

Translate the sentence accurately into English and provide 7 distinct, plausible but incorrect English translations.
Return STRICT JSON only:
{{"translation": "<correct English>", "wrong_translations": ["<w1>", "<w2>", "<w3>", "<w4>", "<w5>", "<w6>", "<w7>"]}}""",
                step_config=t_cfg,
                base_url=base_url,
            )
            tr = str(t_data.get("translation") or "").strip()
            wrongs_raw = t_data.get("wrong_translations") or []
            wrongs: list[str] = []
            seen_tr = {tr.lower()} if tr else set()
            if isinstance(wrongs_raw, list):
                for item in wrongs_raw:
                    w_txt = str(item or "").strip()
                    if w_txt and w_txt.lower() not in seen_tr:
                        seen_tr.add(w_txt.lower())
                        wrongs.append(w_txt)
            if tr and len(wrongs) >= STEP3_OPTION_COUNT - 1:
                correct_translation = tr
                wrong_translations = wrongs[: STEP3_OPTION_COUNT - 1]
                break
            if tr:
                correct_translation = tr
                wrong_translations = wrongs
        except Exception:
            continue

    pad_i = 1
    while len(wrong_translations) < STEP3_OPTION_COUNT - 1:
        cand = f"Alternative meaning #{pad_i}"
        if cand.lower() not in {correct_translation.lower(), *(x.lower() for x in wrong_translations)}:
            wrong_translations.append(cand)
        pad_i += 1

    translation_options = [{"label": correct_translation, "is_correct": True}] + [
        {"label": w, "is_correct": False} for w in wrong_translations[: STEP3_OPTION_COUNT - 1]
    ]
    r.shuffle(translation_options)

    gap_options = build_gap_options_from_userfile(
        correct_form=correct_form,
        target_lemma=target_lemma,
        profile=profile,
        lang=lang_code,
        granted_words=granted,
        enriched_store=enriched_store,
        rng=r,
    )

    unique_sentence_words = []
    seen_sw: set[str] = set()
    for tok in tokens:
        if tok not in seen_sw:
            seen_sw.add(tok)
            unique_sentence_words.append(tok)

    return {
        "id": f"s3_{int(time.time() * 1000)}_{r.randint(1000, 9999)}",
        "language": lang_code,
        "target_word": target_word,
        "target_lemma": target_lemma,
        "correct_gap_form": correct_form,
        "sentence_with_gap": gap_sentence,
        "completed_sentence": completed_sentence,
        "sentence_words": unique_sentence_words,
        "context_words": [w for w in unique_sentence_words if w != correct_form and w not in granted],
        "gap_options": gap_options,
        "translation_en": correct_translation,
        "translation_options": translation_options,
        "is_mistake_review": False,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# =============================================================================
# 4. USERFILE BUFFER, MISTAKES QUEUE & STATS UPDATES
# =============================================================================

def _lang_bucket_key(lang: str) -> str:
    return (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()


def get_step3_mistakes(profile: dict[str, Any], lang: str) -> list[dict[str, Any]]:
    """Return saved mistake sentences for `lang` from `profile`."""
    lc = _lang_bucket_key(lang)
    store = profile.get("step3_mistakes")
    if not isinstance(store, dict):
        return []
    items = store.get(lc)
    return [dict(x) for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def save_step3_mistakes(
    profile: dict[str, Any],
    lang: str,
    mistakes: list[dict[str, Any]],
    users_dir: str | Path = USERS_DIR,
) -> Path:
    """Persist capped mistake sentences for `lang` into `user_<username>.json`."""
    lc = _lang_bucket_key(lang)
    store = profile.setdefault("step3_mistakes", {})
    if not isinstance(store, dict):
        store = {}
        profile["step3_mistakes"] = store
    store[lc] = [dict(x) for x in mistakes[-int(STEP3_ERROR_STUDY_MAX) :]]
    return save_user_profile(profile, users_dir=users_dir)


def get_step3_generated_buffer(profile: dict[str, Any], lang: str) -> list[dict[str, Any]]:
    """Return pre-generated unseen Step 3 sentences for `lang` from `profile`."""
    lc = _lang_bucket_key(lang)
    store = profile.get("step3_generated_buffer")
    if not isinstance(store, dict):
        return []
    items = store.get(lc)
    return [dict(x) for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def save_step3_generated_buffer(
    profile: dict[str, Any],
    lang: str,
    buffer_items: list[dict[str, Any]],
    users_dir: str | Path = USERS_DIR,
) -> Path:
    """Persist up to `STEP3_SENTENCE_BUFFER_MAX` unseen generated sentences for `lang`."""
    lc = _lang_bucket_key(lang)
    store = profile.setdefault("step3_generated_buffer", {})
    if not isinstance(store, dict):
        store = {}
        profile["step3_generated_buffer"] = store
    store[lc] = [dict(x) for x in buffer_items[: int(STEP3_SENTENCE_BUFFER_MAX)]]
    return save_user_profile(profile, users_dir=users_dir)


def enqueue_generated_sentence(
    username: str,
    lang: str,
    sentence_item: dict[str, Any],
    users_dir: str | Path = USERS_DIR,
) -> int:
    """Thread-safely append a generated sentence to user's unseen buffer (capped at 10)."""
    uname = sanitize_username(username)
    lc = _lang_bucket_key(lang)
    with _user_lock(uname):
        prof = load_user_profile(uname, users_dir=users_dir)
        buf = get_step3_generated_buffer(prof, lc)
        if len(buf) >= int(STEP3_SENTENCE_BUFFER_MAX):
            return len(buf)
        buf.append(dict(sentence_item))
        save_step3_generated_buffer(prof, lc, buf[: int(STEP3_SENTENCE_BUFFER_MAX)], users_dir=users_dir)
        return min(len(buf), int(STEP3_SENTENCE_BUFFER_MAX))


def pop_next_generated_sentence(
    username: str,
    lang: str,
    users_dir: str | Path = USERS_DIR,
) -> dict[str, Any] | None:
    """Thread-safely pop and return the oldest pre-generated sentence from user's buffer."""
    uname = sanitize_username(username)
    lc = _lang_bucket_key(lang)
    with _user_lock(uname):
        prof = load_user_profile(uname, users_dir=users_dir)
        buf = get_step3_generated_buffer(prof, lc)
        if not buf:
            return None
        nxt = buf.pop(0)
        save_step3_generated_buffer(prof, lc, buf, users_dir=users_dir)
        return nxt


def _apply_penalty_to_sentence_words(
    profile: dict[str, Any],
    lang: str,
    sentence_words: list[str],
    granted_words: set[str],
    users_dir: str | Path = USERS_DIR,
) -> None:
    """Apply `seen + 1, correct + 0` once per unique non-granted word in the sentence."""
    seen_in_this_action: set[str] = set()
    for raw_w in sentence_words:
        nw = normalize_word(raw_w)
        if not nw or nw in granted_words or nw in seen_in_this_action:
            continue
        seen_in_this_action.add(nw)
        record_user_match_result(
            profile=profile,
            lang=lang,
            word=nw,
            lemma=nw,
            is_correct=False,
            users_dir=users_dir,
            first_encounter_seen=5,
        )


def apply_gap_result(
    profile: dict[str, Any],
    lang: str,
    item: dict[str, Any],
    is_gap_correct: bool,
    granted_words: set[str] | None = None,
    users_dir: str | Path = USERS_DIR,
) -> dict[str, Any]:
    """Update vocabulary stats for gap step."""
    lc = _lang_bucket_key(lang)
    granted = {normalize_word(w) for w in (granted_words or set()) if normalize_word(w)}
    target_w = normalize_word(str(item.get("target_word") or ""))
    target_lem = normalize_word(str(item.get("target_lemma") or target_w)) or target_w

    if is_gap_correct:
        if target_w and target_w not in granted:
            record_user_match_result(
                profile=profile,
                lang=lc,
                word=target_w,
                lemma=target_lem,
                is_correct=True,
                users_dir=users_dir,
                first_encounter_seen=5,
            )
    else:
        sent_words = list(item.get("sentence_words") or [])
        if not sent_words:
            sent_words = tokenize_text(str(item.get("completed_sentence") or ""))
        if target_w and target_w not in sent_words:
            sent_words.append(target_w)
        _apply_penalty_to_sentence_words(profile, lc, sent_words, granted, users_dir=users_dir)

    return profile


def apply_translation_result(
    profile: dict[str, Any],
    lang: str,
    item: dict[str, Any],
    is_translation_correct: bool,
    gap_was_correct: bool,
    granted_words: set[str] | None = None,
    users_dir: str | Path = USERS_DIR,
) -> dict[str, Any]:
    """Finalize sentence outcome after translation step."""
    lc = _lang_bucket_key(lang)
    granted = {normalize_word(w) for w in (granted_words or set()) if normalize_word(w)}

    if not is_translation_correct:
        sent_words = list(item.get("sentence_words") or [])
        if not sent_words:
            sent_words = tokenize_text(str(item.get("completed_sentence") or ""))
        _apply_penalty_to_sentence_words(profile, lc, sent_words, granted, users_dir=users_dir)

    overall_correct = bool(gap_was_correct and is_translation_correct)
    mistakes = get_step3_mistakes(profile, lc)
    item_id = str(item.get("id") or "")
    comp_sent = str(item.get("completed_sentence") or "").strip().lower()

    def _matches(m: dict[str, Any]) -> bool:
        if item_id and str(m.get("id") or "") == item_id:
            return True
        if comp_sent and str(m.get("completed_sentence") or "").strip().lower() == comp_sent:
            return True
        return False

    if overall_correct:
        filtered = [m for m in mistakes if not _matches(m)]
        if len(filtered) != len(mistakes):
            save_step3_mistakes(profile, lc, filtered, users_dir=users_dir)
    else:
        record = dict(item)
        record["is_mistake_review"] = True
        record["last_missed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        filtered = [m for m in mistakes if not _matches(m)]
        filtered.append(record)
        save_step3_mistakes(profile, lc, filtered, users_dir=users_dir)

    return profile


# =============================================================================
# 5. FLAGGED SENTENCES ARCHIVE (DATA_DIR / flagged_sentences_<lang>.json)
# =============================================================================

def save_flagged_sentence(
    username: str,
    lang: str,
    item: dict[str, Any],
    user_gap_choice: str,
    step_where_flagged: str,
    user_translation_choice: str = "",
    data_dir: str | Path = DATA_DIR,
) -> Path:
    """Persist a flagged Step 3 sentence with full metadata to `DATA_DIR / flagged_sentences_<lang>.json`."""
    lc = _lang_bucket_key(lang)
    uname = sanitize_username(username) or "anonymous"
    out_path = Path(data_dir) / f"flagged_sentences_{lc}.json"

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "username": uname,
        "language": lc,
        "sentence_with_gap": str(item.get("sentence_with_gap") or ""),
        "completed_sentence": str(item.get("completed_sentence") or ""),
        "target_word": str(item.get("target_word") or ""),
        "target_lemma": str(item.get("target_lemma") or ""),
        "user_gap_choice": str(user_gap_choice or ""),
        "correct_gap_choice": str(item.get("correct_gap_form") or item.get("target_word") or ""),
        "translation_en": str(item.get("translation_en") or ""),
        "user_translation_choice": str(user_translation_choice or ""),
        "context_words": list(item.get("context_words") or []),
        "step_where_flagged": str(step_where_flagged or ""),
    }

    lock_key = f"__flagged_sentence_{lc}__"
    with _enriched_lock(lock_key):
        payload: dict[str, Any] = {"language": lc, "flagged_sentences": []}
        if out_path.exists():
            try:
                raw = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("flagged_sentences"), list):
                    payload = raw
            except Exception:
                pass
        payload["flagged_sentences"].append(entry)
        _atomic_write_json(payload, out_path)

    return out_path
