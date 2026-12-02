"""Backend helpers for Page 2 (/setup):
1. User account creation & salted PBKDF2 authentication (`user_<username>.json`),
2. Lexical category normalization (`SETUP_WORD_CATEGORIES`),
3. Shared lexical & error-flagging store (`enriched_words_<lang>.json`),
4. Book (`*_words_by_chapter.json`) loading & per-chapter user mastery analytics,
5. Two-stage Ollama enrichment (Stage 1 original language -> Stage 2 English),
6. Batch builder & seen/correct mastery tracker for the radial word-matching game.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config import (
    DEFAULT_SOURCE_LANGUAGE,
    LANGUAGE_CONFIGS,
    OLLAMA_BASE_URL,
    OLLAMA_STAGE1_ORIGINAL_CONFIG,
    OLLAMA_STAGE2_ENGLISH_CONFIG,
    OLLAMA_TIMEOUT_SECONDS,
    OUTPUT_DIR,
    SETUP_BATCH_SIZE,
    SETUP_PERC_OLD_WORDS,
    SETUP_WORD_CATEGORIES,
    USERS_DIR,
)
from loading_functions import normalize_word

MIN_BATCH_SIZE: int = 8


# =============================================================================
# 1. CATEGORY NORMALIZATION & JSON EXTRACTION HELPERS
# =============================================================================

def normalize_setup_category(raw_category: Any) -> str:
    """Normalize arbitrary model/user category strings into one of SETUP_WORD_CATEGORIES."""
    s = re.sub(r"[\s\-]+", "_", str(raw_category or "").strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")

    if s in SETUP_WORD_CATEGORIES:
        return s

    alias_map: dict[str, str] = {
        "verbs": "verb",
        "v": "verb",
        "adverbs": "adverb",
        "adv": "adverb",
        "nouns": "noun",
        "n": "noun",
        "substantive": "noun",
        "adjectives": "adjective",
        "adj": "adjective",
        "pronouns": "pronoun",
        "pron": "pronoun",
        "names": "name",
        "proper_noun": "name",
        "proper_name": "name",
        "nonword": "non_word",
        "non_words": "non_word",
        "nonwords": "non_word",
        "unknown": "non_word",
        "other": "non_word",
    }
    return alias_map.get(s, "noun")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM output, tolerating markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from Ollama.")

    # Strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text

    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from Ollama.")
    return parsed


# =============================================================================
# 2. USER ACCOUNTS & PASSWORD HASHING (USERS_DIR / user_<username>.json)
# =============================================================================

def sanitize_username(raw_username: str) -> str:
    """Normalize username to safe lowercase alphanumeric/underscore characters."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", (raw_username or "").strip().lower()).strip("_")
    return cleaned


def _hash_password(password: str, salt_hex: str) -> str:
    """Derive a salted SHA-256 hex digest using PBKDF2-HMAC."""
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        iterations=120_000,
    )
    return dk.hex()


def user_file_path(username: str, users_dir: str | Path = USERS_DIR) -> Path:
    """Return the path to `user_<username>.json` inside `users_dir`."""
    safe_user = sanitize_username(username)
    if not safe_user:
        raise ValueError("Username cannot be empty.")
    return Path(users_dir) / f"user_{safe_user}.json"


def list_existing_users(users_dir: str | Path = USERS_DIR) -> list[str]:
    """Return sorted usernames for all `user_*.json` files in `users_dir`."""
    folder = Path(users_dir)
    if not folder.exists() or not folder.is_dir():
        return []
    usernames: list[str] = []
    for p in sorted(folder.glob("user_*.json")):
        stem = p.stem
        if stem.startswith("user_") and len(stem) > 5:
            usernames.append(stem[5:])
    return usernames


def load_user_profile(username: str, users_dir: str | Path = USERS_DIR) -> dict[str, Any]:
    """Load and normalize `user_<username>.json`."""
    path = user_file_path(username, users_dir=users_dir)
    if not path.exists():
        raise FileNotFoundError(f"User profile not found: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid user profile format in {path.name}")
    data.setdefault("username", sanitize_username(username))
    data.setdefault("password_hash", "")
    data.setdefault("salt", "")
    if not isinstance(data.get("languages"), dict):
        data["languages"] = {}
    return data


def save_user_profile(profile: dict[str, Any], users_dir: str | Path = USERS_DIR) -> Path:
    """Persist `user_<username>.json` atomically-cleanly."""
    uname = sanitize_username(str(profile.get("username") or ""))
    if not uname:
        raise ValueError("Profile missing valid username.")
    folder = Path(users_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"user_{uname}.json"
    profile["username"] = uname
    profile.setdefault("languages", {})
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def create_user_account(
    username: str,
    password: str,
    users_dir: str | Path = USERS_DIR,
) -> tuple[dict[str, Any], Path]:
    """Create a new user account with a random salt and PBKDF2-HMAC-SHA256 hash."""
    uname = sanitize_username(username)
    if not uname or len(uname) < 2:
        raise ValueError("Username must be at least 2 alphanumeric characters.")
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")

    path = user_file_path(uname, users_dir=users_dir)
    if path.exists():
        raise FileExistsError(f"User '{uname}' already exists.")

    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt_hex)
    profile: dict[str, Any] = {
        "username": uname,
        "password_hash": pw_hash,
        "salt": salt_hex,
        "languages": {},
    }
    saved = save_user_profile(profile, users_dir=users_dir)
    return profile, saved


def authenticate_user(
    username: str,
    password: str,
    users_dir: str | Path = USERS_DIR,
) -> dict[str, Any]:
    """Verify a user's password against `user_<username>.json` and return the profile."""
    profile = load_user_profile(username, users_dir=users_dir)
    salt_hex = str(profile.get("salt") or "")
    expected_hash = str(profile.get("password_hash") or "")
    if not salt_hex or not expected_hash:
        raise ValueError("User account is missing password credentials.")

    actual_hash = _hash_password(password or "", salt_hex)
    if not hmac.compare_digest(actual_hash, expected_hash):
        raise PermissionError("Incorrect password.")
    return profile


def get_user_word_stats(
    profile: dict[str, Any],
    lang: str,
    word: str,
) -> dict[str, int] | None:
    """Return `{"seen": int, "correct": int}` for `word` under `lang`, or None if never seen."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    norm_w = normalize_word(word)
    langs = profile.get("languages") or {}
    lang_tree = langs.get(lang_code) or {}

    for _lemma, forms in lang_tree.items():
        if not isinstance(forms, dict):
            continue
        if norm_w in forms and isinstance(forms[norm_w], dict):
            entry = forms[norm_w]
            seen = int(entry.get("seen") or 0)
            correct = int(entry.get("correct") or 0)
            if seen > 0:
                return {"seen": seen, "correct": correct}
    return None


def record_user_match_result(
    profile: dict[str, Any],
    lang: str,
    word: str,
    lemma: str,
    is_correct: bool,
    users_dir: str | Path = USERS_DIR,
) -> tuple[dict[str, int], Path]:
    """Update user vocabulary stats using the initial seen=5 rule and save immediately.

    - First encounter (seen == 0): sets seen = 5, and correct = 1 (if right) or 0 (if wrong).
    - Subsequent encounters (seen > 0): increments seen by +1, and correct by +1 if right (+0 if wrong).
    """
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    norm_w = normalize_word(word) or str(word).strip().lower()
    norm_lemma = normalize_word(lemma) or norm_w

    langs = profile.setdefault("languages", {})
    lang_tree = langs.setdefault(lang_code, {})

    # Locate existing entry across lemmas if already tracked under another lemma
    found_lemma: str | None = None
    existing_stats: dict[str, int] | None = None
    for lem, forms in lang_tree.items():
        if isinstance(forms, dict) and norm_w in forms and isinstance(forms[norm_w], dict):
            found_lemma = lem
            existing_stats = forms[norm_w]
            break

    target_lemma = found_lemma or norm_lemma
    lemma_bucket = lang_tree.setdefault(target_lemma, {})
    prev_seen = int((existing_stats or {}).get("seen") or 0)
    prev_correct = int((existing_stats or {}).get("correct") or 0)

    if prev_seen <= 0:
        new_seen = 5
        new_correct = 1 if is_correct else 0
    else:
        new_seen = prev_seen + 1
        new_correct = prev_correct + (1 if is_correct else 0)

    updated_stat = {"seen": new_seen, "correct": new_correct}
    lemma_bucket[norm_w] = updated_stat
    saved_path = save_user_profile(profile, users_dir=users_dir)
    return updated_stat, saved_path


# =============================================================================
# 3. SHARED LEXICAL & FLAGGED WORDS STORE (OUTPUT_DIR / enriched_words_<lang>.json)
# =============================================================================

def enriched_words_file_path(
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    """Return path to `enriched_words_<lang>.json`."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    return Path(output_dir) / f"enriched_words_{lang_code}.json"


def load_enriched_words(
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Load `enriched_words_<lang>.json`, initializing default structure if absent."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    path = enriched_words_file_path(lang_code, output_dir=output_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("source_language", lang_code)
                if not isinstance(data.get("words"), dict):
                    data["words"] = {}
                return data
        except Exception:
            pass
    return {
        "source_language": lang_code,
        "words": {},
    }


def save_enriched_words(
    store: dict[str, Any],
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    """Save `enriched_words_<lang>.json` to `output_dir`."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"enriched_words_{lang_code}.json"
    store["source_language"] = lang_code
    store.setdefault("words", {})
    path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _normalize_variations(raw_variations: Any) -> list[dict[str, str]]:
    """Normalize variations list into `[{\"form\": ..., \"notes\": ...}]`."""
    out: list[dict[str, str]] = []
    if isinstance(raw_variations, list):
        for item in raw_variations:
            if isinstance(item, dict):
                form = str(item.get("form") or item.get("variant") or item.get("word") or "").strip()
                notes = str(item.get("notes") or item.get("note") or item.get("detail") or "").strip()
                if form or notes:
                    out.append({"form": form, "notes": notes})
            elif isinstance(item, str) and item.strip():
                out.append({"form": item.strip(), "notes": ""})
    return out


def _normalize_translations_en(raw_translations: Any, fallback_word: str) -> list[str]:
    """Normalize English translations into a non-empty list of concise strings."""
    result: list[str] = []
    if isinstance(raw_translations, list):
        for t in raw_translations:
            s = str(t or "").strip()
            if s and s.lower() not in {x.lower() for x in result}:
                result.append(s)
    elif isinstance(raw_translations, str):
        for part in re.split(r"[,;/|]+", raw_translations):
            s = part.strip()
            if s and s.lower() not in {x.lower() for x in result}:
                result.append(s)
    if not result:
        result.append(f"[{fallback_word}]")
    return result[:6]


def upsert_enriched_word_entry(
    store: dict[str, Any],
    word: str,
    entry_fields: dict[str, Any],
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> tuple[dict[str, Any], Path]:
    """Insert or update a word record in `enriched_words_<lang>.json` and save incrementally."""
    norm_w = normalize_word(word) or str(word).strip().lower()
    words_map = store.setdefault("words", {})
    existing = words_map.get(norm_w) if isinstance(words_map.get(norm_w), dict) else {}

    merged: dict[str, Any] = {
        "lemma": normalize_word(entry_fields.get("lemma") or existing.get("lemma") or norm_w) or norm_w,
        "category": normalize_setup_category(
            entry_fields.get("category") or existing.get("category") or "noun"
        ),
        "variations": (
            _normalize_variations(entry_fields["variations"])
            if "variations" in entry_fields
            else _normalize_variations(existing.get("variations"))
        ),
        "explanation_original": str(
            entry_fields.get("explanation_original")
            if entry_fields.get("explanation_original") is not None
            else existing.get("explanation_original") or ""
        ).strip(),
        "translations_en": (
            _normalize_translations_en(entry_fields["translations_en"], norm_w)
            if "translations_en" in entry_fields
            else _normalize_translations_en(existing.get("translations_en"), norm_w)
        ),
        "explanation_en": str(
            entry_fields.get("explanation_en")
            if entry_fields.get("explanation_en") is not None
            else existing.get("explanation_en") or ""
        ).strip(),
        "flagged": bool(entry_fields.get("flagged", existing.get("flagged", False))),
        "flag_reports": list(existing.get("flag_reports") or []),
    }
    if isinstance(entry_fields.get("flag_reports"), list):
        merged["flag_reports"] = list(entry_fields["flag_reports"])

    words_map[norm_w] = merged
    saved_path = save_enriched_words(store, lang=lang, output_dir=output_dir)
    return merged, saved_path


def flag_word_in_enriched_store(
    store: dict[str, Any],
    word: str,
    lang: str,
    reported_by: str,
    chapter: str = "",
    note: str = "",
    output_dir: str | Path = OUTPUT_DIR,
) -> tuple[dict[str, Any], Path]:
    """Mark a word as flagged in `enriched_words_<lang>.json` and append an operator report."""
    norm_w = normalize_word(word) or str(word).strip().lower()
    words_map = store.setdefault("words", {})
    existing = dict(words_map.get(norm_w) or {})

    reports = list(existing.get("flag_reports") or [])
    reports.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reported_by": reported_by or "anonymous",
            "chapter": chapter,
            "note": note or "Flagged via Report Previous Word button in radial trainer.",
        }
    )

    existing.setdefault("lemma", norm_w)
    existing.setdefault("category", "noun")
    existing.setdefault("variations", [])
    existing.setdefault("explanation_original", "")
    existing.setdefault("translations_en", [f"[{norm_w}]"])
    existing.setdefault("explanation_en", "")
    existing["flagged"] = True
    existing["flag_reports"] = reports

    words_map[norm_w] = existing
    saved_path = save_enriched_words(store, lang=lang, output_dir=output_dir)
    return existing, saved_path


# =============================================================================
# 4. BOOK (WORDS_BY_CHAPTER.JSON) & CHAPTER MASTERY ANALYTICS
# =============================================================================

def list_words_by_chapter_files(output_dir: str | Path = OUTPUT_DIR) -> list[Path]:
    """Return available `*_words_by_chapter.json` files in `output_dir`."""
    folder = Path(output_dir)
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(folder.glob("*_words_by_chapter.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_words_by_chapter_file(json_path: str | Path) -> dict[str, dict[str, int]]:
    """Load and normalize `{chapter: {word: frequency}}` from a JSON file."""
    p = Path(json_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Book word index not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("words_by_chapter.json must contain a top-level chapter dictionary.")

    normalized: dict[str, dict[str, int]] = {}
    for chap_name, words_obj in raw.items():
        if not isinstance(words_obj, dict):
            continue
        chap_words: dict[str, int] = {}
        for w, freq in words_obj.items():
            nw = normalize_word(str(w))
            if nw:
                chap_words[nw] = max(1, int(freq or 1))
        normalized[str(chap_name)] = chap_words
    return normalized


def compute_chapter_mastery_summary(
    words_by_chapter: dict[str, dict[str, int]],
    user_profile: dict[str, Any] | None,
    lang: str,
) -> list[dict[str, Any]]:
    """Compute per-chapter word counts, seen counts, and average mastery (correct / seen)."""
    summaries: list[dict[str, Any]] = []
    for chap_name, chap_words in words_by_chapter.items():
        total_words = len(chap_words)
        seen_words = 0
        mastery_ratios: list[float] = []

        for w in chap_words:
            stats = (
                get_user_word_stats(user_profile, lang=lang, word=w)
                if user_profile is not None
                else None
            )
            if stats and stats["seen"] > 0:
                seen_words += 1
                ratio = max(0.0, min(1.0, stats["correct"] / stats["seen"]))
                mastery_ratios.append(ratio)

        avg_mastery = (sum(mastery_ratios) / len(mastery_ratios)) if mastery_ratios else 0.0
        summaries.append(
            {
                "chapter": chap_name,
                "total_words": total_words,
                "seen_words": seen_words,
                "unseen_words": max(0, total_words - seen_words),
                "avg_mastery": avg_mastery,
                "avg_mastery_pct": round(avg_mastery * 100.0, 1),
            }
        )
    return summaries


# =============================================================================
# 5. TWO-STAGE OLLAMA ENRICHMENT (STAGE 1 ORIGINAL -> STAGE 2 ENGLISH)
# =============================================================================

def _call_ollama_json(
    prompt: str,
    step_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Invoke Ollama `/api/generate` and parse a JSON dict response."""
    url = f"{base_url.rstrip('/')}/api/generate"
    model = str(step_config.get("model") or OLLAMA_STAGE1_ORIGINAL_CONFIG["model"])
    system_prompt = str(step_config.get("system_prompt") or "")
    options = dict(step_config.get("options") or {})

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": options,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if "think" in step_config:
        payload["think"] = bool(step_config["think"])

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wrapper = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Ollama request failed ({base_url}): {exc}") from exc

    raw_response = str(wrapper.get("response") or "").strip()
    return _extract_json_object(raw_response)


def enrich_word_two_stage(
    word: str,
    lang: str,
    stage1_config: dict[str, Any] | None = None,
    stage2_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
) -> dict[str, Any]:
    """Run Stage 1 (original language analysis) followed by Stage 2 (English translations & explanation)."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    lang_label = LANGUAGE_CONFIGS.get(lang_code, {}).get("label", lang_code)
    norm_w = normalize_word(word) or str(word).strip().lower()

    s1_cfg = {**OLLAMA_STAGE1_ORIGINAL_CONFIG, **(stage1_config or {})}
    if stage1_config and stage1_config.get("options"):
        s1_cfg["options"] = {**OLLAMA_STAGE1_ORIGINAL_CONFIG["options"], **stage1_config["options"]}

    s2_cfg = {**OLLAMA_STAGE2_ENGLISH_CONFIG, **(stage2_config or {})}
    if stage2_config and stage2_config.get("options"):
        s2_cfg["options"] = {**OLLAMA_STAGE2_ENGLISH_CONFIG["options"], **stage2_config["options"]}

    categories_str = ", ".join(SETUP_WORD_CATEGORIES)
    stage1_prompt = f"""Analyze the word "{norm_w}" in {lang_label} ({lang_code}).
Write your explanation and notes strictly in {lang_label}.

Return ONLY a JSON object with these exact keys:
- "category": one of [{categories_str}]
- "lemma": base/dictionary lemma in {lang_label}
- "variations": list of objects {{"form": "...", "notes": "..."}} showing inflections/variants and usage notes
- "explanation_original": clear explanation in {lang_label} covering core meaning, grammatical usage, and any edge-case uses or non-word/OCR notes.

JSON:"""

    s1_data = _call_ollama_json(stage1_prompt, step_config=s1_cfg, base_url=base_url)
    category = normalize_setup_category(s1_data.get("category"))
    lemma = normalize_word(str(s1_data.get("lemma") or norm_w)) or norm_w
    variations = _normalize_variations(s1_data.get("variations"))
    explanation_original = str(s1_data.get("explanation_original") or "").strip()

    stage2_prompt = f"""Given the source word "{norm_w}" in {lang_label} ({lang_code}) and its linguistic analysis:
- Lemma: {lemma}
- Category: {category}
- Variations: {json.dumps(variations, ensure_ascii=False)}
- Original explanation: {explanation_original}

Provide concise English translation options (suitable for matching choices) and a clear English learner explanation.
Return ONLY a JSON object with these exact keys:
- "translations_en": list of 1 to 5 concise English translation strings
- "explanation_en": clear explanation in English of meaning, nuance, and usage

JSON:"""

    s2_data = _call_ollama_json(stage2_prompt, step_config=s2_cfg, base_url=base_url)
    translations_en = _normalize_translations_en(s2_data.get("translations_en"), norm_w)
    explanation_en = str(s2_data.get("explanation_en") or "").strip()

    return {
        "lemma": lemma,
        "category": category,
        "variations": variations,
        "explanation_original": explanation_original,
        "translations_en": translations_en,
        "explanation_en": explanation_en,
        "flagged": False,
        "flag_reports": [],
    }


def enrich_words_incrementally(
    words_with_freq: list[tuple[str, int]],
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
    stage1_config: dict[str, Any] | None = None,
    stage2_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], int, bool]:
    """Enrich unenriched words sorted by descending frequency, saving after EVERY word."""
    store = load_enriched_words(lang, output_dir=output_dir)
    existing_words: dict[str, Any] = store.setdefault("words", {})

    # Prioritize highest frequency first; skip words already enriched
    sorted_candidates = sorted(words_with_freq, key=lambda pair: (-int(pair[1]), pair[0]))
    pending: list[tuple[str, int]] = []
    seen_norm: set[str] = set()
    for w, freq in sorted_candidates:
        nw = normalize_word(w)
        if not nw or nw in seen_norm:
            continue
        seen_norm.add(nw)
        if nw not in existing_words:
            pending.append((nw, int(freq)))

    total = len(pending)
    enriched_count = 0
    stopped = False
    t0 = time.perf_counter()

    for idx, (word, freq) in enumerate(pending, start=1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            break

        entry = enrich_word_two_stage(
            word=word,
            lang=lang,
            stage1_config=stage1_config,
            stage2_config=stage2_config,
            base_url=base_url,
        )
        _, saved_path = upsert_enriched_word_entry(
            store=store,
            word=word,
            entry_fields=entry,
            lang=lang,
            output_dir=output_dir,
        )
        enriched_count += 1

        if progress_callback is not None:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            speed = enriched_count / elapsed
            eta = ((total - enriched_count) / speed) if speed > 0 else None
            progress_callback(
                {
                    "word": word,
                    "freq": freq,
                    "done": enriched_count,
                    "total": max(total, 1),
                    "speed": speed,
                    "eta": eta,
                    "saved_file": saved_path.name,
                    "stopped": False,
                }
            )

    return store, enriched_count, stopped


# =============================================================================
# 6. BATCH CONSTRUCTION & RADIAL MATCHING GAME HELPERS
# =============================================================================

def clamp_batch_size(batch_size: int | float) -> int:
    """Validate and clamp batch size to at least MIN_BATCH_SIZE (8)."""
    try:
        val = int(round(float(batch_size)))
    except (TypeError, ValueError):
        val = SETUP_BATCH_SIZE
    return max(MIN_BATCH_SIZE, val)


def clamp_perc_old_words(perc_old_words: int | float) -> float:
    """Clamp percentage of old words into [0.0, 100.0]."""
    try:
        val = float(perc_old_words)
    except (TypeError, ValueError):
        val = SETUP_PERC_OLD_WORDS
    return max(0.0, min(100.0, val))


def build_training_batch(
    candidate_words: dict[str, int],
    user_profile: dict[str, Any] | None,
    enriched_store: dict[str, Any] | None,
    lang: str,
    batch_size: int = SETUP_BATCH_SIZE,
    perc_old_words: float = SETUP_PERC_OLD_WORDS,
) -> list[dict[str, Any]]:
    """Build a batch of >= 8 words mixing poorly-known old words and high-frequency new words."""
    target_size = clamp_batch_size(batch_size)
    old_pct = clamp_perc_old_words(perc_old_words)
    enriched_words = (enriched_store or {}).get("words") or {}

    old_items: list[tuple[float, int, str]] = []  # (mastery_ratio, -freq, word)
    new_items: list[tuple[int, str]] = []          # (-freq, word)

    for raw_w, raw_freq in candidate_words.items():
        nw = normalize_word(raw_w)
        if not nw:
            continue
        freq = max(1, int(raw_freq or 1))
        stats = (
            get_user_word_stats(user_profile, lang=lang, word=nw)
            if user_profile is not None
            else None
        )
        if stats and stats["seen"] > 0:
            ratio = max(0.0, min(1.0, stats["correct"] / stats["seen"]))
            old_items.append((ratio, -freq, nw))
        else:
            new_items.append((-freq, nw))

    # Old words ranked lowest mastery first, then highest frequency
    old_items.sort(key=lambda t: (t[0], t[1], t[2]))
    # New words ranked highest frequency first
    new_items.sort(key=lambda t: (t[0], t[1]))

    desired_old = int(round(target_size * (old_pct / 100.0)))
    desired_old = min(desired_old, len(old_items), target_size)

    selected_words: list[str] = []
    for _, _, w in old_items[:desired_old]:
        if w not in selected_words:
            selected_words.append(w)

    for _, w in new_items:
        if len(selected_words) >= target_size:
            break
        if w not in selected_words:
            selected_words.append(w)

    # Backfill from remaining old words if new words ran short
    if len(selected_words) < target_size:
        for _, _, w in old_items[desired_old:]:
            if len(selected_words) >= target_size:
                break
            if w not in selected_words:
                selected_words.append(w)

    batch: list[dict[str, Any]] = []
    for w in selected_words:
        info = enriched_words.get(w) if isinstance(enriched_words.get(w), dict) else {}
        translations = _normalize_translations_en(info.get("translations_en"), w)
        batch.append(
            {
                "word": w,
                "freq": int(candidate_words.get(w) or 1),
                "lemma": normalize_word(info.get("lemma") or w) or w,
                "category": normalize_setup_category(info.get("category") or "noun"),
                "primary_translation": translations[0],
                "translations_en": translations,
                "explanation_en": str(info.get("explanation_en") or ""),
                "explanation_original": str(info.get("explanation_original") or ""),
                "flagged": bool(info.get("flagged", False)),
            }
        )

    return batch


def build_radial_options(
    current_item: dict[str, Any],
    batch: list[dict[str, Any]],
    pool_words: dict[str, int] | None = None,
    enriched_store: dict[str, Any] | None = None,
    rng_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Return 8 radial options (1 correct + 7 distractors) for `current_item`."""
    rng = secrets.SystemRandom() if rng_seed is None else __import__("random").Random(rng_seed)
    correct_text = str(current_item.get("primary_translation") or f"[{current_item['word']}]").strip()
    target_word = str(current_item.get("word") or "")

    distractors: list[str] = []
    seen_labels: set[str] = {correct_text.lower()}

    # 1. Pull distractors from other words in the active batch
    other_batch = [it for it in batch if str(it.get("word") or "") != target_word]
    rng.shuffle(other_batch)
    for it in other_batch:
        cand = str(it.get("primary_translation") or "").strip()
        if cand and cand.lower() not in seen_labels:
            seen_labels.add(cand.lower())
            distractors.append(cand)
        if len(distractors) >= 7:
            break

    # 2. If needed, pull from enriched store / candidate pool
    if len(distractors) < 7 and enriched_store and isinstance(enriched_store.get("words"), dict):
        ew_items = list(enriched_store["words"].items())
        rng.shuffle(ew_items)
        for w, info in ew_items:
            if w == target_word or not isinstance(info, dict):
                continue
            tr_list = _normalize_translations_en(info.get("translations_en"), w)
            cand = tr_list[0].strip()
            if cand and cand.lower() not in seen_labels:
                seen_labels.add(cand.lower())
                distractors.append(cand)
            if len(distractors) >= 7:
                break

    # 3. Fallback synthetic distractors so there are always 8 options
    idx = 1
    while len(distractors) < 7:
        fallback = f"option {idx} ({pool_words and list(pool_words.keys())[0] or 'alt'})"
        if fallback.lower() not in seen_labels:
            seen_labels.add(fallback.lower())
            distractors.append(fallback)
        idx += 1

    options: list[dict[str, Any]] = [
        {"label": correct_text, "is_correct": True}
    ] + [{"label": d, "is_correct": False} for d in distractors[:7]]
    rng.shuffle(options)
    return options