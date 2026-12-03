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
import os
import tempfile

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
    WORD_CATEGORIES,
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

    if s in WORD_CATEGORIES:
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
    """Persist `user_<username>.json` atomically under a per-user lock.

    Uses `_atomic_write_json` (temp in same dir → fsync → os.replace) so a
    process kill or power loss can never leave the file truncated. Concurrent
    Setup-game and Step-3-practice writes serialise on `_user_lock`, so neither
    stream clobbers the other.
    """
    uname = sanitize_username(str(profile.get("username") or ""))
    if not uname:
        raise ValueError("Profile missing valid username.")
    folder = Path(users_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"user_{uname}.json"
    profile["username"] = uname
    profile.setdefault("languages", {})
    with _user_lock(uname):
        _atomic_write_json(profile, path)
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
    *,
    first_encounter_seen: int = 5,
) -> tuple[dict[str, int], Path]:
    """Update user vocabulary stats using the seen=5 rule (default) and save immediately.

    - First encounter (seen == 0): sets seen = `first_encounter_seen` (default 5),
      and correct = 1 (if right) or 0 (if wrong).
    - Subsequent encounters (seen > 0): seen += 1, correct += 1 if right.

    Step 3 practice passes `first_encounter_seen=1` so each practice sentence
    contributes a clean (+1 seen) baseline.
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
        new_seen = int(first_encounter_seen)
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
#    - Per-language RLock serialises read/modify/write sequences
#    - Every write is atomic (temp → fsync → os.replace) — file is never partial
#    - upsert/flag re-read from disk under lock, so concurrent writes don't clobber
# =============================================================================

_ENRICHED_LOCKS: dict[str, threading.RLock] = {}
_ENRICHED_LOCKS_GUARD = threading.Lock()

def _enriched_lock(lang_code: str) -> threading.RLock:
    with _ENRICHED_LOCKS_GUARD:
        if lang_code not in _ENRICHED_LOCKS:
            _ENRICHED_LOCKS[lang_code] = threading.RLock()
        return _ENRICHED_LOCKS[lang_code]


# ---------------------------------------------------------------------------
# Per-user write locks — parallel to the per-language enriched-file locks.
# Any function that mutates `user_<username>.json` (Setup game, Step 3
# practice, mistake archive) serialises here so concurrent saves cannot
# interleave and clobber each other.
# ---------------------------------------------------------------------------
_USER_LOCKS: dict[str, threading.RLock] = {}
_USER_LOCKS_GUARD = threading.Lock()


def _user_lock(username: str) -> threading.RLock:
    key = sanitize_username(username)
    with _USER_LOCKS_GUARD:
        if key not in _USER_LOCKS:
            _USER_LOCKS[key] = threading.RLock()
        return _USER_LOCKS[key]


def _atomic_write_json(data: dict[str, Any], path: Path) -> None:
    """Write JSON atomically: temp in same dir → fsync → os.replace().

    The file at `path` is always either the old or the new content — never
    truncated or half-written. Safe under process kill / power loss.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _read_enriched_file(lang_code: str, output_dir: str | Path) -> dict[str, Any]:
    """Read enriched file. If corrupt, rename to `.corrupt.<ts>.json` and start fresh."""
    path = Path(output_dir) / f"enriched_words_{lang_code}.json"
    if not path.exists():
        return {"source_language": lang_code, "words": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Top-level is not a dict")
        data.setdefault("source_language", lang_code)
        if not isinstance(data.get("words"), dict):
            data["words"] = {}
        return data
    except Exception:
        try:
            backup = path.with_name(
                f"{path.stem}.corrupt.{int(time.time())}{path.suffix}"
            )
            path.rename(backup)
        except Exception:
            pass
        return {"source_language": lang_code, "words": {}}


def enriched_words_file_path(lang: str, output_dir: str | Path = OUTPUT_DIR) -> Path:
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    return Path(output_dir) / f"enriched_words_{lang_code}.json"


def load_enriched_words(lang: str, output_dir: str | Path = OUTPUT_DIR) -> dict[str, Any]:
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    with _enriched_lock(lang_code):
        return _read_enriched_file(lang_code, output_dir)


def save_enriched_words(
    store: dict[str, Any], lang: str, output_dir: str | Path = OUTPUT_DIR
) -> Path:
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    store["source_language"] = lang_code
    store.setdefault("words", {})
    path = Path(output_dir) / f"enriched_words_{lang_code}.json"
    with _enriched_lock(lang_code):
        _atomic_write_json(store, path)
    return path


def _normalize_variations(raw_variations: Any) -> list[dict[str, str]]:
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
    """Insert/update one word on disk atomically, under lock.

    Re-reads the file from disk first so concurrent flag operations or other
    writes are preserved. Syncs the caller's `store` in-place on success.
    """
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    norm_w = normalize_word(word) or str(word).strip().lower()
    path = Path(output_dir) / f"enriched_words_{lang_code}.json"

    with _enriched_lock(lang_code):
        disk_store = _read_enriched_file(lang_code, output_dir)
        words_map = disk_store.setdefault("words", {})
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
        _atomic_write_json(disk_store, path)

        # Sync the caller's in-memory store so it reflects disk truth
        store.clear()
        store.update(disk_store)

    return merged, path


def flag_word_in_enriched_store(
    store: dict[str, Any],
    word: str,
    lang: str,
    reported_by: str,
    chapter: str = "",
    note: str = "",
    output_dir: str | Path = OUTPUT_DIR,
) -> tuple[dict[str, Any], Path]:
    """Flag a word on disk atomically, under lock. Preserves concurrent enrichment."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    norm_w = normalize_word(word) or str(word).strip().lower()
    path = Path(output_dir) / f"enriched_words_{lang_code}.json"

    with _enriched_lock(lang_code):
        disk_store = _read_enriched_file(lang_code, output_dir)
        words_map = disk_store.setdefault("words", {})
        existing = dict(words_map.get(norm_w) or {})

        reports = list(existing.get("flag_reports") or [])
        reports.append({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reported_by": reported_by or "anonymous",
            "chapter": chapter,
            "note": note or "Flagged via Report button in the matching game.",
        })

        existing.setdefault("lemma", norm_w)
        existing.setdefault("category", "noun")
        existing.setdefault("variations", [])
        existing.setdefault("explanation_original", "")
        existing.setdefault("translations_en", [f"[{norm_w}]"])
        existing.setdefault("explanation_en", "")
        existing["flagged"] = True
        existing["flag_reports"] = reports

        words_map[norm_w] = existing
        _atomic_write_json(disk_store, path)

        store.clear()
        store.update(disk_store)

    return existing, path


# =============================================================================
# 3b. FLAGGED WORDS & MANUAL CORRECTIONS (fine-tuning data)
# =============================================================================

def replace_enriched_word_entry(
    word: str,
    entry: dict[str, Any],
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    """Atomically replace one word's entry in enriched_words_<lang>.json."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    norm_w = normalize_word(word) or str(word).strip().lower()
    path = Path(output_dir) / f"enriched_words_{lang_code}.json"
    with _enriched_lock(lang_code):
        disk_store = _read_enriched_file(lang_code, output_dir)
        disk_store.setdefault("words", {})[norm_w] = entry
        _atomic_write_json(disk_store, path)
    return path


def list_flagged_words(
    lang: str,
    output_dir: str | Path = OUTPUT_DIR,
) -> dict[str, dict[str, Any]]:
    """Return `{word: entry}` for all entries whose `flagged` flag is true."""
    store = load_enriched_words(lang, output_dir=output_dir)
    return {
        w: e
        for w, e in (store.get("words") or {}).items()
        if isinstance(e, dict) and e.get("flagged")
    }


def append_manual_correction(
    correction: dict[str, Any],
    output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    """Append one correction record to manual_corrections.json atomically."""
    path = Path(output_dir) / "manual_corrections.json"
    # Use a dedicated lock name so corrections never interleave with enrichment writes
    with _enriched_lock("__corrections__"):
        data: dict[str, Any] = {"corrections": []}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("corrections"), list):
                    data = raw
            except Exception:
                pass
        data["corrections"].append(correction)
        _atomic_write_json(data, path)
    return path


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

    return _extract_json_object(str(wrapper.get("response") or ""))


# =============================================================================
# 6. BATCH & RADIAL HELPERS (previously truncated)
# =============================================================================

def clamp_batch_size(value: Any) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = SETUP_BATCH_SIZE
    return max(MIN_BATCH_SIZE, min(v, 100))


def clamp_perc_old_words(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = SETUP_PERC_OLD_WORDS
    return max(0.0, min(v, 100.0))


def _build_training_item(
    word: str,
    freq: int,
    enriched_map: dict[str, Any],
    is_old: bool,
    mastery: float,
) -> dict[str, Any]:
    nw = normalize_word(word)
    entry = enriched_map.get(nw) or {}
    translations = entry.get("translations_en") or [f"[{nw}]"]
    primary = str(translations[0]) if translations else f"[{nw}]"
    return {
        "word": word,
        "lemma": entry.get("lemma") or nw,
        "category": normalize_setup_category(entry.get("category") or "noun"),
        "translations_en": [str(t) for t in translations],
        "primary_translation": primary,
        "explanation_en": str(entry.get("explanation_en") or ""),
        "explanation_original": str(entry.get("explanation_original") or ""),
        "frequency": int(freq),
        "is_old": bool(is_old),
        "mastery": float(mastery),
        "flagged": bool(entry.get("flagged", False)),
    }


def build_training_batch(
    candidates: dict[str, int],
    user_profile: dict[str, Any] | None,
    enriched_store: dict[str, Any],
    lang: str,
    batch_size: int,
    perc_old_words: float,
) -> list[dict[str, Any]]:
    """Build a mixed batch: `perc_old_words`% old (seen, low mastery first) + new (freq first)."""
    import random

    size = clamp_batch_size(batch_size)
    perc = clamp_perc_old_words(perc_old_words) / 100.0
    enriched_map = enriched_store.get("words") or {}

    old: list[tuple[str, int, float]] = []
    new: list[tuple[str, int]] = []
    for w, freq in candidates.items():
        stats = get_user_word_stats(user_profile, lang=lang, word=w) if user_profile else None
        if stats and stats["seen"] > 0:
            ratio = stats["correct"] / max(stats["seen"], 1)
            old.append((w, int(freq), ratio))
        else:
            new.append((w, int(freq)))

    old.sort(key=lambda t: (t[2], -t[1]))     # low mastery first
    new.sort(key=lambda t: -t[1])              # high freq first

    want_old = min(int(round(size * perc)), len(old))
    want_new = min(size - want_old, len(new))
    # Backfill from whichever pool has extra
    if want_old + want_new < size:
        want_old = min(len(old), want_old + (size - want_old - want_new))
        want_new = min(len(new), size - want_old)

    items = [_build_training_item(w, f, enriched_map, True, m) for w, f, m in old[:want_old]]
    items += [_build_training_item(w, f, enriched_map, False, 0.0) for w, f in new[:want_new]]
    random.shuffle(items)
    return items


def build_radial_options(
    current_item: dict[str, Any],
    batch: list[dict[str, Any]],
    pool_words: dict[str, int],
    enriched_store: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return 8 shuffled options: 1 correct translation + 7 distractors (same-category preferred)."""
    import random

    correct_label = str(current_item.get("primary_translation") or "")
    current_word = normalize_word(str(current_item.get("word") or ""))
    current_cat = normalize_setup_category(current_item.get("category") or "noun")
    enriched_map = enriched_store.get("words") or {}

    same_cat: list[str] = []
    other_cat: list[str] = []
    seen = {correct_label.lower()}
    for w in pool_words:
        nw = normalize_word(w)
        if not nw or nw == current_word:
            continue
        entry = enriched_map.get(nw) or {}
        translations = entry.get("translations_en") or []
        if not translations:
            continue
        label = str(translations[0]).strip()
        if not label or label.lower() in seen:
            continue
        seen.add(label.lower())
        cat = normalize_setup_category(entry.get("category") or "noun")
        (same_cat if cat == current_cat else other_cat).append(label)

    random.shuffle(same_cat)
    random.shuffle(other_cat)
    distractors: list[str] = []
    for pool in (same_cat, other_cat):
        for label in pool:
            if len(distractors) >= 7:
                break
            if label not in distractors:
                distractors.append(label)

    fill_idx = 1
    while len(distractors) < 7:
        distractors.append(f"(option {fill_idx})")
        fill_idx += 1

    options = [{"label": correct_label, "is_correct": True}]
    options += [{"label": lbl, "is_correct": False} for lbl in distractors[:7]]
    random.shuffle(options)
    return options


# =============================================================================
# 7. TWO-STAGE ENRICHMENT RUNNER (previously truncated)
# =============================================================================

def enrich_words_incrementally(
    candidates: list[tuple[str, int]],
    lang: str,
    output_dir: str | Path,
    stage1_config: dict[str, Any],
    stage2_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], int, bool]:
    """Enrich unenriched words via Stage 1 (original) -> Stage 2 (English), saving after each."""
    lang_code = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    store = load_enriched_words(lang_code, output_dir=output_dir)
    words_map = store.setdefault("words", {})
    lang_label = LANGUAGE_CONFIGS.get(lang_code, {}).get("label", lang_code)

    todo: list[tuple[str, int]] = []
    for w, freq in candidates:
        nw = normalize_word(w)
        if not nw:
            continue
        existing = words_map.get(nw) or {}
        if existing.get("explanation_en") and existing.get("explanation_original"):
            continue
        todo.append((nw, int(freq)))
    todo.sort(key=lambda t: -t[1])

    total = len(todo)
    enriched = 0
    was_stopped = False

    for i, (w, _freq) in enumerate(todo, start=1):
        if stop_event is not None and stop_event.is_set():
            was_stopped = True
            break
        try:
            s1 = _call_ollama_json(
                f"""Language: {lang_label}
Word: "{w}"
Return JSON with keys: category (verb|adverb|noun|adjective|pronoun|name|non_word),
lemma (dictionary form), variations (list of {{form, notes}}), explanation_original (concise, in {lang_label}).""",
                stage1_config,
                base_url=base_url,
            )
            s2 = _call_ollama_json(
                f"""Word: "{w}"
Original-language analysis: {json.dumps(s1, ensure_ascii=False)}
Return JSON with keys: translations_en (list of 1-4 concise English translations),
explanation_en (clear learner-friendly English explanation).""",
                stage2_config,
                base_url=base_url,
            )
            _, saved_path = upsert_enriched_word_entry(
                store,
                w,
                {
                    "lemma": s1.get("lemma") or w,
                    "category": s1.get("category") or "noun",
                    "variations": s1.get("variations") or [],
                    "explanation_original": s1.get("explanation_original") or "",
                    "translations_en": s2.get("translations_en") or [],
                    "explanation_en": s2.get("explanation_en") or "",
                },
                lang_code,
                output_dir=output_dir,
            )
            enriched += 1
            if progress_callback:
                progress_callback(
                    {"done": i, "total": total, "word": w, "saved_file": saved_path.name}
                )
        except Exception as exc:
            if progress_callback:
                progress_callback(
                    {"done": i, "total": total, "word": w, "saved_file": f"ERROR: {exc}"}
                )
    return store, enriched, was_stopped