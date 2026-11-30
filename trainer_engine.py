"""Backend engine for user progress, word selection, and Ollama enrichment/sentence generation."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from extractor import normalize_word

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "granite4.2:3b"

# Core training categories shown by default; any extra non-filtered categories in JSON are also supported.
PRIMARY_POS_CATEGORIES: tuple[str, ...] = ("nouns", "verbs", "adjectives", "adverbs")


# =============================================================================
# 1. USER AUTHENTICATION & COMBINED PROGRESS JSON (users/<username>_progress.json)
# =============================================================================

def sanitize_username(username: str) -> str:
    """Normalize username into a safe filesystem stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", username.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Username must contain at least one letter or number.")
    return cleaned


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), digest.hex()


def get_user_progress_path(users_dir: str | Path, username: str) -> Path:
    """Return path to users/<username>_progress.json."""
    safe_name = sanitize_username(username)
    return Path(users_dir) / f"{safe_name}_progress.json"


def authenticate_or_create_user(
    users_dir: str | Path,
    username: str,
    password: str,
    create_if_missing: bool = True,
) -> tuple[Path, dict[str, Any], bool]:
    """Load an existing user JSON (verifying password) or create a new user JSON.

    Returns (user_file_path, user_data, was_created).
    """
    users_path = Path(users_dir)
    users_path.mkdir(parents=True, exist_ok=True)
    file_path = get_user_progress_path(users_path, username)

    if file_path.exists():
        with file_path.open("r", encoding="utf-8") as f:
            user_data = json.load(f)

        auth = user_data.get("auth", {})
        salt_hex = str(auth.get("salt", ""))
        expected_hash = str(auth.get("password_hash", ""))
        if not salt_hex or not expected_hash:
            raise ValueError("Corrupted user file: missing password credentials.")

        _, candidate_hash = _hash_password(password, salt_hex=salt_hex)
        if not hmac.compare_digest(candidate_hash, expected_hash):
            raise PermissionError("Incorrect password for this username.")

        # Ensure expected tracking sections exist.
        user_data.setdefault("surface_words", {})
        user_data.setdefault("lemmas", {})
        return file_path, user_data, False

    if not create_if_missing:
        raise FileNotFoundError(f"User '{username}' does not exist.")

    salt_hex, password_hash = _hash_password(password)
    user_data = {
        "username": sanitize_username(username),
        "auth": {
            "salt": salt_hex,
            "password_hash": password_hash,
        },
        "surface_words": {},
        "lemmas": {},
    }
    save_json_file(user_data, file_path)
    return file_path, user_data, True


def save_json_file(payload: Any, output_path: str | Path) -> Path:
    """Write formatted UTF-8 JSON to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


def record_word_exercise_result(
    user_data: dict[str, Any],
    surface_word: str,
    lemma: str | None,
    solved_correctly: bool,
) -> dict[str, Any]:
    """Increment encounters (and successes if solved_correctly) for both surface word and lemma."""
    for bucket_name, raw_term in (("surface_words", surface_word), ("lemmas", lemma or "")):
        term = normalize_word(raw_term)
        if not term:
            continue
        bucket = user_data.setdefault(bucket_name, {})
        entry = bucket.setdefault(term, {"encounters": 0, "successes": 0})
        entry["encounters"] = int(entry.get("encounters", 0)) + 1
        if solved_correctly:
            entry["successes"] = int(entry.get("successes", 0)) + 1
    return user_data


def get_known_words(
    user_data: dict[str, Any],
    min_encounters: int = 1,
    min_success_rate: float = 0.5,
    limit: int = 40,
) -> list[str]:
    """Return surface words the user has already practiced and knows reasonably well."""
    surface = user_data.get("surface_words", {})
    scored: list[tuple[float, int, str]] = []

    for word, stats in surface.items():
        if not isinstance(stats, dict):
            continue
        enc = int(stats.get("encounters", 0))
        succ = int(stats.get("successes", 0))
        if enc < min_encounters:
            continue
        rate = succ / enc if enc > 0 else 0.0
        if rate >= min_success_rate:
            scored.append((rate, enc, word))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [w for _, _, w in scored[:limit]]


# =============================================================================
# 2. CHAPTER JSON HELPERS & WORD SELECTION CRITERIA
# =============================================================================

REQUIRED_ENRICHED_KEYS: tuple[str, ...] = (
    "frequency",
    "tranlation(s)",
    "lemma",
    "variants",
    "explanation",
    "edge_cases",
    "semantic_keywords",
    "sentences",
    "sentences_en",
)


def extract_word_count(entry_value: Any) -> int:
    """Extract book occurrence count from an int, enriched dict, or legacy list."""
    if isinstance(entry_value, int):
        return entry_value
    if isinstance(entry_value, dict) and isinstance(entry_value.get("frequency"), int):
        return entry_value["frequency"]
    if isinstance(entry_value, list) and entry_value and isinstance(entry_value[0], int):
        return entry_value[0]
    return 0


def is_word_already_enriched(entry_value: Any) -> bool:
    """Return True if the word entry already has the enriched dictionary keys."""
    if isinstance(entry_value, dict):
        return all(k in entry_value for k in REQUIRED_ENRICHED_KEYS)
    return isinstance(entry_value, list) and len(entry_value) >= 9


def get_chapter_category_counts(
    chapter_data: dict[str, Any],
    chapter_name: str,
) -> dict[str, int]:
    """Return {category: available_word_count} for a selected chapter."""
    chap = chapter_data.get(chapter_name, {})
    if not isinstance(chap, dict):
        return {}
    return {
        cat: len(words_map)
        for cat, words_map in chap.items()
        if isinstance(words_map, dict)
    }


def _word_selection_sort_key(
    word: str,
    book_count: int,
    user_data: dict[str, Any],
) -> tuple[int, int, float, str]:
    """Priority ranking:
    1. Unseen first (encounters == 0 -> rank 0, seen -> rank 1)
    2. Highest book frequency (-book_count)
    3. Lowest success rate (successes / encounters ascending)
    4. Alphabetical tie-breaker
    """
    surface_stats = user_data.get("surface_words", {}).get(normalize_word(word), {})
    encounters = int(surface_stats.get("encounters", 0)) if isinstance(surface_stats, dict) else 0
    successes = int(surface_stats.get("successes", 0)) if isinstance(surface_stats, dict) else 0

    unseen_rank = 0 if encounters == 0 else 1
    success_rate = (successes / encounters) if encounters > 0 else 0.0
    return (unseen_rank, -book_count, success_rate, word)


def select_training_words(
    chapter_data: dict[str, Any],
    chapter_name: str,
    category_quotas: dict[str, int],
    user_data: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Select top words per category according to user quotas and priority criteria.

    Returns {category: [{"word": str, "count": int, "encounters": int, "success_rate": float}, ...]}.
    """
    chap = chapter_data.get(chapter_name, {})
    if not isinstance(chap, dict):
        raise ValueError(f"Chapter '{chapter_name}' not found in JSON.")

    selected_by_cat: dict[str, list[dict[str, Any]]] = {}
    surface_map = user_data.get("surface_words", {})

    for category, requested_qty in category_quotas.items():
        qty = max(0, int(requested_qty))
        words_map = chap.get(category, {})
        if qty == 0 or not isinstance(words_map, dict) or not words_map:
            continue

        # Clamp requested quantity to available words in this category.
        effective_qty = min(qty, len(words_map))

        candidates: list[tuple[str, int]] = [
            (word, extract_word_count(val)) for word, val in words_map.items()
        ]
        candidates.sort(
            key=lambda pair: _word_selection_sort_key(pair[0], pair[1], user_data)
        )

        chosen_items: list[dict[str, Any]] = []
        for word, book_count in candidates[:effective_qty]:
            stats = surface_map.get(normalize_word(word), {})
            enc = int(stats.get("encounters", 0)) if isinstance(stats, dict) else 0
            succ = int(stats.get("successes", 0)) if isinstance(stats, dict) else 0
            chosen_items.append(
                {
                    "word": word,
                    "count": book_count,
                    "encounters": enc,
                    "successes": succ,
                    "success_rate": round((succ / enc) * 100, 1) if enc > 0 else None,
                }
            )
        selected_by_cat[category] = chosen_items

    return selected_by_cat


# =============================================================================
# 3. LOCAL OLLAMA CLIENT (LEMMA DETAILS & BILINGUAL SENTENCES)
# =============================================================================

def check_ollama_connection(base_url: str = DEFAULT_OLLAMA_URL) -> list[str]:
    """Return list of locally installed Ollama model names, or raise ConnectionError."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception as exc:
        raise ConnectionError(f"Could not reach Ollama at {base_url}: {exc}") from exc


def _ollama_generate_json(
    prompt: str,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 120,
) -> dict[str, Any]:
    """Call Ollama /api/generate with JSON output format enabled and parse the JSON response."""
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.3,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wrapper = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Ollama request failed ({base_url}): {exc}") from exc

    raw_response = wrapper.get("response", "").strip()
    if not raw_response:
        raise ValueError("Ollama returned an empty response.")

    return json.loads(raw_response)


def _as_str_list(val: Any) -> list[str]:
    """Coerce model output field into a clean list of non-empty strings."""
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def generate_word_enrichment_and_sentences(
    word: str,
    category: str,
    sentences_per_word: int,
    session_words: list[str],
    known_words: list[str],
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> dict[str, Any]:
    """Ask Ollama for linguistic details + `sentences_per_word` Spanish/English sentence pairs."""
    peer_session = [w for w in session_words if w != word][:15]
    sample_known = known_words[:20]

    prompt = f"""You are a Spanish lexicographer and language tutor.
Analyze the Spanish word "{word}" (grammatical category: "{category}").

Return ONLY a valid JSON object with these exact keys:
- "translations": array of concise English translations (e.g. ["to walk", "to stroll"])
- "lemma": canonical dictionary base form in lowercase Spanish (infinitive for verbs, masculine singular for nouns/adjectives)
- "variants": array of common inflected forms in Spanish (e.g. conjugations, gender/plural forms)
- "explanation": concise explanation in English of meaning, register, and usage
- "edge_cases": concise note on irregular forms, false friends, prepositions, or tricky idioms (or "None" if standard)
- "semantic_keywords": array of 3-5 thematic/semantic tags in English (e.g. ["movement", "travel", "past action"])
- "sentences": array of exactly {sentences_per_word} natural Spanish sentences using "{word}" (or an inflected form of its lemma). Where natural, also weave in 1-2 words from these session words {peer_session} or known words {sample_known}.
- "sentences_en": array of exactly {sentences_per_word} accurate English translations corresponding 1-to-1 with "sentences".

Strict rules:
- "sentences" and "sentences_en" MUST both have length {sentences_per_word}.
- Do not include markdown or extra keys outside the JSON object.
"""
    raw = _ollama_generate_json(prompt=prompt, model=model, base_url=base_url)

    lemma = normalize_word(str(raw.get("lemma") or word)) or normalize_word(word)
    translations = _as_str_list(raw.get("translations"))
    variants = _as_str_list(raw.get("variants"))
    explanation = str(raw.get("explanation") or "").strip()
    edge_cases = str(raw.get("edge_cases") or "").strip()
    semantic_keywords = _as_str_list(raw.get("semantic_keywords"))
    sentences = _as_str_list(raw.get("sentences"))[:sentences_per_word]
    sentences_en = _as_str_list(raw.get("sentences_en"))[:sentences_per_word]

    return {
        "translations": translations,
        "lemma": lemma,
        "variants": variants,
        "explanation": explanation,
        "edge_cases": edge_cases,
        "semantic_keywords": semantic_keywords,
        "sentences": sentences,
        "sentences_en": sentences_en,
    }


def enrich_chapter_selected_words(
    chapter_data: dict[str, Any],
    chapter_name: str,
    selected_by_cat: dict[str, list[dict[str, Any]]],
    sentences_per_word: int,
    user_data: dict[str, Any],
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    force_regenerate: bool = False,
    progress_callback: Callable[[int, int, float, float | None, str], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Populate selected words in `chapter_data` with labeled dictionary entries:
    {
      "frequency": int,
      "tranlation(s)": list[str],
      "lemma": str,
      "variants": list[str],
      "explanation": str,
      "edge_cases": str,
      "semantic_keywords": list[str],
      "sentences": list[str],
      "sentences_en": list[str]
    }

    Returns (updated_chapter_data, session_items_list).
    """
    tasks: list[tuple[str, dict[str, Any]]] = [
        (cat, item)
        for cat, items in selected_by_cat.items()
        for item in items
    ]
    total = len(tasks)
    session_words = [item["word"] for _, item in tasks]
    known_words = get_known_words(user_data)

    chap_dict = chapter_data.setdefault(chapter_name, {})
    session_items: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for idx, (category, item) in enumerate(tasks, start=1):
        word = item["word"]
        cat_dict = chap_dict.setdefault(category, {})
        existing_val = cat_dict.get(word)
        book_count = extract_word_count(existing_val) or int(item.get("count", 1))

        # Reuse cached enrichment if already in dict format with enough sentences.
        if (
            not force_regenerate
            and isinstance(existing_val, dict)
            and is_word_already_enriched(existing_val)
            and len(existing_val.get("sentences", [])) >= sentences_per_word
        ):
            enriched_entry = dict(existing_val)
            enriched_entry["frequency"] = book_count
            enriched_entry["sentences"] = list(enriched_entry["sentences"])[:sentences_per_word]
            enriched_entry["sentences_en"] = list(enriched_entry["sentences_en"])[:sentences_per_word]
        else:
            details = generate_word_enrichment_and_sentences(
                word=word,
                category=category,
                sentences_per_word=sentences_per_word,
                session_words=session_words,
                known_words=known_words,
                model=model,
                base_url=base_url,
            )
            enriched_entry = {
                "frequency": book_count,
                "tranlation(s)": details["translations"],
                "lemma": details["lemma"],
                "variants": details["variants"],
                "explanation": details["explanation"],
                "edge_cases": details["edge_cases"],
                "semantic_keywords": details["semantic_keywords"],
                "sentences": details["sentences"],
                "sentences_en": details["sentences_en"],
            }
            cat_dict[word] = enriched_entry

        session_items.append(
            {
                "chapter": chapter_name,
                "category": category,
                "word": word,
                **enriched_entry,
            }
        )

        if progress_callback is not None:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            speed = idx / elapsed
            remaining = max(total - idx, 0)
            eta = (remaining / speed) if speed > 0 else None
            progress_callback(idx, total, speed, eta, word)

    if progress_callback is not None and total == 0:
        progress_callback(1, 1, 1.0, 0.0, "")

    return chapter_data, session_items