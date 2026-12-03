"""Central configuration for paths, server settings, line splitting, categories, and Ollama models."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import re

# =============================================================================
# DIRECTORY & FILE PATHS
# =============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

UPLOAD_DIR: Path = DATA_DIR / "uploads"        # Uploaded source documents
TXT_DIR: Path = DATA_DIR / "texts"            # Page .txt, split-lines .txt, before/after diff .txt, LLM .txt
OUTPUT_DIR: Path = DATA_DIR / "jsons"         # Chapter word JSONs, checkpoints, and grounded JSONs
STOP_WORDS_DIR: Path = DATA_DIR / "granted"   # Granted word JSON files (e.g. granted_es.json)
USERS_DIR: Path = DATA_DIR / "users"          # Per-user vocabulary progress files
WORKSPACES_DIR: Path = DATA_DIR / "workspaces"   # Per-user isolated workspace root

# Metadata key stored in JSON outputs so downstream tools know the source language.
JSON_SOURCE_LANGUAGE_KEY: str = "source_language"

# =============================================================================
# SHARED PER-LANGUAGE DATA FOLDER HELPERS (e.g., data/spanish/)
# =============================================================================

def language_folder_name(lang: str) -> str:
    """Convert a language code like 'es' into a clean folder name like 'spanish'."""
    lc = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    label = str((LANGUAGE_CONFIGS.get(lc) or {}).get("label") or lc)
    # Strip parenthetical native script, e.g., "Spanish (Español)" -> "spanish"
    base_name = re.sub(r"\([^)]*\)", "", label).strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", base_name).strip("_")
    return slug or lc


def shared_language_data_dir(
    lang: str,
    data_dir: str | Path = DATA_DIR,
    create: bool = False,
) -> Path:
    """Return `DATA_DIR / <language_folder>` (e.g., `data/spanish`)."""
    folder = Path(data_dir) / language_folder_name(lang)
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def shared_enriched_words_file(
    lang: str,
    data_dir: str | Path = DATA_DIR,
    legacy_output_dir: str | Path = OUTPUT_DIR,
    create_dir: bool = False,
) -> Path:
    """Resolve `data/<language>/enriched_words.json` (with fallback to `enriched_words_<lang>.json`
    and legacy `OUTPUT_DIR` locations so existing files remain readable).
    """
    lc = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    lang_dir = shared_language_data_dir(lc, data_dir=data_dir, create=create_dir)

    candidates = [
        lang_dir / "enriched_words.json",
        lang_dir / f"enriched_words_{lc}.json",
        Path(legacy_output_dir) / lc / f"enriched_words_{lc}.json",
        Path(legacy_output_dir) / f"enriched_words_{lc}.json",
        Path(data_dir) / f"enriched_words_{lc}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path

    # Default target path for new writes: data/<language>/enriched_words.json
    return lang_dir / "enriched_words.json"


def shared_granted_words_file(
    lang: str,
    data_dir: str | Path = DATA_DIR,
    legacy_granted_dir: str | Path = STOP_WORDS_DIR,
) -> Path | None:
    """Locate `granted_<lang>.json` inside `data/<language>/` (with fallback to legacy folders)."""
    lc = (lang or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    lang_dir = shared_language_data_dir(lc, data_dir=data_dir, create=False)
    names = (f"granted_{lc}.json", f"{lc}_granted.json", "granted.json")

    search_folders = [
        lang_dir,
        Path(legacy_granted_dir) / lc,
        Path(legacy_granted_dir),
    ]
    for folder in search_folders:
        if not folder.exists() or not folder.is_dir():
            continue
        for fname in names:
            candidate = folder / fname
            if candidate.is_file():
                return candidate
    return None

# =============================================================================
# 2. SERVER & PHONE/DESKTOP SETTINGS
# =============================================================================
APP_TITLE: str = "Word Indexer & Grounder"
HOST: str = "8.5.15.2"  # LAN IP for phone access (change to your local LAN IP)
PORT: int = 1998
STORAGE_SECRET: str = "change-this-local-secret-in-production"

# =============================================================================
# 3. PIPELINE DEFAULTS & ALLOWED CATEGORIES
# =============================================================================
DEFAULT_SOURCE_LANGUAGE: str = "es"
DEFAULT_USE_SAFE_OCR: bool = True
DEFAULT_MAX_LINE_CHARS: int = 200  # Split long sentence lines near a middle comma

# Allowed categories for simultaneous word categorization & grounding (Page 1).
# Normalized 7 lexical categories for Page 2 enrichment & user vocabulary records.
WORD_CATEGORIES: tuple[str, ...] = (
    "adjectives",
    "nouns",
    "pronouns",
    "verbs",
    "adverbs",
    "names",
    "non_word",
)

# Page 2 batching & spaced-practice defaults.
SETUP_BATCH_SIZE: int = 16       # Clamped to >= 8 so an 8-option radial ring always has distractors
SETUP_PERC_OLD_WORDS: float = 50.0  # 0..100 percentage of old/poorly-known words when available

LANGUAGE_CONFIGS: dict[str, dict[str, str]] = {
    "es": {"label": "Spanish (Español)"},
    "en": {"label": "English"},
    "fr": {"label": "French (Français)"},
    "de": {"label": "German (Deutsch)"},
    "it": {"label": "Italian (Italiano)"},
    "pt": {"label": "Portuguese (Português)"},
    "ja": {"label": "Japanese (日本語)"},
}

# =============================================================================
# 4. OLLAMA CONNECTION & DEDICATED STEP CONFIGURATIONS
# =============================================================================
OLLAMA_BASE_URL: str = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS: int = 180
OLLAMA_CONNECT_TIMEOUT_SECONDS: int = 10

# Dedicated model & parameters for scanning text 3 lines at a time and rewriting the middle line.
OLLAMA_TXT_SCAN_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a precise text-cleaning and formatting assistant. "
        "You receive a 3-line context window and rewrite ONLY the target middle line "
        "to fix split words, OCR/parsing artifacts, and inappropriate underscores while "
        "preserving meaning and context."
    ),
    "think": False,
    "options": {
        "temperature": 0,
        "top_p": 0.85,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "num_predict": 512,
    },
}

# Page 2 Stage 1: Original-language morphological & usage analysis.
OLLAMA_STAGE1_ORIGINAL_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are an expert lexicographer and grammarian working strictly in the word's "
        "original source language. Respond ONLY with valid JSON containing keys: "
        "category, lemma, variations, explanation_original."
    ),
    "think": True,
    "options": {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 30,
        "repeat_penalty": 1.08,
        "num_predict": 768,
    },
}

# Page 2 Stage 2: English translations & learner explanation grounded in Stage 1.
OLLAMA_STAGE2_ENGLISH_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a concise, accurate bilingual dictionary assistant producing English "
        "translations and clear learner explanations. Respond ONLY with valid JSON "
        "containing keys: translations_en, explanation_en."
    ),
    "think": False,
    "options": {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 30,
        "repeat_penalty": 1.08,
        "num_predict": 640,
    },
}

# =============================================================================
# 5. STEP 3 — SENTENCE FILL-THE-GAP PRACTICE
# =============================================================================
STEP3_MIN_KNOWN_WORDS: int = 32          # Below this, refuse to start a session
STEP3_SENTENCE_BUFFER_MAX: int = 10      # Pre-generated sentences cached per user
STEP3_ERROR_STUDY_MAX: int = 200         # Cap mistake sentence archive
STEP3_GEN_RETRIES: int = 3               # Strict attempts per sentence generation
STEP3_TRANSLATE_RETRIES: int = 3         # Attempts per translation call
STEP3_MIN_SENTENCE_WORDS: int = 6        # Strict minimum sentence length
STEP3_LENIENT_MIN_SENTENCE_WORDS: int = 3  # 4th-attempt lenient minimum
STEP3_MAX_SENTENCE_WORDS: int = 12
STEP3_KNOWN_RATIO_THRESHOLD: float = 0.7
STEP3_KNOWN_MIN_SEEN: int = 3
STEP3_TARGET_MAX_RATIO: float = 0.5      # correct/seen below this = weak
STEP3_OPTION_COUNT: int = 8              # 1 correct + 7 distractors

# Sentence generation (Step 3, call 1)
OLLAMA_STEP3_SENTENCE_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a controlled target-language sentence generator. Output STRICT JSON only. "
        "Every word you use MUST come from the provided allowed-words list OR be the "
        "target word in an inflected form. Do NOT invent extra vocabulary. "
        "Return keys: sentence, target_form, context_words."
    ),
    "think": False,
    "options": {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "num_predict": 300,
    },
}

# Sentence translation (Step 3, call 2 — one sentence + 7 wrong translations)
OLLAMA_STEP3_TRANSLATE_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a bilingual translation assistant. Given one source sentence, "
        "return STRICT JSON with keys:" 
        "translation (correct English), "
        "wrong_translations (list of exactly 7 plausible but incorrect English translations). "
        "Wrong translations must be distinct from each other and from translation."
    ),
    "think": False,
    "options": {
        "temperature": 0.6,
        "top_p": 0.9,
        "top_k": 40,
        "repeat_penalty": 1.05,
        "num_predict": 400,
    },
}