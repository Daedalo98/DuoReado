"""Central configuration for paths, server settings, line splitting, categories, and Ollama models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# =============================================================================
# 1. DIRECTORY & FILE PATHS
# =============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

UPLOAD_DIR: Path = DATA_DIR / "uploads"        # Uploaded source documents
TXT_DIR: Path = DATA_DIR / "texts"            # Page .txt, split-lines .txt, before/after diff .txt, LLM .txt
OUTPUT_DIR: Path = DATA_DIR / "jsons"         # Chapter word JSONs, checkpoints, and grounded JSONs
STOP_WORDS_DIR: Path = DATA_DIR / "granted"   # Granted word JSON files (e.g. granted_es.json)
USERS_DIR: Path = DATA_DIR / "users"          # Per-user vocabulary progress files

# Metadata key stored in JSON outputs so downstream tools know the source language.
JSON_SOURCE_LANGUAGE_KEY: str = "source_language"

# =============================================================================
# 2. SERVER & PHONE/DESKTOP SETTINGS
# =============================================================================
APP_TITLE: str = "Word Indexer & Grounder"
HOST: str = "0.0.0.0"
PORT: int = 8000
STORAGE_SECRET: str = "change-this-local-secret-in-production"

# =============================================================================
# 3. PIPELINE DEFAULTS & ALLOWED CATEGORIES
# =============================================================================
DEFAULT_SOURCE_LANGUAGE: str = "es"
DEFAULT_USE_SAFE_OCR: bool = True
DEFAULT_MAX_LINE_CHARS: int = 160  # Split long sentence lines near a middle comma

# Allowed categories for simultaneous word categorization & grounding (Page 1).
WORD_CATEGORIES: tuple[str, ...] = (
    "adjectives",
    "nouns",
    "verbs",
    "adverbs",
    "names",
    "other",
)

# Normalized 7 lexical categories for Page 2 enrichment & user vocabulary records.
SETUP_WORD_CATEGORIES: tuple[str, ...] = (
    "verb",
    "adverb",
    "noun",
    "adjective",
    "pronoun",
    "name",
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
OLLAMA_TIMEOUT_SECONDS: int = 120
OLLAMA_CONNECT_TIMEOUT_SECONDS: int = 5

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
        "temperature": 0.1,
        "top_p": 0.85,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "num_predict": 512,
    },
}

# Dedicated model & parameters for simultaneous word categorization & bilingual grounding.
OLLAMA_GROUNDING_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a precise lexicographer, morphologist, and bilingual translator. "
        "Always output strictly valid JSON matching the requested schema."
    ),
    "think": False,
    "options": {
        "temperature": 0.25,
        "top_p": 0.9,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "num_predict": 1024,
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
    "think": False,
    "options": {
        "temperature": 0.2,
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
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 30,
        "repeat_penalty": 1.08,
        "num_predict": 640,
    },
}


UI_COLORS: dict[str, str] = {
    "primary": "#1E293B",    # Deep slate header/primary
    "secondary": "#0F766E",  # Teal accent
    "accent": "#F59E0B",     # Warm amber for active/Setup highlight
    "positive": "#15803D",
    "negative": "#B91C1C",
    "warning": "#B45309",
    "info": "#0369A1",
}