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
USERS_DIR: Path = DATA_DIR / "users"          # Optional per-user/session workspace files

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

# Allowed categories for simultaneous word categorization & grounding.
WORD_CATEGORIES: tuple[str, ...] = (
    "adjectives",
    "nouns",
    "verbs",
    "adverbs",
    "names",
    "other",
)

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