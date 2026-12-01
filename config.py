"""Central configuration for paths, server settings, chunking, categories, and Ollama models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# =============================================================================
# 1. DIRECTORY & FILE PATHS
# =============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

UPLOAD_DIR: Path = DATA_DIR / "uploads"      # Uploaded source documents
TXT_DIR: Path = DATA_DIR / "texts"          # Extracted & LLM-scanned plain text files
OUTPUT_DIR: Path = DATA_DIR / "jsons"       # Word index, chapter, and grounded JSON outputs
STOP_WORDS_DIR: Path = DATA_DIR / "granted" # Granted/structural word JSONs (e.g. granted_es.json)
USERS_DIR: Path = DATA_DIR / "users"        # Optional user/session artifacts

# Metadata key stored inside generated JSON files so downstream tools know the language.
JSON_SOURCE_LANGUAGE_KEY: str = "source_language"

# =============================================================================
# 2. SERVER & USER-TAILORED / PHONE ACCESS SETTINGS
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
DEFAULT_SAVE_TXT: bool = True

# Maximum characters per chunk fed to Ollama when scanning/correcting .txt piece by piece.
# Kept small so context windows stay tight and outputs remain reproducible.
DEFAULT_TXT_CHUNK_CHARS: int = 1800

# Allowed word categories produced during simultaneous categorization & grounding.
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

# Dedicated configuration for scanning .txt piece by piece and fixing parsing/OCR mistakes
# while preserving `=== locator ===` markers.
OLLAMA_TXT_SCAN_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a careful text-cleaning assistant fixing OCR and document-extraction "
        "parsing mistakes without rewriting prose or altering '=== locator ===' markers."
    ),
    "think": False,
    "options": {
        "temperature": 0.1,
        "top_p": 0.85,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "num_predict": 2048,
    },
}

# Dedicated configuration for simultaneous word categorization & bilingual grounding.
OLLAMA_GROUNDING_CONFIG: dict[str, Any] = {
    "model": "granite4.2:3b",
    "system_prompt": (
        "You are a precise lexicographer, morphologist, and bilingual translator. "
        "Always return strictly valid JSON matching the requested schema."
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