from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Tuple

import docx
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub
import pymupdf
import regex as re_unicode

import subprocess
import sys
from functools import lru_cache

import spacy
from spellchecker import SpellChecker

# Registry mapping user-facing language codes to spaCy models & pyspellchecker support.
LANGUAGE_CONFIGS: dict[str, dict[str, str | None]] = {
    "es": {"label": "Spanish (Español)", "spacy_model": "es_core_news_sm", "spell_lang": "es"},
    "en": {"label": "English", "spacy_model": "en_core_web_sm", "spell_lang": "en"},
    "fr": {"label": "French (Français)", "spacy_model": "fr_core_news_sm", "spell_lang": "fr"},
    "de": {"label": "German (Deutsch)", "spacy_model": "de_core_news_sm", "spell_lang": "de"},
    "it": {"label": "Italian (Italiano)", "spacy_model": "it_core_news_sm", "spell_lang": "it"},
    "pt": {"label": "Portuguese (Português)", "spacy_model": "pt_core_news_sm", "spell_lang": "pt"},
    "ja": {"label": "Japanese (日本語)", "spacy_model": "ja_core_news_sm", "spell_lang": None},
}

# Matches Unicode words while keeping internal contractions (don't / it's) and hyphens (well-known).
WORD_PATTERN = re_unicode.compile(r"\p{L}+(?:['’\-]\p{L}+)*")

# Type alias: a generator yielding (locator_label, raw_text) segments from a document.
SegmentIterator = Iterator[Tuple[str, str]]
ExtractorFunc = Callable[[Path], SegmentIterator]


def normalize_word(token: str) -> str:
    """Normalize a raw word token to lowercase with standard apostrophes."""
    return token.lower().replace("’", "'").strip()


def tokenize_text(text: str) -> list[str]:
    """Extract normalized words in order of appearance from a text segment."""
    if not text:
        return []
    return [normalize_word(match) for match in WORD_PATTERN.findall(text)]


def extract_pdf_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ('page2', text), ... for each page in a PDF."""
    doc = pymupdf.open(file_path)
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            text = page.get_text("text") or ""
            yield f"page{page_index + 1}", text
    finally:
        doc.close()


def extract_docx_segments(file_path: Path) -> SegmentIterator:
    """Yield ('paragraph1', text), ... and ('table_rowN', text) for DOCX content."""
    document = docx.Document(file_path)
    block_num = 0

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            block_num += 1
            yield f"paragraph{block_num}", text

    # Include table rows so words inside tables are preserved with location labels.
    for table in document.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                block_num += 1
                yield f"table_row{block_num}", row_text


def extract_legacy_doc_segments(file_path: Path) -> SegmentIterator:
    """Best-effort extraction for legacy binary .doc files without external tools."""
    raw_bytes = file_path.read_bytes()
    text = raw_bytes.decode("latin-1", errors="ignore")
    chunks = re.findall(r"[A-Za-z0-9\s\.,;:'\"\-]{20,}", text)
    for idx, chunk in enumerate(chunks, start=1):
        cleaned = re.sub(r"\s+", " ", chunk).strip()
        if cleaned:
            yield f"segment{idx}", cleaned


def _html_to_plain_text(html_content: bytes | str) -> str:
    """Strip HTML/XML markup, scripts, and styles and return plain text."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def extract_epub_segments(file_path: Path) -> SegmentIterator:
    """Yield ('chapter1', text), ('chapter2', text), ... for EPUB document items."""
    book = epub.read_epub(str(file_path))
    chapter_num = 0

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        plain_text = _html_to_plain_text(item.get_content())
        if plain_text:
            chapter_num += 1
            yield f"chapter{chapter_num}", plain_text


def _slugify_label(title: str, max_len: int = 24) -> str:
    """Build a clean, readable suffix from a Markdown heading."""
    slug = re_unicode.sub(r"[^\p{L}\p{N}]+", "_", title.lower()).strip("_")
    return slug[:max_len].strip("_")


def extract_markdown_segments(file_path: Path) -> SegmentIterator:
    """Yield ('section1_...', text), ... split by Markdown headings."""
    content = file_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    heading_pattern = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
    sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_lines: list[str] = []
    section_count = 0

    for line in lines:
        heading_match = heading_pattern.match(line)
        if heading_match:
            if current_lines:
                section_count += 1
                suffix = f"_{_slugify_label(current_title)}" if current_title else ""
                sections.append((f"section{section_count}{suffix}", current_lines))
            current_title = heading_match.group(1).strip()
            current_lines = [current_title] if current_title else []
        else:
            current_lines.append(line)

    if current_lines:
        section_count += 1
        suffix = f"_{_slugify_label(current_title)}" if current_title else ""
        sections.append((f"section{section_count}{suffix}", current_lines))

    for label, sec_lines in sections:
        joined = "\n".join(sec_lines)
        text = _html_to_plain_text(joined) if "<" in joined else joined
        if text.strip():
            yield label, text


def extract_plain_text_segments(file_path: Path) -> SegmentIterator:
    """Yield ('paragraph1', text), ... split by blank lines for plain text files."""
    content = file_path.read_text(encoding="utf-8", errors="replace")
    paragraphs = re.split(r"\r?\n\s*\r?\n", content)
    para_num = 0
    for para in paragraphs:
        cleaned = para.strip()
        if cleaned:
            para_num += 1
            yield f"paragraph{para_num}", cleaned


def get_extractor_registry() -> dict[str, ExtractorFunc]:
    """Map supported lowercase file extensions to extractor functions."""
    return {
        ".pdf": extract_pdf_segments,
        ".docx": extract_docx_segments,
        ".doc": extract_legacy_doc_segments,
        ".epub": extract_epub_segments,
        ".md": extract_markdown_segments,
        ".markdown": extract_markdown_segments,
        ".txt": extract_plain_text_segments,
        ".text": extract_plain_text_segments,
        ".rst": extract_plain_text_segments,
    }


def supported_extensions() -> tuple[str, ...]:
    """Return all supported lowercase file extensions."""
    return tuple(get_extractor_registry().keys())


def build_word_index(segments: Iterable[Tuple[str, str]]) -> dict[str, list[str]]:
    """Build {word: [locator1, locator2, ...]} preserving every occurrence."""
    word_index: dict[str, list[str]] = {}
    for locator, text in segments:
        for word in tokenize_text(text):
            word_index.setdefault(word, []).append(locator)
    return word_index


def extract_file_to_word_index(file_path: str | Path) -> dict[str, list[str]]:
    """Extract a document file into a {word: [locations]} index."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    ext = path.suffix.lower()
    extractor = get_extractor_registry().get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {', '.join(supported_extensions())}"
        )

    return build_word_index(extractor(path))


def _collect_words_recursive(node: Any, collected: set[str]) -> None:
    """Recursively extract normalized words from nested dicts, lists, or strings."""
    if isinstance(node, dict):
        for value in node.values():
            _collect_words_recursive(value, collected)
    elif isinstance(node, (list, tuple, set)):
        for item in node:
            _collect_words_recursive(item, collected)
    elif isinstance(node, str):
        # Support both single words ("el") and multi-word phrases ("por qué") if tokenized.
        tokens = tokenize_text(node)
        if tokens:
            for tok in tokens:
                collected.add(tok)
        normalized = normalize_word(node)
        if normalized:
            collected.add(normalized)


def load_structural_words(filter_json_path: str | Path) -> set[str]:
    """Load structural/stop words from a language JSON file into a normalized set."""
    path = Path(filter_json_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Filter JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    structural_words: set[str] = set()
    _collect_words_recursive(data, structural_words)
    return structural_words


def filter_word_index(
    word_index: dict[str, list[str]],
    structural_words: Iterable[str],
) -> tuple[dict[str, list[str]], int]:
    """Remove structural words from word_index; return (filtered_index, removed_count)."""
    excluded = {normalize_word(w) for w in structural_words if normalize_word(w)}
    filtered: dict[str, list[str]] = {}
    removed_count = 0

    for word, locations in word_index.items():
        if normalize_word(word) in excluded:
            removed_count += 1
        else:
            filtered[word] = list(locations)

    return filtered, removed_count


def save_word_index_json(word_index: dict[str, list[str]], output_path: str | Path) -> Path:
    """Write a word index dictionary to disk as formatted UTF-8 JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(word_index, f, ensure_ascii=False, indent=2)
    return out


def save_prejson_text_txt(
    segments: Iterable[Tuple[str, str]],
    txt_output_path: str | Path,
) -> Path:
    """Write extracted (and optionally cleaned) pre-JSON text segments to a UTF-8 .txt file."""
    out = Path(txt_output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for locator, text in segments:
            f.write(f"=== {locator} ===\n")
            f.write((text or "").strip() + "\n\n")

    return out


def parse_edited_word_index_json(raw_json_text: str) -> dict[str, list[str]]:
    """Validate and normalize a word-index JSON into {word: [loc1, loc2, ...]}."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Top-level JSON must be a non-empty object mapping words to location lists.")

    cleaned: dict[str, list[str]] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not normalize_word(key):
            raise ValueError("Every JSON key must be a valid non-empty word string.")
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(loc, str) and loc.strip() for loc in value)
        ):
            raise ValueError(
                f"Value for word '{key}' must be a non-empty list of location strings (e.g. ['page1'])."
            )
        norm_key = normalize_word(key)
        cleaned.setdefault(norm_key, []).extend(loc.strip() for loc in value)

    return cleaned


def process_document_to_json(
    input_path: str | Path,
    output_dir: str | Path = "output_json",
    output_filename: str | None = None,
    cleanup_mode: str = "off",
    lang_code: str = "es",
    progress_callback: Callable[[int, int, float, float | None], None] | None = None,
    save_txt: bool = True,
    txt_output_dir: str | Path | None = None,
) -> tuple[Path, dict[str, list[str]]]:
    """Extract a source file (with optional text cleanup), optionally save pre-JSON .txt,
    and save {word: [locations]} JSON.
    """
    import time

    src = Path(input_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")

    ext = src.suffix.lower()
    extractor = get_extractor_registry().get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {', '.join(supported_extensions())}"
        )

    # Materialize segments once so we can write the pre-JSON .txt and report accurate progress.
    raw_segments = list(extractor(src))
    total = len(raw_segments)
    cleaned_segments: list[tuple[str, str]] = []
    word_index: dict[str, list[str]] = {}
    start_time = time.perf_counter()

    for idx, (locator, raw_text) in enumerate(raw_segments, start=1):
        cleaned_text = clean_segment_text(raw_text, mode=cleanup_mode, lang_code=lang_code)
        cleaned_segments.append((locator, cleaned_text))

        for word in tokenize_text(cleaned_text):
            word_index.setdefault(word, []).append(locator)

        if progress_callback is not None:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            speed = idx / elapsed
            remaining = max(total - idx, 0)
            eta = (remaining / speed) if speed > 0 else None
            progress_callback(idx, total, speed, eta)

    if save_txt:
        txt_dir = Path(txt_output_dir) if txt_output_dir is not None else Path(output_dir)
        txt_path = txt_dir / f"{src.stem}_prejson.txt"
        save_prejson_text_txt(cleaned_segments, txt_path)

    if progress_callback is not None and total == 0:
        progress_callback(1, 1, 1.0, 0.0)

    target_name = output_filename or f"{src.stem}_words.json"
    out_path = save_word_index_json(word_index, Path(output_dir) / target_name)
    return out_path, word_index


def _locator_sort_key(locator: str, appearance_index: int) -> tuple:
    """Sort locators naturally (e.g., page2 before page10), falling back to appearance order."""
    match = re.match(r"^([a-zA-Z_]+?)(\d+)(.*)$", locator.strip())
    if match:
        prefix, num_str, suffix = match.groups()
        return (0, prefix.lower(), int(num_str), suffix.lower(), appearance_index)
    return (1, locator.lower(), 0, "", appearance_index)


def extract_ordered_locators(word_index: dict[str, list[str]]) -> list[str]:
    """Return unique locator labels ordered naturally by sequence/number across `word_index`."""
    seen: set[str] = set()
    ordered: list[str] = []
    for locations in word_index.values():
        for loc in locations:
            if loc not in seen:
                seen.add(loc)
                ordered.append(loc)

    indexed = list(enumerate(ordered))
    indexed.sort(key=lambda pair: _locator_sort_key(pair[1], pair[0]))
    return [loc for _, loc in indexed]


def build_chapter_first_appearance_index(
    word_index: dict[str, list[str]],
    chapter_ranges: list[dict[str, str]],
    include_unassigned_as: str | None = None,
) -> dict[str, dict[str, int]]:
    """Build {chapter_name: {word: total_occurrences}} assigning each word only to its FIRST chapter.

    Supports start-only definitions ({"name": "chapter 1", "start": "page1"}) by automatically
    deriving non-overlapping, gap-free ranges up to the next chapter or end of document.
    """
    ordered_locators = extract_ordered_locators(word_index)
    locator_to_pos = {loc: idx for idx, loc in enumerate(ordered_locators)}

    has_explicit_ends = all(bool(str(r.get("end", "")).strip()) for r in chapter_ranges)
    effective_ranges = (
        chapter_ranges
        if has_explicit_ends
        else derive_chapter_ranges_from_starts(chapter_ranges, ordered_locators)
    )

    pos_to_chapter: dict[int, str] = {}
    chapter_order: list[str] = []

    for rule in effective_ranges:
        chap_name = str(rule.get("name", "")).strip()
        start_loc = str(rule.get("start", "")).strip()
        end_loc = str(rule.get("end", "")).strip()
        if not chap_name or start_loc not in locator_to_pos or end_loc not in locator_to_pos:
            continue

        start_pos = locator_to_pos[start_loc]
        end_pos = locator_to_pos[end_loc]
        if start_pos > end_pos:
            start_pos, end_pos = end_pos, start_pos

        if chap_name not in chapter_order:
            chapter_order.append(chap_name)

        for pos in range(start_pos, end_pos + 1):
            pos_to_chapter.setdefault(pos, chap_name)

    if include_unassigned_as and include_unassigned_as.strip():
        fallback_name = include_unassigned_as.strip()
        if fallback_name not in chapter_order:
            chapter_order.append(fallback_name)
        for pos in range(len(ordered_locators)):
            pos_to_chapter.setdefault(pos, fallback_name)

    chapter_index: dict[str, dict[str, int]] = {name: {} for name in chapter_order}
    claimed_words: set[str] = set()

    for pos, loc in enumerate(ordered_locators):
        chap_name = pos_to_chapter.get(pos)
        if not chap_name:
            continue

        for word, locations in word_index.items():
            if word in claimed_words:
                continue
            if loc in locations:
                claimed_words.add(word)
                chapter_index[chap_name][word] = len(locations)

    # Sort words within each chapter by frequency (descending), then alphabetically for ties.
    sorted_chapter_index: dict[str, dict[str, int]] = {
        chap_name: dict(
            sorted(words_dict.items(), key=lambda item: (-item[1], item[0]))
        )
        for chap_name, words_dict in chapter_index.items()
    }

    return sorted_chapter_index


def save_chapter_index_json(
    chapter_index: dict[str, dict[str, int]],
    output_path: str | Path,
) -> Path:
    """Write the chapter first-appearance index JSON to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(chapter_index, f, ensure_ascii=False, indent=2)
    return out

def parse_edited_json_payload(raw_json_text: str) -> dict[str, Any] | list[Any]:
    """Parse and validate JSON edited inside the reusable popup editor."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, (dict, list)):
        raise ValueError("Top-level JSON must be a JSON object ({...}) or array ([...]).")
    return parsed


def resolve_locator_input(raw_value: str | int, ordered_locators: list[str]) -> str | None:
    """Resolve a locator string (e.g. 'page12') or 1-based number (e.g. 12 / '12') to a valid locator."""
    if not ordered_locators:
        return None

    text = str(raw_value).strip().lower()
    locator_map = {loc.lower(): loc for loc in ordered_locators}

    # 1. Exact or case-insensitive locator match (e.g., "page12", "chapter3", "paragraph5").
    if text in locator_map:
        return locator_map[text]

    # 2. Numeric shortcut (e.g., "12" -> 12th locator in document order, clamped to valid range).
    if text.isdigit():
        one_based_idx = int(text)
        clamped_idx = max(0, min(len(ordered_locators) - 1, one_based_idx - 1))
        return ordered_locators[clamped_idx]

    return None


def derive_chapter_ranges_from_starts(
    chapter_starts: list[dict[str, str]],
    ordered_locators: list[str],
) -> list[dict[str, str]]:
    """Derive {name, start, end} ranges where each chapter ends at the next chapter's start
    (minus 1 locator) or at the end of the file.
    """
    if not ordered_locators or not chapter_starts:
        return []

    locator_to_pos = {loc: idx for idx, loc in enumerate(ordered_locators)}
    max_pos = len(ordered_locators) - 1

    # Keep user-chosen start positions (only clamping into valid document range).
    resolved: list[tuple[int, int, str]] = []
    for order_idx, item in enumerate(chapter_starts):
        chap_name = str(item.get("name", "")).strip() or f"chapter {order_idx + 1}"
        resolved_loc = resolve_locator_input(item.get("start", ""), ordered_locators)
        pos = locator_to_pos[resolved_loc] if resolved_loc in locator_to_pos else 0
        pos = max(0, min(max_pos, pos))
        resolved.append((pos, order_idx, chap_name))

    # Sort by start position (preserving entry order on ties).
    resolved.sort(key=lambda entry: (entry[0], entry[1]))

    ranges: list[dict[str, str]] = []
    for idx, (start_pos, _, chap_name) in enumerate(resolved):
        if idx + 1 < len(resolved):
            next_start_pos = resolved[idx + 1][0]
            # Ends just before the next chapter begins (at least at `start_pos`).
            end_pos = max(start_pos, min(max_pos, next_start_pos - 1))
        else:
            # Last chapter runs to the end of the file.
            end_pos = max_pos

        ranges.append(
            {
                "name": chap_name,
                "start": ordered_locators[start_pos],
                "end": ordered_locators[end_pos],
            }
        )

    return ranges

@lru_cache(maxsize=8)
def _get_spellchecker(lang_code: str) -> SpellChecker | None:
    """Lazily load and cache a SpellChecker for supported languages."""
    cfg = LANGUAGE_CONFIGS.get(lang_code.lower())
    spell_lang = cfg["spell_lang"] if cfg else None
    if not spell_lang:
        return None
    try:
        return SpellChecker(language=spell_lang)
    except Exception:
        return None


def clean_segment_text(
    text: str,
    mode: str = "off",
    lang_code: str = "es",
) -> str:
    """Clean extracted segment text using selectable modes ('off', 'safe_ocr', 'aggressive').

    - 'off': returns text unchanged.
    - 'safe_ocr': fixes broken line-wrap hyphens and only corrects lowercase non-dictionary words.
    - 'aggressive': also attempts correction on mixed-case tokens (excluding ALL-CAPS acronyms).
    """
    if not text or mode == "off":
        return text

    # Rejoin words split across PDF line breaks (e.g., "palab-\nra" -> "palabra").
    cleaned = re_unicode.sub(r"(\p{L}+)-\s*\r?\n\s*(\p{L}+)", r"\1\2", text)

    spell = _get_spellchecker(lang_code)
    if spell is None:
        return cleaned

    def _replace_token(match: re_unicode.Match[str]) -> str:
        token = match.group(0)
        # Skip short tokens, numbers, or ALL-CAPS acronyms.
        if len(token) <= 2 or token.isupper():
            return token
        # In 'safe_ocr' mode, skip capitalized words so character/place names stay intact.
        if mode == "safe_ocr" and token[0].isupper():
            return token

        lower_tok = normalize_word(token)
        if lower_tok in spell:
            return token

        suggestion = spell.correction(lower_tok)
        if not suggestion or suggestion == lower_tok:
            return token

        # Preserve initial capitalization if present.
        if token[0].isupper():
            return suggestion.capitalize()
        return suggestion

    return WORD_PATTERN.sub(_replace_token, cleaned)


def load_or_download_spacy_model(lang_code: str, auto_download: bool = True) -> spacy.Language:
    """Load the spaCy pipeline for `lang_code`, downloading the model if missing."""
    cfg = LANGUAGE_CONFIGS.get(lang_code.lower())
    model_name = (cfg["spacy_model"] if cfg else None) or f"{lang_code.lower()}_core_news_sm"

    if not spacy.util.is_package(model_name):
        if not auto_download:
            raise RuntimeError(f"spaCy model '{model_name}' is not installed.")
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", model_name],
            check=True,
        )

    return spacy.load(model_name)

POS_TO_CATEGORY: dict[str, str] = {
    "NOUN": "nouns",
    "VERB": "verbs",
    "AUX": "verbs",
    "ADJ": "adjectives",
    "ADV": "adverbs",
    "PRON": "pronouns",
    "DET": "determiners",
    "ADP": "prepositions",
    "CONJ": "conjunctions",
    "CCONJ": "conjunctions",
    "SCONJ": "conjunctions",
    "NUM": "numbers",
    "INTJ": "interjections",
    "PART": "particles",
}


# --- REPLACE classify_words_with_spacy in extractor.py ---
def classify_words_with_spacy(
    words: Iterable[str],
    nlp: spacy.Language,
    lang_code: str = "es",
    raw_file_path: str | Path | None = None,
    cleanup_mode: str = "off",
    progress_callback: Callable[[int, int, float, float | None], None] | None = None,
) -> dict[str, str]:
    """Classify each normalized word into a POS category, 'names', or 'non_words'.

    Uses full document context if `raw_file_path` is provided so ambiguous words
    (e.g., noun vs. verb, or capitalized names) are tagged in sentence context.
    """
    import time

    target_words = {normalize_word(w) for w in words if normalize_word(w)}
    spell = _get_spellchecker(lang_code)
    votes: dict[str, dict[str, int]] = {w: {} for w in target_words}

    def _record_doc_tokens(doc: spacy.tokens.Doc) -> None:
        person_ent_tokens = {
            tok.i for ent in doc.ents if ent.label_ in {"PER", "PERSON"} for tok in ent
        }
        for tok in doc:
            norm = normalize_word(tok.text)
            if norm not in target_words:
                continue

            # 1. Names: PERSON entities or proper nouns (PROPN).
            if tok.i in person_ent_tokens or tok.pos_ == "PROPN":
                cat = "names"
            # 2. Non-words: OOV in spaCy vocab AND unknown in spellchecker (when available).
            elif (
                tok.is_oov
                and (spell is None or norm not in spell)
                and not tok.text[0].isupper()
            ):
                cat = "non_words"
            # 3. Standard grammatical POS categories.
            else:
                cat = POS_TO_CATEGORY.get(tok.pos_, "other")

            votes[norm][cat] = votes[norm].get(cat, 0) + 1

    inputs: list[str] = []
    if raw_file_path and Path(raw_file_path).exists():
        src = Path(raw_file_path)
        extractor = get_extractor_registry().get(src.suffix.lower())
        if extractor is not None:
            inputs = [
                clean_segment_text(seg_text, mode=cleanup_mode, lang_code=lang_code)
                for _, seg_text in extractor(src)
                if seg_text.strip()
            ]

    # Include any target words not matched in document segments as fallback items.
    matched_so_far: set[str] = set()
    total_items = len(inputs)
    start_time = time.perf_counter()

    if inputs:
        for idx, doc in enumerate(nlp.pipe(inputs, batch_size=32), start=1):
            _record_doc_tokens(doc)
            for word, counts in votes.items():
                if counts:
                    matched_so_far.add(word)

            if progress_callback is not None:
                elapsed = max(time.perf_counter() - start_time, 1e-6)
                speed = idx / elapsed
                remaining = max(total_items - idx, 0)
                eta = (remaining / speed) if speed > 0 else None
                progress_callback(idx, total_items, speed, eta)

    unclassified = [w for w in target_words if w not in matched_so_far and not votes.get(w)]
    if unclassified:
        unclass_start = time.perf_counter()
        unclass_total = len(unclassified)
        for idx, doc in enumerate(nlp.pipe(unclassified, batch_size=64), start=1):
            _record_doc_tokens(doc)
            if progress_callback is not None and not inputs:
                elapsed = max(time.perf_counter() - unclass_start, 1e-6)
                speed = idx / elapsed
                remaining = max(unclass_total - idx, 0)
                eta = (remaining / speed) if speed > 0 else None
                progress_callback(idx, unclass_total, speed, eta)

    if progress_callback is not None and total_items == 0 and not unclassified:
        progress_callback(1, 1, 1.0, 0.0)

    result: dict[str, str] = {}
    for word, counts in votes.items():
        if not counts:
            result[word] = "non_words"
        else:
            result[word] = max(counts.items(), key=lambda kv: kv[1])[0]
    return result


# --- REPLACE build_categorized_chapter_index in extractor.py ---
def build_categorized_chapter_index(
    word_index: dict[str, list[str]],
    chapter_ranges: list[dict[str, str]],
    lang_code: str = "es",
    raw_file_path: str | Path | None = None,
    cleanup_mode: str = "off",
    auto_download_model: bool = True,
    progress_callback: Callable[[int, int, float, float | None], None] | None = None,
) -> dict[str, dict[str, dict[str, int]]]:
    """Build {chapter: {category: {normalized_word: total_book_occurrences}}} for first-appearance words."""
    flat_chapters = build_chapter_first_appearance_index(
        word_index=word_index,
        chapter_ranges=chapter_ranges,
    )
    all_new_words = [
        word for words_dict in flat_chapters.values() for word in words_dict.keys()
    ]

    nlp = load_or_download_spacy_model(lang_code, auto_download=auto_download_model)
    word_categories = classify_words_with_spacy(
        words=all_new_words,
        nlp=nlp,
        lang_code=lang_code,
        raw_file_path=raw_file_path,
        cleanup_mode=cleanup_mode,
        progress_callback=progress_callback,
    )

    categorized: dict[str, dict[str, dict[str, int]]] = {}
    for chap_name, words_dict in flat_chapters.items():
        cat_buckets: dict[str, dict[str, int]] = {}
        for word, total_book_count in words_dict.items():
            category = word_categories.get(word, "other")
            cat_buckets.setdefault(category, {})[word] = total_book_count

        categorized[chap_name] = {
            cat: dict(sorted(w_map.items(), key=lambda kv: (-kv[1], kv[0])))
            for cat, w_map in sorted(cat_buckets.items())
        }

    return categorized