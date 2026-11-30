"""Modular document extraction, word tokenization, filtering, and JSON helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Tuple

import docx
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub
import fitz  # PyMuPDF
import regex as re_unicode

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
    doc = fitz.open(file_path)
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


def parse_edited_word_index_json(raw_json_text: str) -> dict[str, list[str]]:
    """Validate and normalize JSON edited inside the UI popup into {word: [str, ...]}."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON must be an object mapping words to location lists.")

    cleaned: dict[str, list[str]] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Every JSON key must be a non-empty word string.")
        if not isinstance(value, list) or not all(isinstance(loc, str) for loc in value):
            raise ValueError(f"Value for word '{key}' must be a list of location strings.")
        cleaned[normalize_word(key)] = list(value)

    return cleaned


def process_document_to_json(
    input_path: str | Path,
    output_dir: str | Path = "output_json",
    output_filename: str | None = None,
) -> tuple[Path, dict[str, list[str]]]:
    """Extract a source file and save its initial {word: [locations]} JSON file."""
    src = Path(input_path)
    word_index = extract_file_to_word_index(src)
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