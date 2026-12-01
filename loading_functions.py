"""Core functions for document extraction, safe OCR, Ollama .txt correction,
chapter splitting, granted-word filtering, and simultaneous Ollama categorization/grounding.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Tuple

import docx
import ebooklib
import pymupdf
import regex as re_unicode
from bs4 import BeautifulSoup
from ebooklib import epub

from config import (
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_TXT_CHUNK_CHARS,
    JSON_SOURCE_LANGUAGE_KEY,
    OLLAMA_BASE_URL,
    OLLAMA_GROUNDING_CONFIG,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_TXT_SCAN_CONFIG,
    STOP_WORDS_DIR,
    TXT_DIR,
    WORD_CATEGORIES,
)

# Matches Unicode words while keeping internal apostrophes/contractions and hyphens.
WORD_PATTERN = re_unicode.compile(r"\p{L}+(?:['’\-]\p{L}+)*")
LOCATOR_HEADER_PATTERN = re.compile(r"^===\s*(.+?)\s*===\s*$")

SegmentIterator = Iterator[Tuple[str, str]]
ExtractorFunc = Callable[[Path], SegmentIterator]


# =============================================================================
# 1. TOKENIZATION & NORMALIZATION
# =============================================================================

def normalize_word(token: str) -> str:
    """Normalize a token to lowercase with standard apostrophes and trimmed whitespace."""
    return (token or "").lower().replace("’", "'").strip()


def tokenize_text(text: str) -> list[str]:
    """Extract normalized words in order of appearance from a text block."""
    if not text:
        return []
    return [normalize_word(m) for m in WORD_PATTERN.findall(text) if normalize_word(m)]


# =============================================================================
# 2. DOCUMENT SEGMENT EXTRACTORS
# =============================================================================

def extract_pdf_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ('page2', text), ... for each PDF page."""
    doc = pymupdf.open(file_path)
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            text = page.get_text("text") or ""
            yield f"page{page_index + 1}", text
    finally:
        doc.close()


def extract_docx_segments(file_path: Path) -> SegmentIterator:
    """Yield ('paragraphN', text) and ('table_rowN', text) for DOCX files."""
    document = docx.Document(file_path)
    block_num = 0

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            block_num += 1
            yield f"paragraph{block_num}", text

    for table in document.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                block_num += 1
                yield f"table_row{block_num}", row_text


def extract_legacy_doc_segments(file_path: Path) -> SegmentIterator:
    """Best-effort plain text extraction for legacy .doc files."""
    raw_bytes = file_path.read_bytes()
    text = raw_bytes.decode("latin-1", errors="ignore")
    chunks = re.findall(r"[A-Za-z0-9\s\.,;:'\"\-]{20,}", text)
    for idx, chunk in enumerate(chunks, start=1):
        cleaned = re.sub(r"\s+", " ", chunk).strip()
        if cleaned:
            yield f"segment{idx}", cleaned


def _html_to_plain_text(html_content: bytes | str) -> str:
    """Strip HTML tags, scripts, and styles to return plain text."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def extract_epub_segments(file_path: Path) -> SegmentIterator:
    """Yield ('chapter1', text), ('chapter2', text), ... for EPUB documents."""
    book = epub.read_epub(str(file_path))
    chapter_num = 0

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        plain_text = _html_to_plain_text(item.get_content())
        if plain_text:
            chapter_num += 1
            yield f"chapter{chapter_num}", plain_text


def _slugify_label(title: str, max_len: int = 24) -> str:
    """Create a clean locator suffix from a Markdown heading."""
    slug = re_unicode.sub(r"[^\p{L}\p{N}]+", "_", title.lower()).strip("_")
    return slug[:max_len].strip("_")


def extract_markdown_segments(file_path: Path) -> SegmentIterator:
    """Yield ('sectionN_...', text) split by Markdown headings."""
    content = file_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    heading_pattern = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
    sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_lines: list[str] = []
    section_count = 0

    for line in lines:
        match = heading_pattern.match(line)
        if match:
            if current_lines:
                section_count += 1
                suffix = f"_{_slugify_label(current_title)}" if current_title else ""
                sections.append((f"section{section_count}{suffix}", current_lines))
            current_title = match.group(1).strip()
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
    """Return mapping of supported lowercase file extensions to segment extractors."""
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
    """Return all supported source document extensions."""
    return tuple(get_extractor_registry().keys())


# =============================================================================
# 3. SAFE OCR & .TXT FILE MANAGEMENT (TXT_DIR = data/texts)
# =============================================================================

def apply_safe_ocr_cleanup(text: str, enabled: bool = True) -> str:
    """Apply safe OCR cleanup without aggressive dictionary autocorrect.

    Fixes broken line-wrap hyphens (e.g. 'palab-\\nra' -> 'palabra') and collapses
    excessive horizontal whitespace while preserving line breaks and casing.
    """
    if not text or not enabled:
        return text

    # Rejoin words broken across line endings by a hyphen.
    cleaned = re_unicode.sub(r"(\p{L}+)-\s*\r?\n\s*(\p{L}+)", r"\1\2", text)
    # Normalize runs of spaces/tabs inside lines without collapsing paragraph breaks.
    cleaned = re_unicode.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def save_segments_to_txt(
    segments: Iterable[Tuple[str, str]],
    txt_path: str | Path,
) -> Path:
    """Write segments to a UTF-8 .txt file using `=== locator ===` headers."""
    out = Path(txt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for locator, text in segments:
            f.write(f"=== {locator.strip()} ===\n")
            f.write((text or "").strip() + "\n\n")
    return out


def parse_txt_segments(txt_content: str) -> list[tuple[str, str]]:
    """Parse a `.txt` file containing `=== locator ===` blocks into `(locator, text)` pairs."""
    segments: list[tuple[str, str]] = []
    current_locator: str | None = None
    buffer: list[str] = []

    for line in (txt_content or "").splitlines():
        header_match = LOCATOR_HEADER_PATTERN.match(line.strip())
        if header_match:
            if current_locator is not None:
                segments.append((current_locator, "\n".join(buffer).strip()))
            current_locator = header_match.group(1).strip()
            buffer = []
        else:
            if current_locator is None:
                current_locator = "segment1"
            buffer.append(line)

    if current_locator is not None:
        segments.append((current_locator, "\n".join(buffer).strip()))

    return [(loc, txt) for loc, txt in segments if loc]


def extract_document_to_txt(
    input_path: str | Path,
    txt_dir: str | Path = TXT_DIR,
    use_safe_ocr: bool = True,
    output_filename: str | None = None,
) -> tuple[Path, list[tuple[str, str]]]:
    """Extract a document into `data/texts` (`TXT_DIR`) with `=== locator ===` blocks."""
    src = Path(input_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")

    ext = src.suffix.lower()
    extractor = get_extractor_registry().get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: {', '.join(supported_extensions())}"
        )

    processed_segments: list[tuple[str, str]] = []
    for locator, raw_text in extractor(src):
        cleaned = apply_safe_ocr_cleanup(raw_text, enabled=use_safe_ocr)
        processed_segments.append((locator, cleaned))

    target_dir = Path(txt_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / (output_filename or f"{src.stem}_extracted.txt")
    save_segments_to_txt(processed_segments, out_path)
    return out_path, processed_segments


# =============================================================================
# 4. OLLAMA CLIENT & PIECE-BY-PIECE .TXT CORRECTION
# =============================================================================

def check_ollama_connection(base_url: str = OLLAMA_BASE_URL) -> list[str]:
    """Return list of locally installed Ollama models or raise ConnectionError."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception as exc:
        raise ConnectionError(f"Could not reach Ollama at {base_url}: {exc}") from exc


def _ollama_generate_text(
    prompt: str,
    step_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
    json_mode: bool = False,
) -> str:
    """Send a single deterministic request to Ollama `/api/generate`."""
    url = f"{base_url.rstrip('/')}/api/generate"
    model = str(step_config.get("model") or OLLAMA_GROUNDING_CONFIG["model"])
    system_prompt = str(step_config.get("system_prompt") or "")
    options = dict(step_config.get("options") or {})

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if json_mode:
        payload["format"] = "json"
    if system_prompt:
        payload["system"] = system_prompt
    if "think" in step_config:
        payload["think"] = bool(step_config["think"])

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

    return str(wrapper.get("response") or "").strip()


def _ollama_generate_json(
    prompt: str,
    step_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call Ollama `/api/generate` with `format='json'` and parse the response."""
    raw = _ollama_generate_text(
        prompt=prompt,
        step_config=step_config,
        base_url=base_url,
        timeout=timeout,
        json_mode=True,
    )
    if not raw:
        raise ValueError("Ollama returned an empty JSON response.")
    return json.loads(raw)


def chunk_txt_segments(
    segments: list[tuple[str, str]],
    max_chunk_chars: int = DEFAULT_TXT_CHUNK_CHARS,
) -> list[list[tuple[str, str]]]:
    """Group `(locator, text)` segments into small chunks up to `max_chunk_chars`.

    Never splits inside a single `(locator, text)` block so locator boundaries remain intact.
    """
    limit = max(200, int(max_chunk_chars))
    chunks: list[list[tuple[str, str]]] = []
    current_chunk: list[tuple[str, str]] = []
    current_len = 0

    for locator, text in segments:
        block_str = f"=== {locator} ===\n{text}\n\n"
        block_len = len(block_str)

        if current_chunk and (current_len + block_len > limit):
            chunks.append(current_chunk)
            current_chunk = [(locator, text)]
            current_len = block_len
        else:
            current_chunk.append((locator, text))
            current_len += block_len

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def _sanitize_corrected_chunk_output(
    expected_chunk: list[tuple[str, str]],
    model_output: str,
) -> list[tuple[str, str]]:
    """Parse Ollama output for a chunk and strictly enforce expected `=== locator ===` headers."""
    parsed = parse_txt_segments(model_output)
    parsed_map = {loc.lower(): txt for loc, txt in parsed}

    rebuilt: list[tuple[str, str]] = []
    for locator, fallback_text in expected_chunk:
        candidate = parsed_map.get(locator.lower())
        if candidate is None or not candidate.strip():
            # Fallback to original text for this locator if model omitted or mangled the header.
            rebuilt.append((locator, fallback_text))
        else:
            rebuilt.append((locator, candidate.strip()))
    return rebuilt


def scan_and_fix_txt_with_ollama(
    txt_path: str | Path,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    max_chunk_chars: int = DEFAULT_TXT_CHUNK_CHARS,
    step_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, float, float | None, str], None] | None = None,
) -> tuple[Path, list[tuple[str, str]], bool]:
    """Scan a `.txt` file piece by piece using Ollama to fix parsing/OCR mistakes.

    Preserves `=== locator ===` lines for word-to-locator mapping and saves back to `txt_path`.
    """
    path = Path(txt_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    cfg = dict(OLLAMA_TXT_SCAN_CONFIG)
    if step_config:
        cfg.update(step_config)
        if step_config.get("options"):
            cfg["options"] = {**OLLAMA_TXT_SCAN_CONFIG["options"], **step_config["options"]}

    raw_content = path.read_text(encoding="utf-8", errors="replace")
    segments = parse_txt_segments(raw_content)
    chunks = chunk_txt_segments(segments, max_chunk_chars=max_chunk_chars)

    total_chunks = len(chunks)
    corrected_segments: list[tuple[str, str]] = []
    start_time = time.perf_counter()
    was_stopped = False

    if total_chunks == 0:
        if progress_callback is not None:
            progress_callback(1, 1, 1.0, 0.0, "")
        return path, [], False

    for idx, chunk in enumerate(chunks, start=1):
        if stop_event is not None and stop_event.is_set():
            was_stopped = True
            # Append remaining unprocessed segments unchanged so nothing is lost.
            for remaining_chunk in chunks[idx - 1 :]:
                corrected_segments.extend(remaining_chunk)
            break

        formatted_chunk = "".join(f"=== {loc} ===\n{txt}\n\n" for loc, txt in chunk).strip()
        expected_headers = ", ".join(f"=== {loc} ===" for loc, _ in chunk)

        prompt = f"""Fix parsing, line-break, and OCR character mistakes in the following {source_language} text piece.

Rules:
- Keep EVERY header line ({expected_headers}) intact on its own line.
- Do NOT summarize, translate, or paraphrase sentences.
- Fix broken words, stray symbols, and obvious OCR/parsing artifacts only.
- Return ONLY the corrected text with its '=== locator ===' headers.

Text piece:
{formatted_chunk}
"""
        llm_text = _ollama_generate_text(
            prompt=prompt,
            step_config=cfg,
            base_url=base_url,
        )
        fixed_chunk = _sanitize_corrected_chunk_output(chunk, llm_text)
        corrected_segments.extend(fixed_chunk)

        # Persist progress incrementally after each piece.
        tail_segments: list[tuple[str, str]] = []
        if idx < total_chunks:
            for rem in chunks[idx:]:
                tail_segments.extend(rem)
        save_segments_to_txt(corrected_segments + tail_segments, path)

        if progress_callback is not None:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            speed = idx / elapsed
            remaining = max(total_chunks - idx, 0)
            eta = (remaining / speed) if speed > 0 else None
            first_loc = chunk[0][0] if chunk else ""
            progress_callback(idx, total_chunks, speed, eta, first_loc)

    save_segments_to_txt(corrected_segments, path)
    return path, corrected_segments, was_stopped


# =============================================================================
# 5. WORD INDEX BUILDING, GRANTED JSON FILTERING & CHAPTER SPLITTING
# =============================================================================

def build_word_index_from_segments(
    segments: Iterable[Tuple[str, str]],
) -> dict[str, list[str]]:
    """Build `{word: [locator1, locator2, ...]}` preserving occurrence order."""
    word_index: dict[str, list[str]] = {}
    for locator, text in segments:
        for word in tokenize_text(text):
            word_index.setdefault(word, []).append(locator)
    return word_index


def _collect_words_recursive(node: Any, target_set: set[str]) -> None:
    """Recursively collect normalized words from nested dicts, lists, or strings in granted JSON."""
    if isinstance(node, dict):
        for value in node.values():
            _collect_words_recursive(value, target_set)
    elif isinstance(node, (list, tuple, set)):
        for item in node:
            _collect_words_recursive(item, target_set)
    elif isinstance(node, str):
        tokens = tokenize_text(node)
        target_set.update(tokens)
        norm = normalize_word(node)
        if norm:
            target_set.add(norm)


def find_granted_json_for_language(
    lang_code: str,
    stop_words_dir: str | Path = STOP_WORDS_DIR,
) -> Path | None:
    """Locate a granted/structural JSON file for `lang_code` (e.g. `granted_es.json`)."""
    directory = Path(stop_words_dir)
    if not directory.exists() or not directory.is_dir():
        return None

    lang = (lang_code or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    candidates = [
        directory / f"granted_{lang}.json",
        directory / f"{lang}_granted.json",
        directory / f"stop_{lang}.json",
        directory / "granted.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_granted_words(granted_json_path: str | Path) -> set[str]:
    """Load structural/granted words from a nested or flat JSON file."""
    path = Path(granted_json_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Granted JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    words: set[str] = set()
    _collect_words_recursive(data, words)
    return words


def filter_word_index_by_granted(
    word_index: dict[str, list[str]],
    granted_words: Iterable[str],
) -> tuple[dict[str, list[str]], int]:
    """Remove words present in `granted_words`; return `(filtered_index, removed_count)`."""
    excluded = {normalize_word(w) for w in granted_words if normalize_word(w)}
    filtered: dict[str, list[str]] = {}
    removed = 0

    for word, locations in word_index.items():
        if normalize_word(word) in excluded:
            removed += 1
        else:
            filtered[word] = list(locations)

    return filtered, removed


def parse_uploaded_word_index_json(raw_json_text: str) -> dict[str, list[str]]:
    """Validate an uploaded pre-extracted `{word: [locator1, ...]}` JSON."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Uploaded word index JSON must be a non-empty object.")

    cleaned: dict[str, list[str]] = {}
    for key, locs in parsed.items():
        norm_key = normalize_word(str(key))
        if not norm_key:
            raise ValueError("Every JSON key must be a non-empty word.")
        if (
            not isinstance(locs, list)
            or not locs
            or not all(isinstance(loc, str) and loc.strip() for loc in locs)
        ):
            raise ValueError(f"Locations for '{key}' must be a non-empty list of strings.")
        cleaned.setdefault(norm_key, []).extend(loc.strip() for loc in locs)

    return cleaned


def parse_edited_json_payload(raw_json_text: str) -> dict[str, Any] | list[Any]:
    """Parse JSON edited inside the popup inspector/editor."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, (dict, list)):
        raise ValueError("Top-level JSON must be a JSON object or array.")
    return parsed


def save_json_file(payload: Any, output_path: str | Path) -> Path:
    """Write formatted UTF-8 JSON to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


def _locator_sort_key(locator: str, appearance_index: int) -> tuple:
    """Sort locators naturally (e.g. page2 before page10) with appearance fallback."""
    match = re.match(r"^([a-zA-Z_]+?)(\d+)(.*)$", locator.strip())
    if match:
        prefix, num_str, suffix = match.groups()
        return (0, prefix.lower(), int(num_str), suffix.lower(), appearance_index)
    return (1, locator.lower(), 0, "", appearance_index)


def extract_ordered_locators(word_index: dict[str, list[str]]) -> list[str]:
    """Extract unique locator labels sorted naturally in document order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for locs in word_index.values():
        for loc in locs:
            if loc not in seen:
                seen.add(loc)
                ordered.append(loc)

    indexed = list(enumerate(ordered))
    indexed.sort(key=lambda pair: _locator_sort_key(pair[1], pair[0]))
    return [loc for _, loc in indexed]


def resolve_locator_input(raw_value: str | int, ordered_locators: list[str]) -> str | None:
    """Resolve a 1-based number (e.g. '5') or locator label (e.g. 'page5') to a valid locator."""
    if not ordered_locators:
        return None
    text = str(raw_value).strip().lower()
    lookup = {loc.lower(): loc for loc in ordered_locators}
    if text in lookup:
        return lookup[text]
    if text.isdigit():
        idx = max(0, min(len(ordered_locators) - 1, int(text) - 1))
        return ordered_locators[idx]
    return None


def derive_chapter_ranges_from_starts(
    chapter_starts: list[dict[str, str]],
    ordered_locators: list[str],
) -> list[dict[str, str]]:
    """Convert start-only chapter definitions into non-overlapping `[start, end]` ranges."""
    if not ordered_locators or not chapter_starts:
        return []

    loc_to_pos = {loc: i for i, loc in enumerate(ordered_locators)}
    max_pos = len(ordered_locators) - 1

    resolved: list[tuple[int, int, str]] = []
    for order_idx, item in enumerate(chapter_starts):
        name = str(item.get("name", "")).strip() or f"chapter {order_idx + 1}"
        loc = resolve_locator_input(item.get("start", ""), ordered_locators)
        pos = loc_to_pos[loc] if loc in loc_to_pos else 0
        pos = max(0, min(max_pos, pos))
        resolved.append((pos, order_idx, name))

    resolved.sort(key=lambda entry: (entry[0], entry[1]))

    ranges: list[dict[str, str]] = []
    for i, (start_pos, _, name) in enumerate(resolved):
        if i + 1 < len(resolved):
            next_start = resolved[i + 1][0]
            end_pos = max(start_pos, min(max_pos, next_start - 1))
        else:
            end_pos = max_pos
        ranges.append(
            {
                "name": name,
                "start": ordered_locators[start_pos],
                "end": ordered_locators[end_pos],
            }
        )
    return ranges


def build_chapter_first_appearance_index(
    word_index: dict[str, list[str]],
    chapter_ranges: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    """Assign each word to the FIRST chapter where it appears, with total book occurrence count."""
    ordered_locators = extract_ordered_locators(word_index)
    loc_to_pos = {loc: i for i, loc in enumerate(ordered_locators)}

    has_ends = all(bool(str(r.get("end", "")).strip()) for r in chapter_ranges)
    effective_ranges = (
        chapter_ranges
        if has_ends
        else derive_chapter_ranges_from_starts(chapter_ranges, ordered_locators)
    )

    pos_to_chapter: dict[int, str] = {}
    chapter_order: list[str] = []

    for rule in effective_ranges:
        chap_name = str(rule.get("name", "")).strip()
        start_loc = str(rule.get("start", "")).strip()
        end_loc = str(rule.get("end", "")).strip()
        if not chap_name or start_loc not in loc_to_pos or end_loc not in loc_to_pos:
            continue
        s_pos, e_pos = loc_to_pos[start_loc], loc_to_pos[end_loc]
        if s_pos > e_pos:
            s_pos, e_pos = e_pos, s_pos
        if chap_name not in chapter_order:
            chapter_order.append(chap_name)
        for pos in range(s_pos, e_pos + 1):
            pos_to_chapter.setdefault(pos, chap_name)

    chapter_index: dict[str, dict[str, int]] = {c: {} for c in chapter_order}
    claimed: set[str] = set()

    for pos, loc in enumerate(ordered_locators):
        chap = pos_to_chapter.get(pos)
        if not chap:
            continue
        for word, locs in word_index.items():
            if word in claimed:
                continue
            if loc in locs:
                claimed.add(word)
                chapter_index[chap][word] = len(locs)

    return {
        chap: dict(sorted(words.items(), key=lambda kv: (-kv[1], kv[0])))
        for chap, words in chapter_index.items()
    }


# =============================================================================
# 6. SIMULTANEOUS CATEGORIZATION & GROUNDING VIA OLLAMA (WORD BY WORD)
# =============================================================================

def _as_str_list(val: Any) -> list[str]:
    """Coerce model output into a clean list of non-empty strings."""
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _normalize_category(raw_cat: Any) -> str:
    """Map model category output onto one of `WORD_CATEGORIES`."""
    val = normalize_word(str(raw_cat or "")).replace(" ", "_")
    mapping = {
        "adjective": "adjectives",
        "adjectives": "adjectives",
        "adj": "adjectives",
        "noun": "nouns",
        "nouns": "nouns",
        "verb": "verbs",
        "verbs": "verbs",
        "adverb": "adverbs",
        "adverbs": "adverbs",
        "name": "names",
        "names": "names",
        "proper_noun": "names",
        "proper_nouns": "names",
        "person": "names",
        "other": "other",
    }
    chosen = mapping.get(val, "other")
    return chosen if chosen in WORD_CATEGORIES else "other"


def is_word_fully_grounded(entry: Any, source_language: str = DEFAULT_SOURCE_LANGUAGE) -> bool:
    """Return True if `entry` already has category and all required grounding fields."""
    if not isinstance(entry, dict):
        return False
    lang = (source_language or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    required = {
        "frequency",
        "category",
        "lemma",
        "variants",
        f"explanation_{lang}",
        f"edge_cases_{lang}",
        "translation(s)",
        "explanation_en",
        "edge_cases_en",
        "semantic_keywords",
    }
    return required.issubset(entry.keys())


def categorize_and_ground_word(
    word: str,
    frequency: int,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    step_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
) -> dict[str, Any]:
    """Simultaneously categorize a word into `WORD_CATEGORIES` and generate all grounding fields."""
    cfg = dict(OLLAMA_GROUNDING_CONFIG)
    if step_config:
        cfg.update(step_config)
        if step_config.get("options"):
            cfg["options"] = {**OLLAMA_GROUNDING_CONFIG["options"], **step_config["options"]}

    lang = (source_language or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    expl_key = f"explanation_{lang}"
    edge_key = f"edge_cases_{lang}"
    allowed_cats_str = ", ".join(WORD_CATEGORIES)

    prompt = f"""Analyze the {lang} word "{word}" (book frequency: {frequency}).

Return ONLY a valid JSON object with these exact keys:
- "category": one of [{allowed_cats_str}]
- "lemma": canonical dictionary base form in lowercase "{lang}"
- "variants": array of inflected/related forms in "{lang}"
- "{expl_key}": concise explanation of meaning and usage written in "{lang}"
- "{edge_key}": concise note on tricky usage, irregular forms, or false friends in "{lang}" (or "Ninguno")
- "translation(s)": array of concise English translations
- "explanation_en": concise explanation of meaning and grammar in English
- "edge_cases_en": concise note on tricky usage or false friends in English (or "None")
- "semantic_keywords": array of 3-5 concise semantic tags in English

Strict rules:
- "category" MUST be one of: {allowed_cats_str}.
- Write "{expl_key}" and "{edge_key}" in "{lang}".
- Write "translation(s)", "explanation_en", "edge_cases_en", and "semantic_keywords" in English.
- Return ONLY raw JSON with no markdown fences.
"""
    raw = _ollama_generate_json(prompt=prompt, step_config=cfg, base_url=base_url)

    category = _normalize_category(raw.get("category"))
    raw_trans = (
        raw.get("translation(s)")
        if "translation(s)" in raw
        else raw.get("tranlation(s)", raw.get("translations"))
    )

    return {
        "frequency": int(frequency),
        "category": category,
        "lemma": normalize_word(str(raw.get("lemma") or word)) or normalize_word(word),
        "variants": _as_str_list(raw.get("variants")),
        expl_key: str(raw.get(expl_key) or "").strip(),
        edge_key: str(raw.get(edge_key) or "").strip(),
        "translation(s)": _as_str_list(raw_trans),
        "explanation_en": str(raw.get("explanation_en") or "").strip(),
        "edge_cases_en": str(raw.get("edge_cases_en") or "").strip(),
        "semantic_keywords": _as_str_list(raw.get("semantic_keywords")),
    }


def compile_grounded_chapter_json(
    chapter_first_index: dict[str, dict[str, int]],
    output_json_path: str | Path,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    existing_data: dict[str, Any] | None = None,
    step_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    force_regenerate: bool = False,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], int, bool]:
    """Categorize and ground words chapter-by-chapter, word-by-word, saving after each word.

    Output structure per chapter:
    `{ "source_language": "es", "chapter 1": { "nouns": { "word": { ...details... } }, ... } }`
    """
    lang = (source_language or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    out_path = Path(output_json_path)

    # Start from existing data if resuming/re-running so already-grounded words are preserved.
    compiled: dict[str, Any] = {JSON_SOURCE_LANGUAGE_KEY: lang}
    if isinstance(existing_data, dict):
        for k, v in existing_data.items():
            if k != JSON_SOURCE_LANGUAGE_KEY:
                compiled[k] = v

    # Build a lookup of previously grounded entries across chapters if re-organizing categories.
    prior_entries: dict[str, dict[str, Any]] = {}
    for chap_name, chap_val in compiled.items():
        if chap_name == JSON_SOURCE_LANGUAGE_KEY or not isinstance(chap_val, dict):
            continue
        for cat_name, cat_val in chap_val.items():
            if isinstance(cat_val, dict):
                for w, entry in cat_val.items():
                    if isinstance(entry, dict):
                        prior_entries[f"{chap_name}::{w}"] = entry

    # Ensure every chapter exists in output structure.
    for chap_name in chapter_first_index.keys():
        compiled.setdefault(chap_name, {})

    # Flatten tasks in chapter order, highest book frequency first.
    tasks: list[tuple[str, str, int]] = []
    for chap_name, words_map in chapter_first_index.items():
        sorted_words = sorted(words_map.items(), key=lambda kv: (-int(kv[1]), kv[0]))
        for word, freq in sorted_words:
            tasks.append((chap_name, word, int(freq)))

    total_tasks = len(tasks)
    newly_processed = 0
    was_stopped = False
    start_time = time.perf_counter()

    # Pre-populate already-grounded entries if not forcing regeneration.
    for chap_name, word, freq in tasks:
        prior = prior_entries.get(f"{chap_name}::{word}")
        if not force_regenerate and is_word_fully_grounded(prior, source_language=lang):
            cat = _normalize_category(prior.get("category"))
            updated_prior = dict(prior)
            updated_prior["frequency"] = freq
            updated_prior["category"] = cat
            compiled[chap_name].setdefault(cat, {})[word] = updated_prior

    save_json_file(compiled, out_path)

    for idx, (chap_name, word, freq) in enumerate(tasks, start=1):
        if stop_event is not None and stop_event.is_set():
            was_stopped = True
            break

        prior = prior_entries.get(f"{chap_name}::{word}")
        if not force_regenerate and is_word_fully_grounded(prior, source_language=lang):
            continue

        entry = categorize_and_ground_word(
            word=word,
            frequency=freq,
            source_language=lang,
            step_config=step_config,
            base_url=base_url,
        )
        cat = entry["category"]

        # Remove word from any other category in this chapter if category changed.
        chap_obj = compiled.setdefault(chap_name, {})
        for existing_cat, existing_words in list(chap_obj.items()):
            if isinstance(existing_words, dict) and word in existing_words and existing_cat != cat:
                del existing_words[word]

        chap_obj.setdefault(cat, {})[word] = entry
        newly_processed += 1

        # Save word-by-word so progress is never lost on stop or interruption.
        save_json_file(compiled, out_path)

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        speed = idx / elapsed
        remaining = max(total_tasks - idx, 0)
        eta = (remaining / speed) if speed > 0 else None

        if progress_callback is not None:
            progress_callback(
                {
                    "done": idx,
                    "total": total_tasks,
                    "speed": speed,
                    "eta": eta,
                    "chapter": chap_name,
                    "category": cat,
                    "word": word,
                    "newly_processed": newly_processed,
                }
            )

    save_json_file(compiled, out_path)
    return compiled, newly_processed, was_stopped