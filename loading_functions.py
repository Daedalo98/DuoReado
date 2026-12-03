"""Core pipeline functions for:
1. Extracting documents into a page-marked .txt file (for accurate manual chapter splitting),
2. Manual chapter splitting over pages -> converting into sentence lines and saving a new .txt file,
3. Parsing/validating uploaded .txt files to resume at Step 3 or Steps 4-6,
4. Processing ONE CHAPTER AT A TIME (Steps 4, 5 & 6, without word grounding):
   - scanning 3 lines at a time via Ollama (rewriting the middle line, extra care at boundaries),
   - saving `<stem>_<chap>_after_llm.txt` (for diffing against the split .txt) and `<stem>_<chap>_checkpoint.json`
     (for stopping and resuming across sessions),
   - building `<stem>_words_by_chapter.json` directly from `after_llm.txt` (whole-text occurrence counts,
     first-appearance chapter assignment only, and filtering via `granted_<lang>.json` if present).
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
    DEFAULT_MAX_LINE_CHARS,
    DEFAULT_SOURCE_LANGUAGE,
    JSON_SOURCE_LANGUAGE_KEY,
    OLLAMA_BASE_URL,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_TXT_SCAN_CONFIG,
    STOP_WORDS_DIR,
    TXT_DIR,
)

# Matches Unicode words including internal contractions/apostrophes and hyphens.
WORD_PATTERN = re_unicode.compile(r"\p{L}+(?:['’\-]\p{L}+)*")
# Matches `=== page1 ===` markers in the first `.txt` file.
PAGE_HEADER_PATTERN = re.compile(r"^===\s*(.+?)\s*===\s*$")
# Matches optional `--- CHAPTER: <name> ---` section markers in split/uploaded `.txt` files.
CHAPTER_MARKER_PATTERN = re.compile(r"^---\s*CHAPTER:\s*(.+?)\s*---\s*$", re.IGNORECASE)
# Sentence boundary split after terminal punctuation followed by whitespace.
SENTENCE_SPLIT_PATTERN = re_unicode.compile(r"(?<=[.!?…»”\"])\s+")

SegmentIterator = Iterator[Tuple[str, str]]
ExtractorFunc = Callable[[Path], SegmentIterator]


# =============================================================================
# 1. TOKENIZATION & NORMALIZATION
# =============================================================================

def normalize_word(token: str) -> str:
    """Normalize a word token to lowercase with standard apostrophes and trimmed whitespace."""
    return (token or "").lower().replace("’", "'").strip()


def tokenize_text(text: str) -> list[str]:
    """Extract normalized words in order of appearance from text."""
    if not text:
        return []
    return [normalize_word(m) for m in WORD_PATTERN.findall(text) if normalize_word(m)]


def safe_slug(name: str) -> str:
    """Create a filesystem-safe slug for chapter filenames."""
    slug = re_unicode.sub(r"[^\p{L}\p{N}_\-]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "chapter"


# =============================================================================
# 2. DOCUMENT EXTRACTORS (PRESERVING PAGES FOR STEP 3 CHAPTER SPLIT)
# =============================================================================

def extract_pdf_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ('page2', text), ... for each page in a PDF."""
    doc = pymupdf.open(file_path)
    try:
        for idx in range(len(doc)):
            text = doc.load_page(idx).get_text("text") or ""
            yield f"page{idx + 1}", text
    finally:
        doc.close()


def extract_docx_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ... grouped into ~2500-char page blocks for chapter splitting."""
    document = docx.Document(file_path)
    blocks: list[str] = []
    for p in document.paragraphs:
        if p.text.strip():
            blocks.append(p.text.strip())
    for table in document.tables:
        for row in table.rows:
            row_txt = " ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_txt:
                blocks.append(row_txt)

    page_num = 0
    buf: list[str] = []
    buf_len = 0
    for blk in blocks:
        if buf and (buf_len + len(blk) > 2500):
            page_num += 1
            yield f"page{page_num}", "\n\n".join(buf)
            buf = [blk]
            buf_len = len(blk)
        else:
            buf.append(blk)
            buf_len += len(blk)
    if buf:
        page_num += 1
        yield f"page{page_num}", "\n\n".join(buf)


def extract_legacy_doc_segments(file_path: Path) -> SegmentIterator:
    """Best-effort page segment extraction for legacy binary .doc files."""
    raw = file_path.read_bytes().decode("latin-1", errors="ignore")
    chunks = re.findall(r"[A-Za-z0-9\s\.,;:'\"\-]{20,}", raw)
    for idx, chunk in enumerate(chunks, start=1):
        cleaned = re.sub(r"\s+", " ", chunk).strip()
        if cleaned:
            yield f"page{idx}", cleaned


def _html_to_plain_text(html_content: bytes | str) -> str:
    """Strip HTML/XML tags, scripts, and styles to return plain text."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def extract_epub_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ('page2', text), ... for EPUB document sections."""
    book = epub.read_epub(str(file_path))
    page_num = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        txt = _html_to_plain_text(item.get_content())
        if txt:
            page_num += 1
            yield f"page{page_num}", txt


def extract_markdown_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ... split by headings."""
    content = file_path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(?m)^\s{0,3}#{1,6}\s+", content)
    page_num = 0
    for part in parts:
        cleaned = _html_to_plain_text(part) if "<" in part and ">" in part else part.strip()
        if cleaned:
            page_num += 1
            yield f"page{page_num}", cleaned


def extract_plain_text_segments(file_path: Path) -> SegmentIterator:
    """Yield ('page1', text), ... grouped into ~2500-char page blocks."""
    content = file_path.read_text(encoding="utf-8", errors="replace")
    paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", content) if p.strip()]
    page_num = 0
    buf: list[str] = []
    buf_len = 0
    for p in paras:
        if buf and (buf_len + len(p) > 2500):
            page_num += 1
            yield f"page{page_num}", "\n\n".join(buf)
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p)
    if buf:
        page_num += 1
        yield f"page{page_num}", "\n\n".join(buf)


def get_extractor_registry() -> dict[str, ExtractorFunc]:
    """Map supported lowercase extensions to segment extractors."""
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
    """Return supported source document extensions."""
    return tuple(get_extractor_registry().keys())


# =============================================================================
# 3. SAFE OCR & FIRST .TXT EXTRACTION (WITH PAGES)
# =============================================================================

def apply_safe_ocr_cleanup(text: str, enabled: bool = True) -> str:
    """Rejoin hyphenated line breaks and collapse redundant horizontal spaces.

    Intentionally avoids aggressive dictionary autocorrect.
    """
    if not text or not enabled:
        return text
    joined = re_unicode.sub(r"(\p{L}+)-\s*\r?\n\s*(\p{L}+)", r"\1\2", text)
    return re_unicode.sub(r"[ \t]+", " ", joined).strip()


def save_page_segments_to_txt(
    segments: Iterable[Tuple[str, str]],
    txt_path: str | Path,
) -> Path:
    """Save page segments to disk with `=== pageN ===` markers."""
    out = Path(txt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for page_label, text in segments:
            f.write(f"=== {page_label.strip()} ===\n")
            f.write((text or "").strip() + "\n\n")
    return out


def extract_first_txt_with_pages(
    input_path: str | Path,
    txt_dir: str | Path = TXT_DIR,
    use_safe_ocr: bool = True,
) -> tuple[Path, list[tuple[str, str]]]:
    """Extract a document into `data/texts/<stem>_pages.txt` preserving page markers."""
    src = Path(input_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")

    ext = src.suffix.lower()
    extractor = get_extractor_registry().get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: {', '.join(supported_extensions())}"
        )

    cleaned_pages: list[tuple[str, str]] = []
    for page_label, raw_text in extractor(src):
        cleaned_pages.append((page_label, apply_safe_ocr_cleanup(raw_text, enabled=use_safe_ocr)))

    target_dir = Path(txt_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{src.stem}_pages.txt"
    save_page_segments_to_txt(cleaned_pages, out_path)
    return out_path, cleaned_pages


# =============================================================================
# 4. STEP 3: MANUAL CHAPTER SPLIT -> SENTENCE LINES -> NEW .TXT & UPLOAD RESUME
# =============================================================================

def _page_sort_key(page_label: str, idx: int) -> tuple:
    m = re.match(r"^([a-zA-Z_]+?)(\d+)(.*)$", page_label.strip())
    if m:
        prefix, num, suffix = m.groups()
        return (0, prefix.lower(), int(num), suffix.lower(), idx)
    return (1, page_label.lower(), 0, "", idx)


def get_ordered_pages(page_segments: list[tuple[str, str]]) -> list[str]:
    """Return unique page labels ordered naturally in document sequence."""
    seen: set[str] = set()
    ordered: list[str] = []
    for label, _ in page_segments:
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    indexed = list(enumerate(ordered))
    indexed.sort(key=lambda pair: _page_sort_key(pair[1], pair[0]))
    return [p for _, p in indexed]


def resolve_page_input(raw_value: str | int, ordered_pages: list[str]) -> str | None:
    """Resolve a 1-based page number (e.g. '4') or label (e.g. 'page4') to a valid page."""
    if not ordered_pages:
        return None
    val = str(raw_value).strip().lower()
    lookup = {p.lower(): p for p in ordered_pages}
    if val in lookup:
        return lookup[val]
    if val.isdigit():
        idx = max(0, min(len(ordered_pages) - 1, int(val) - 1))
        return ordered_pages[idx]
    return None


def derive_chapter_page_ranges(
    chapter_starts: list[dict[str, str]],
    ordered_pages: list[str],
) -> list[dict[str, str]]:
    """Derive non-overlapping `[start_page, end_page]` ranges from start-only chapter rules."""
    if not ordered_pages:
        return []
    raw_defs = chapter_starts or [{"name": "chapter 1", "start": ordered_pages[0]}]
    page_to_pos = {p: i for i, p in enumerate(ordered_pages)}
    max_pos = len(ordered_pages) - 1

    resolved: list[tuple[int, int, str]] = []
    for idx, item in enumerate(raw_defs):
        name = str(item.get("name", "")).strip() or f"chapter {idx + 1}"
        loc = resolve_page_input(item.get("start", ""), ordered_pages)
        pos = page_to_pos[loc] if loc in page_to_pos else 0
        pos = max(0, min(max_pos, pos))
        resolved.append((pos, idx, name))

    resolved.sort(key=lambda tup: (tup[0], tup[1]))

    ranges: list[dict[str, str]] = []
    for i, (s_pos, _, name) in enumerate(resolved):
        if i + 1 < len(resolved):
            next_start = resolved[i + 1][0]
            e_pos = max(s_pos, min(max_pos, next_start - 1))
        else:
            e_pos = max_pos
        ranges.append(
            {
                "name": name,
                "start": ordered_pages[s_pos],
                "end": ordered_pages[e_pos],
            }
        )
    return ranges


def _split_long_line_at_middle_comma(line: str, max_chars: int) -> list[str]:
    """Split `line` at a comma near its middle whenever length exceeds `max_chars`."""
    cleaned = re_unicode.sub(r"\s+", " ", line).strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    commas = [m.start() for m in re.finditer(r",", cleaned)]
    if not commas:
        return [cleaned]

    mid = len(cleaned) // 2
    best_pos = min(commas, key=lambda pos: abs(pos - mid))
    left = cleaned[: best_pos + 1].strip()
    right = cleaned[best_pos + 1 :].strip()
    if not left or not right:
        return [cleaned]

    return _split_long_line_at_middle_comma(left, max_chars) + _split_long_line_at_middle_comma(
        right, max_chars
    )


def text_to_sentence_lines(
    text: str,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
) -> list[str]:
    """Convert text into one sentence per line, splitting long sentences near a middle comma."""
    if not text or not text.strip():
        return []
    normalized = re_unicode.sub(r"\s+", " ", text).strip()
    raw_sentences = SENTENCE_SPLIT_PATTERN.split(normalized)
    lines: list[str] = []
    limit = max(40, int(max_line_chars))
    for sent in raw_sentences:
        s = sent.strip()
        if s:
            lines.extend(_split_long_line_at_middle_comma(s, limit))
    return lines


def save_chapter_lines_to_new_txt(
    chapter_lines: dict[str, list[str]],
    output_txt_path: str | Path,
) -> Path:
    """Write split sentence lines per chapter into a new `.txt` file with `--- CHAPTER: <name> ---` blocks."""
    out = Path(output_txt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chap_name, lines in chapter_lines.items():
            f.write(f"--- CHAPTER: {chap_name} ---\n")
            for ln in lines:
                if ln.strip():
                    f.write(ln.strip() + "\n")
            f.write("\n")
    return out


def parse_uploaded_chapter_lines_txt(raw_text: str) -> dict[str, list[str]]:
    """Parse an uploaded `.txt` file containing sentence lines (with or without `--- CHAPTER: ---` headers)."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Uploaded .txt file is empty.")

    chapter_map: dict[str, list[str]] = {}
    current_chap = "chapter 1"
    saw_any_line = False

    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if PAGE_HEADER_PATTERN.match(stripped):
            continue
        chap_match = CHAPTER_MARKER_PATTERN.match(stripped)
        if chap_match:
            current_chap = chap_match.group(1).strip() or "chapter 1"
            chapter_map.setdefault(current_chap, [])
            continue

        chapter_map.setdefault(current_chap, []).append(stripped)
        saw_any_line = True

    if not saw_any_line or not chapter_map:
        raise ValueError("Uploaded .txt file did not contain any valid text lines.")

    return chapter_map


def apply_chapter_split_and_save_txt(
    page_segments: list[tuple[str, str]],
    chapter_starts: list[dict[str, str]],
    output_txt_path: str | Path,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
) -> tuple[list[dict[str, str]], dict[str, list[str]], Path]:
    """Split pages into chapters, convert each chapter into sentence lines, and save as a NEW `.txt`."""
    ordered_pages = get_ordered_pages(page_segments)
    ranges = derive_chapter_page_ranges(chapter_starts, ordered_pages)
    page_to_pos = {p: i for i, p in enumerate(ordered_pages)}

    pos_to_chap: dict[int, str] = {}
    for r in ranges:
        s_pos = page_to_pos[r["start"]]
        e_pos = page_to_pos[r["end"]]
        for pos in range(s_pos, e_pos + 1):
            pos_to_chap.setdefault(pos, r["name"])

    chap_raw_texts: dict[str, list[str]] = {r["name"]: [] for r in ranges}
    for pos, page_label in enumerate(ordered_pages):
        chap_name = pos_to_chap.get(pos)
        if not chap_name:
            continue
        for lbl, txt in page_segments:
            if lbl == page_label and txt.strip():
                chap_raw_texts[chap_name].append(txt.strip())

    chapter_lines: dict[str, list[str]] = {}
    for chap_name, chunks in chap_raw_texts.items():
        combined = "\n\n".join(chunks)
        chapter_lines[chap_name] = text_to_sentence_lines(combined, max_line_chars=max_line_chars)

    saved_txt = save_chapter_lines_to_new_txt(chapter_lines, output_txt_path)
    return ranges, chapter_lines, saved_txt


# =============================================================================
# 5. OLLAMA CLIENT & 3-LINE SLIDING WINDOW TEXT SCANNER
# =============================================================================

def check_ollama_connection(base_url: str = OLLAMA_BASE_URL) -> list[str]:
    """Return locally installed Ollama model names or raise ConnectionError."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception as exc:
        raise ConnectionError(f"Could not reach Ollama at {base_url}: {exc}") from exc


def _ollama_generate(
    prompt: str,
    step_config: dict[str, Any],
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = OLLAMA_TIMEOUT_SECONDS,
) -> str:
    """Call Ollama `/api/generate` with `step_config`."""
    url = f"{base_url.rstrip('/')}/api/generate"
    model = str(step_config.get("model") or OLLAMA_TXT_SCAN_CONFIG["model"])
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


def _clean_single_line_response(raw_out: str, fallback: str) -> str:
    """Normalize Ollama output to a single clean line."""
    cleaned = (raw_out or "").strip().strip("`").strip('"').strip("'")
    for line in cleaned.splitlines():
        candidate = re_unicode.sub(r"\s+", " ", line).strip()
        if candidate:
            return candidate
    return fallback


def rewrite_middle_line_with_ollama(
    prev_line: str,
    target_line: str,
    next_line: str,
    is_first_line: bool,
    is_last_line: bool,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
    step_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
) -> str:
    """Feed 3 lines (PREV, TARGET, NEXT) to Ollama and return the rewritten TARGET line only."""
    cfg = dict(OLLAMA_TXT_SCAN_CONFIG)
    if step_config:
        cfg.update(step_config)
        if step_config.get("options"):
            cfg["options"] = {**OLLAMA_TXT_SCAN_CONFIG["options"], **step_config["options"]}

    boundary_note = ""
    if is_first_line:
        boundary_note = (
            "- Extra care: TARGET is the VERY FIRST line of the text (no prior line). "
            "Do not invent missing opening context.\n"
        )
    elif is_last_line:
        boundary_note = (
            "- Extra care: TARGET is the VERY LAST line of the text (no following line). "
            "Do not invent trailing text.\n"
        )

    prompt = f"""Language: {source_language} | Max line length: {max_line_chars} chars.
You are given a 3-line window: PREV (context), TARGET (to rewrite), NEXT (context).
Rewrite ONLY TARGET and output ONLY the rewritten TARGET text on a single line.

Rules:
- Fix split/broken words and stray/spurious characters.
- Remove inappropriate underscores ("_") while keeping underscores only when genuinely part of the text.
- Do NOT rewrite PREV or NEXT.
- If TARGET exceeds {max_line_chars} characters, split around a comma near the middle or keep concise without losing meaning.
{boundary_note}
PREV: {prev_line if prev_line else "<NONE>"}
TARGET: {target_line}
NEXT: {next_line if next_line else "<NONE>"}

Rewritten TARGET:"""

    raw = _ollama_generate(prompt=prompt, step_config=cfg, base_url=base_url)
    rewritten = _clean_single_line_response(raw, fallback=target_line)
    parts = _split_long_line_at_middle_comma(rewritten, max(40, int(max_line_chars)))
    return " ".join(parts).strip()


# =============================================================================
# 6. WORDS_BY_CHAPTER.JSON ON AFTER_LLM.TXT & GRANTED_<LANG>.JSON FILTER
# =============================================================================

def _collect_words_recursive(node: Any, collected: set[str]) -> None:
    """Recursively collect normalized words from nested structures in granted_<lang>.json."""
    if isinstance(node, dict):
        for v in node.values():
            _collect_words_recursive(v, collected)
    elif isinstance(node, (list, tuple, set)):
        for item in node:
            _collect_words_recursive(item, collected)
    elif isinstance(node, str):
        collected.update(tokenize_text(node))
        norm = normalize_word(node)
        if norm:
            collected.add(norm)


def find_granted_json(
    lang_code: str,
    stop_words_dir: str | Path = STOP_WORDS_DIR,
) -> Path | None:
    """Locate `granted_<lang>.json` (or fallback naming) in `stop_words_dir`."""
    folder = Path(stop_words_dir)
    if not folder.exists() or not folder.is_dir():
        return None
    lang = (lang_code or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    for candidate in (
        folder / f"granted_{lang}.json",
        folder / f"{lang}_granted.json",
        folder / "granted.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def load_granted_words(granted_path: str | Path) -> set[str]:
    """Load granted words from JSON into a normalized set."""
    p = Path(granted_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Granted JSON file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    words: set[str] = set()
    _collect_words_recursive(data, words)
    return words


def filter_chapter_words_by_granted(
    chapter_words: dict[str, int],
    granted_words: Iterable[str],
) -> tuple[dict[str, int], int]:
    """Remove granted words from a chapter's `{word: count}` dict; return `(kept, removed)`."""
    excluded = {normalize_word(w) for w in granted_words if normalize_word(w)}
    kept: dict[str, int] = {}
    removed = 0
    for word, count in chapter_words.items():
        if normalize_word(word) in excluded:
            removed += 1
        else:
            kept[word] = int(count)
    return kept, removed


def build_words_by_chapter_from_after_llm(
    after_llm_by_chapter: dict[str, list[str]],
    granted_words: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Build `{chapter: {word: whole_book_count}}` strictly from `after_llm.txt` lines.

    - Counts occurrences across all `after_llm.txt` lines in the book/document.
    - Assigns each word ONLY to the first chapter in which it appears.
    - Filters out words in `granted_words` if provided.
    """
    global_counts: dict[str, int] = {}
    tokens_by_chap: dict[str, list[str]] = {}

    for chap_name, lines in after_llm_by_chapter.items():
        chap_toks: list[str] = []
        for ln in lines:
            toks = tokenize_text(ln)
            chap_toks.extend(toks)
            for w in toks:
                global_counts[w] = global_counts.get(w, 0) + 1
        tokens_by_chap[chap_name] = chap_toks

    claimed_words: set[str] = set()
    result: dict[str, dict[str, int]] = {}

    for chap_name, chap_toks in tokens_by_chap.items():
        first_seen: dict[str, int] = {}
        for w in chap_toks:
            if w not in claimed_words:
                claimed_words.add(w)
                first_seen[w] = global_counts.get(w, 1)

        if granted_words:
            first_seen, _ = filter_chapter_words_by_granted(first_seen, granted_words)

        result[chap_name] = dict(sorted(first_seen.items(), key=lambda kv: (-kv[1], kv[0])))

    return result


def save_json_file(payload: Any, output_path: str | Path) -> Path:
    """Write formatted UTF-8 JSON to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


def parse_edited_json_payload(raw_json_text: str) -> dict[str, Any] | list[Any]:
    """Parse JSON edited inside the popup inspector."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, (dict, list)):
        raise ValueError("Top-level JSON must be an object or array.")
    return parsed


# =============================================================================
# 7. ONE-CHAPTER-AT-A-TIME RUNNER (STEPS 4, 5 & 6, NO GROUNDING)
# =============================================================================

def process_chapters_one_by_one(
    stem: str,
    chapter_lines: dict[str, list[str]],
    txt_dir: str | Path,
    output_dir: str | Path,
    granted_words: set[str] | None = None,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
    txt_scan_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    stop_event: threading.Event | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, list[str]], bool]:
    """Process ONE CHAPTER AT A TIME through Steps 4, 5, and 6 (no grounding).

    - Saves `<stem>_<chap_slug>_after_llm.txt` in `txt_dir` so you can diff it against the split `.txt`.
    - Saves `<stem>_<chap_slug>_checkpoint.json` in `output_dir` so stopping and resuming next session
      continues from the exact saved line without recomputing completed lines.
    - Builds `<stem>_words_by_chapter.json` in `output_dir` directly from `after_llm.txt` lines.
    """
    lang = (source_language or DEFAULT_SOURCE_LANGUAGE).strip().lower()
    txt_folder = Path(txt_dir)
    out_folder = Path(output_dir)
    txt_folder.mkdir(parents=True, exist_ok=True)
    out_folder.mkdir(parents=True, exist_ok=True)

    words_index_path = out_folder / f"{stem}_words_by_chapter.json"
    after_llm_by_chap: dict[str, list[str]] = {}
    chapter_names = list(chapter_lines.keys())
    num_chapters = len(chapter_names)
    was_stopped = False

    for chap_idx, chap_name in enumerate(chapter_names, start=1):
        if stop_event is not None and stop_event.is_set():
            was_stopped = True
            break

        c_slug = safe_slug(chap_name)
        src_lines = [ln.strip() for ln in (chapter_lines.get(chap_name) or []) if ln.strip()]

        # Separate files: `after_llm.txt` for diffing vs. `checkpoint.json` for resuming next session.
        after_txt_path = txt_folder / f"{stem}_{c_slug}_after_llm.txt"
        checkpoint_path = out_folder / f"{stem}_{c_slug}_checkpoint.json"

        ckpt: dict[str, Any] = {}
        if checkpoint_path.exists():
            try:
                ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except Exception:
                ckpt = {}

        saved_lines: list[str] = list(ckpt.get("rewritten_lines") or [])
        cursor = min(len(saved_lines), len(src_lines))
        rewritten_lines: list[str] = saved_lines[:cursor]
        total_lines = len(src_lines)
        chap_start_t = time.perf_counter()

        # If this chapter already has a full `after_llm.txt` and checkpoint matches, reuse it.
        if cursor == total_lines and after_txt_path.exists() and ckpt.get("completed"):
            disk_after = [
                ln.strip()
                for ln in after_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if len(disk_after) == total_lines:
                rewritten_lines = disk_after

        for l_idx in range(len(rewritten_lines), total_lines):
            if stop_event is not None and stop_event.is_set():
                was_stopped = True
                break

            prev_ln = src_lines[l_idx - 1] if l_idx > 0 else ""
            target_ln = src_lines[l_idx]
            next_ln = src_lines[l_idx + 1] if l_idx + 1 < total_lines else ""

            fixed_ln = rewrite_middle_line_with_ollama(
                prev_line=prev_ln,
                target_line=target_ln,
                next_line=next_ln,
                is_first_line=(l_idx == 0),
                is_last_line=(l_idx == total_lines - 1),
                source_language=lang,
                max_line_chars=max_line_chars,
                step_config=txt_scan_config,
                base_url=base_url,
            )
            rewritten_lines.append(fixed_ln)

            # Write `after_llm.txt` (for diffing) and `checkpoint.json` (for resuming) after each line.
            after_txt_path.write_text(
                "\n".join(rewritten_lines) + ("\n" if rewritten_lines else ""),
                encoding="utf-8",
            )
            ckpt = {
                "chapter": chap_name,
                "chapter_index": chap_idx,
                "chapter_total": num_chapters,
                "lines_done": len(rewritten_lines),
                "lines_total": total_lines,
                "completed": len(rewritten_lines) == total_lines,
                "rewritten_lines": rewritten_lines,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_json_file(ckpt, checkpoint_path)

            if progress_callback is not None:
                done_n = len(rewritten_lines)
                elapsed = max(time.perf_counter() - chap_start_t, 1e-6)
                speed = done_n / elapsed
                eta = ((total_lines - done_n) / speed) if speed > 0 else None
                progress_callback(
                    {
                        "chapter": chap_name,
                        "chapter_index": chap_idx,
                        "chapter_total": num_chapters,
                        "done": done_n,
                        "total": max(total_lines, 1),
                        "speed": speed,
                        "eta": eta,
                        "detail": fixed_ln[:45],
                        "completed": False,
                    }
                )

        # Ensure `after_llm.txt` and `checkpoint.json` are finalized for this chapter.
        after_txt_path.write_text(
            "\n".join(rewritten_lines) + ("\n" if rewritten_lines else ""),
            encoding="utf-8",
        )
        after_llm_by_chap[chap_name] = rewritten_lines

        ckpt = {
            "chapter": chap_name,
            "chapter_index": chap_idx,
            "chapter_total": num_chapters,
            "lines_done": len(rewritten_lines),
            "lines_total": total_lines,
            "completed": len(rewritten_lines) == total_lines,
            "rewritten_lines": rewritten_lines,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json_file(ckpt, checkpoint_path)

        if progress_callback is not None:
            progress_callback(
                {
                    "chapter": chap_name,
                    "chapter_index": chap_idx,
                    "chapter_total": num_chapters,
                    "done": max(len(rewritten_lines), 1),
                    "total": max(total_lines, 1),
                    "speed": 0.0,
                    "eta": 0.0,
                    "detail": f"Saved '{after_txt_path.name}'",
                    "completed": not was_stopped,
                }
            )

        if was_stopped:
            break

    # Build `words_by_chapter.json` directly from all available `after_llm.txt` files
    # (combining any chapters just processed with any completed `after_llm.txt` files on disk).
    full_after_llm_map: dict[str, list[str]] = {}
    for chap_name in chapter_names:
        if chap_name in after_llm_by_chap:
            full_after_llm_map[chap_name] = after_llm_by_chap[chap_name]
        else:
            c_slug = safe_slug(chap_name)
            existing_after = txt_folder / f"{stem}_{c_slug}_after_llm.txt"
            if existing_after.exists():
                full_after_llm_map[chap_name] = [
                    ln.strip()
                    for ln in existing_after.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
            else:
                full_after_llm_map[chap_name] = [
                    ln.strip() for ln in (chapter_lines.get(chap_name) or []) if ln.strip()
                ]

    words_by_chap = build_words_by_chapter_from_after_llm(
        after_llm_by_chapter=full_after_llm_map,
        granted_words=granted_words,
    )
    save_json_file(words_by_chap, words_index_path)

    return words_by_chap, full_after_llm_map, was_stopped


# =============================================================================
# 8. STREAMLIT CHUNKED (ONE-CHAPTER-PER-CLICK) HELPERS
# =============================================================================

def process_one_chapter(
    stem: str,
    chap_name: str,
    chap_idx: int,
    num_chapters: int,
    chapter_lines: list[str],
    txt_dir: str | Path,
    output_dir: str | Path,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
    txt_scan_config: dict[str, Any] | None = None,
    base_url: str = OLLAMA_BASE_URL,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[str]:
    """Process exactly ONE chapter through the 3-line scan, resuming from its checkpoint."""
    txt_folder = Path(txt_dir)
    out_folder = Path(output_dir)
    txt_folder.mkdir(parents=True, exist_ok=True)
    out_folder.mkdir(parents=True, exist_ok=True)

    c_slug = safe_slug(chap_name)
    after_txt_path = txt_folder / f"{stem}_{c_slug}_after_llm.txt"
    checkpoint_path = out_folder / f"{stem}_{c_slug}_checkpoint.json"

    src_lines = [ln.strip() for ln in chapter_lines if ln.strip()]
    total_lines = len(src_lines)

    ckpt: dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            ckpt = {}

    saved = list(ckpt.get("rewritten_lines") or [])
    cursor = min(len(saved), total_lines)
    rewritten: list[str] = saved[:cursor]

    if cursor == total_lines and after_txt_path.exists() and ckpt.get("completed"):
        disk = [
            ln.strip()
            for ln in after_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        if len(disk) == total_lines:
            return disk

    lang = (source_language or DEFAULT_SOURCE_LANGUAGE).strip().lower()

    for l_idx in range(len(rewritten), total_lines):
        prev_ln = src_lines[l_idx - 1] if l_idx > 0 else ""
        target_ln = src_lines[l_idx]
        next_ln = src_lines[l_idx + 1] if l_idx + 1 < total_lines else ""

        fixed_ln = rewrite_middle_line_with_ollama(
            prev_line=prev_ln,
            target_line=target_ln,
            next_line=next_ln,
            is_first_line=(l_idx == 0),
            is_last_line=(l_idx == total_lines - 1),
            source_language=lang,
            max_line_chars=max_line_chars,
            step_config=txt_scan_config,
            base_url=base_url,
        )
        rewritten.append(fixed_ln)

        after_txt_path.write_text(
            "\n".join(rewritten) + ("\n" if rewritten else ""), encoding="utf-8"
        )
        ckpt = {
            "chapter": chap_name,
            "chapter_index": chap_idx,
            "chapter_total": num_chapters,
            "lines_done": len(rewritten),
            "lines_total": total_lines,
            "completed": len(rewritten) == total_lines,
            "rewritten_lines": rewritten,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json_file(ckpt, checkpoint_path)

        if progress_callback:
            progress_callback(
                {
                    "chapter": chap_name,
                    "done": len(rewritten),
                    "total": max(total_lines, 1),
                    "detail": fixed_ln[:45],
                }
            )

    return rewritten


def rebuild_words_index_from_disk(
    stem: str,
    chapter_lines: dict[str, list[str]],
    txt_dir: str | Path,
    output_dir: str | Path,
    granted_words: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Rebuild `<stem>_words_by_chapter.json` from all `after_llm.txt` files on disk.

    Falls back to source lines for chapters not yet scanned (same behaviour as the
    original `process_chapters_one_by_one`).
    """
    txt_folder = Path(txt_dir)
    out_folder = Path(output_dir)
    full_map: dict[str, list[str]] = {}

    for chap_name in chapter_lines:
        c_slug = safe_slug(chap_name)
        after_path = txt_folder / f"{stem}_{c_slug}_after_llm.txt"
        if after_path.exists():
            full_map[chap_name] = [
                ln.strip()
                for ln in after_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
        else:
            full_map[chap_name] = [ln.strip() for ln in chapter_lines[chap_name] if ln.strip()]

    words_by_chap = build_words_by_chapter_from_after_llm(full_map, granted_words=granted_words)
    save_json_file(words_by_chap, out_folder / f"{stem}_words_by_chapter.json")
    return words_by_chap