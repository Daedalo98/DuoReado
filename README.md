# Word Indexer & Grounder

A user-tailored NiceGUI web app accessible from both desktop and mobile browsers, backed by a local **Ollama** instance.

## Directory Layout

- `data/uploads/` — Uploaded source documents (`.pdf`, `.docx`, `.doc`, `.epub`, `.md`, `.txt`, etc.)
- `data/texts/` — Extracted and Ollama-scanned `.txt` files with `=== locator ===` headers preserved
- `data/jsons/` — Word indexes, first-appearance chapter splits, and grounded chapter JSONs
- `data/granted/` — Granted/structural word JSON files (e.g. `granted_es.json`)
- `data/users/` — User/session directory

## Pipeline Order

1. **Load File (or Pre-Extracted JSON):** Upload a source document to run the full text pipeline, or upload a valid `{word: [locator1, ...]}` JSON to skip `.txt` extraction and Ollama `.txt` scanning.
2. **Extract `.txt` & Safe OCR:** Saves segments with `=== locator ===` markers into `data/texts/`. Optional `safe_ocr` joins hyphenated line breaks without aggressive dictionary autocorrect (`spacy` and `pyspellchecker` are not used).
3. **Ollama `.txt` Piece-by-Piece Scan:** Splits `.txt` segments into bounded chunks (`DEFAULT_TXT_CHUNK_CHARS`) so Ollama stays within a small context window while preserving `=== locator ===` headers.
4. **Word Index & Granted Filter:** Builds `{word: [locations]}` and filters out words present in `granted_<lang>.json` (showing a warning if no granted file is found).
5. **Manual Chapter Split:** Define chapter start positions (1-based index or locator name) and build the first-appearance word index.
6. **Simultaneous Categorization & Grounding:** Uses Ollama word-by-word to assign one of `adjectives`, `nouns`, `verbs`, `adverbs`, `names`, `other` together with `lemma`, `variants`, `explanation_<lang>`, `edge_cases_<lang>`, `translation(s)`, `explanation_en`, `edge_cases_en`, and `semantic_keywords`, saving progressively with Start/Stop control and a JSON popup editor.

## Running

```bash
pip install -r requirements.txt
ollama serve
ollama pull granite4.2:3b
python app.py
```