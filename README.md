# ScanRAG Studio — Image-to-Text Hybrid RAG Product

An end-to-end **Image-to-Text Retrieval-Augmented Generation (RAG)** assistant and evaluation suite built over scanned documents and page images, following the exact required pipeline architecture:

- **Input Data**: Scanned PDF (`data/sample_scanned_handbook.pdf`, 10 pure-raster pages with 0 embedded text characters) or folder of page images (`data/sample_pages/page_01.png` .. `page_10.png`), plus upload support in the web UI.
- **Step 1 — Load & Extract**: Image → text via **Tesseract OCR** (`pytesseract` + `PyMuPDF` + `Pillow`), preserving `page_number`.
- **Step 2 — Clean**: All 5 required stages — **Text Normalization**, **Header & Footer Removal**, **Page Number Removal**, **Duplicate Text Removal**, and **Whitespace Cleaning** — while preserving `page_number` in chunk metadata.
- **Step 3 — Chunk**: **Semantic Chunking** using `all-MiniLM-L6-v2` sentence-embedding cosine similarity breakpoints.
- **Step 4 — Embed**: **Sentence Transformers (SBERT)** (`all-MiniLM-L6-v2`, 384-dim L2-normalized vectors).
- **Step 5 — Vector Store**: Persistent **ChromaDB** (`cosine` space) storing chunks, embeddings, and `page_number` metadata.
- **Step 6 — Retrieve (Hybrid Search RAG)**: **BM25 keyword search** (`rank-bm25`) + **Dense vector search** (ChromaDB) merged with **Reciprocal Rank Fusion (RRF, k = 60)** returning **Top K = 3** chunks.
- **Step 7 — Generate Answer (LLM)**: **Google Gemini** (`gemini-3.5-flash-lite`) strictly answering from retrieved context, citing `[Page X]`, and refusing when information is absent from the document.
- **Step 8 — Evaluation**: Compares **Pipeline A (Naive RAG baseline: plain top-3 dense search)** vs **Pipeline B (Required Pipeline: Steps 1–7)** on `golden_test_set.csv` across all 5 required metrics (`Hit Rate @ 3`, `MRR`, `Answer Correctness`, `Faithfulness`, `Refusal Rate`) and exports `results.csv`.

---

## Architecture

```mermaid
flowchart LR
    I[Scanned PDF / Page Images] --> S1[1. OCR: Tesseract + PyMuPDF]
    S1 --> S2[2. Clean: Normalize, H/F, Pg#, Dup, WS]
    S2 --> S3[3. Semantic Chunking]
    S3 --> S4[4. Embed: SBERT all-MiniLM-L6-v2]
    S4 --> S5[(5. Vector Store: ChromaDB)]
    Q[User Question] --> S6[6. Hybrid Search: BM25 + Dense + RRF Top-3]
    S5 --> S6
    S6 --> S7[7. Grounded LLM: Cite Page X / Refuse]
    G[golden_test_set.csv] --> S8[8. Eval: Naive Dense vs Hybrid RRF]
    S8 --> R[results.csv]
```

---

## Project Structure

```text
Assignment02/
├── app.py                        # FastAPI web backend serving the RAG product API & UI
├── pipeline.py                   # CLI orchestrator printing Steps 1–8 blocks + demo mode
├── config.py                     # Typed environment configuration loader
├── ocr_loader.py                 # Step 1: Scanned PDF / image directory OCR (keeps page_number)
├── text_cleaner.py               # Step 2: 5-stage OCR text cleaner
├── semantic_chunker.py           # Step 3: SBERT similarity-breakpoint semantic chunker
├── embedder.py                   # Step 4: SentenceTransformer (all-MiniLM-L6-v2) embedder
├── vector_store.py               # Step 5: Persistent ChromaDB vector store
├── retriever.py                  # Step 6: Hybrid BM25 + Dense + RRF (Top K=3) & Naive Dense
├── llm_generator.py              # Step 7: Grounded Gemini generator with [Page X] citations & refusal
├── evaluator.py                  # Step 8: Pipeline A vs B evaluator -> results.csv
├── static/                       # Interactive Web RAG UI (index.html, styles.css, app.js)
├── scripts/generate_sample_doc.py# Generates 10-page rasterized scanned PDF + PNG pages
├── scripts/create_terminal_report.py # Renders terminal screenshots -> Terminal_Output_Report.pdf
├── data/
│   ├── sample_scanned_handbook.pdf
│   └── sample_pages/             # page_01.png .. page_10.png
├── screenshots/                  # Terminal screenshot PNGs for Steps 1–8 + Demo queries
├── Terminal_Output_Report.pdf    # Shareable PDF report containing terminal screenshots (ready for Google Drive)
├── golden_test_set.csv           # 12 evaluation queries (9 answerable across pages 1–10 + 3 refusal)
├── results.csv                   # Step 8 benchmark output (Pipeline A vs Pipeline B)
├── terminal_output.txt           # Captured fresh-start terminal output (Steps 1–8 + 3 demos)
├── tests/test_pipeline.py        # Automated pytest suite
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Prerequisites
- Python 3.12+
- Tesseract OCR installed (`brew install tesseract` on macOS)

### 2. Virtual Environment & Dependencies
```zsh
cd /Users/depeshsikarwar/Desktop/GenAI/Assignment02
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure `.env`
```zsh
cp .env.example .env
```
Add your `GEMINI_API_KEY` to `.env`.

---

## Running from a Fresh Start & Demo Mode

### Option A: Terminal Pipeline (Steps 1–8 + 3 Demo Questions + 1 Instructor Question)
```zsh
source .venv/bin/activate
python pipeline.py --fresh --demo
```
- Clears and rebuilds Steps 1–5 from scratch, prints one structured output block per step (`STEP 1` through `STEP 8`), runs the 3 built-in demo questions, exports `results.csv`, and prompts interactively for the instructor's live question.
- Use `--input path/to/folder_of_images_or_scanned.pdf` to run on any custom scanned document.
- Captured reference run is saved in [`terminal_output.txt`](terminal_output.txt).

### Option B: Interactive Web RAG Product (`ScanRAG Studio`)
```zsh
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to:
1. Upload a scanned PDF or multiple page images (or rebuild the 8-page sample handbook).
2. Ask real-world questions with **Hybrid BM25 + Dense + RRF (Top K=3)** vs **Naive Dense**, inspect `[Page X]` citations, and observe strict refusals.
3. Inspect Step 1 OCR vs Step 2 cleaned text and Step 3–5 semantic chunks in ChromaDB.
4. Run or inspect Step 8 evaluation metrics and `results.csv`.

---

## Evaluation Results (`K = 3`, `golden_test_set.csv`, 12 questions)

| Pipeline | Hit Rate @ 3 | MRR | Answer Correctness | Faithfulness | Refusal Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A. Naive RAG baseline** (Plain Top-3 Dense) | 1.00 | 0.94 | 0.73 | 0.76 | 1.00 |
| **B. Required Pipeline** (Steps 1–7 Hybrid RRF) | **1.00** | **1.00** | **0.85** | **0.80** | **1.00** |

Full per-question output is saved in [`results.csv`](results.csv).

---

## Running Tests
```zsh
source .venv/bin/activate
pytest -v
```
