"""Centralized configuration for the Image-to-Text Hybrid RAG pipeline."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


def _safe_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except (ValueError, AttributeError):
        return default


def _safe_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except (ValueError, AttributeError):
        return default


@dataclass
class Settings:
    base_dir: Path = BASE_DIR
    default_input_path: Path = BASE_DIR / "data" / "sample_scanned_handbook.pdf"
    golden_test_set_path: Path = BASE_DIR / "golden_test_set.csv"
    results_csv_path: Path = BASE_DIR / "results.csv"

    # Step 1: OCR
    ocr_dpi: int = 220
    ocr_lang: str = "eng"

    # Step 3: Semantic Chunking
    semantic_breakpoint_percentile: float = 25.0
    semantic_min_chars: int = 180
    semantic_max_chars: int = 900

    # Step 4: SBERT Embedder
    embedding_model: str = "all-MiniLM-L6-v2"

    # Step 5: ChromaDB
    chroma_persist_dir: Path = BASE_DIR / "chroma_db"
    chroma_collection_name: str = "scanned_doc_chunks"

    # Step 6: Hybrid Search + RRF
    top_k: int = 3
    rrf_k: int = 60
    dense_candidate_k: int = 10
    bm25_candidate_k: int = 10
    min_relevance_score: float = 0.22

    # Step 7: LLM Generator
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_seconds: int = 30
    gemini_api_key: str = ""

    # Web App
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
        chroma_dir_raw = os.getenv("CHROMA_PERSIST_DIR", "chroma_db").strip()
        chroma_dir = Path(chroma_dir_raw)
        if not chroma_dir.is_absolute():
            chroma_dir = BASE_DIR / chroma_dir

        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if api_key in ("your_gemini_api_key_here", "YOUR_API_KEY"):
            api_key = ""

        return cls(
            ocr_dpi=_safe_int("OCR_DPI", 220),
            ocr_lang=os.getenv("OCR_LANG", "eng").strip() or "eng",
            semantic_breakpoint_percentile=_safe_float("SEMANTIC_BREAKPOINT_PERCENTILE", 25.0),
            semantic_min_chars=_safe_int("SEMANTIC_MIN_CHARS", 180),
            semantic_max_chars=_safe_int("SEMANTIC_MAX_CHARS", 900),
            embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
            chroma_persist_dir=chroma_dir,
            chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "scanned_doc_chunks").strip() or "scanned_doc_chunks",
            top_k=_safe_int("TOP_K", 3),
            rrf_k=_safe_int("RRF_K", 60),
            dense_candidate_k=_safe_int("DENSE_CANDIDATE_K", 10),
            bm25_candidate_k=_safe_int("BM25_CANDIDATE_K", 10),
            min_relevance_score=_safe_float("MIN_RELEVANCE_SCORE", 0.22),
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini",
            llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
            llm_temperature=_safe_float("LLM_TEMPERATURE", 0.0),
            llm_max_tokens=_safe_int("LLM_MAX_TOKENS", 1024),
            llm_timeout_seconds=_safe_int("LLM_TIMEOUT_SECONDS", 30),
            gemini_api_key=api_key,
            host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_safe_int("PORT", 8000),
        )
