"""Automated test suite for Steps 1-8 and the FastAPI Web RAG product."""

from pathlib import Path
import shutil
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from config import Settings
from embedder import embed_texts
from evaluator import evaluate_pipelines
from llm_generator import GroundedLLMGenerator
from ocr_loader import OCRPage, load_and_ocr
from retriever import HybridRetriever
from semantic_chunker import semantic_chunk_pages
from text_cleaner import clean_pages
from vector_store import ChromaVectorStore
import app as web_app


BASE_DIR = Path(__file__).resolve().parent.parent


class _FakeModels:
    def generate_content(self, model, contents, config=None):
        lower = contents.lower()
        if "dental" in lower or "gpu" in lower or "parental" in lower:
            return SimpleNamespace(
                text="REFUSAL: I cannot answer this question based on the provided document, as the retrieved pages do not contain this information."
            )
        if "err-4291" in lower:
            return SimpleNamespace(
                text="Run `acli rate-limit status --shard all` and use `--burst-override 1800` [Page 3]."
            )
        return SimpleNamespace(text="Grounded answer based on context [Page 1].")


class _FakeGeminiClient:
    def __init__(self):
        self.models = _FakeModels()


def test_step1_ocr_pdf_and_page_images_preserve_page_numbers():
    pdf_pages, pdf_stats = load_and_ocr(BASE_DIR / "data" / "sample_scanned_handbook.pdf", dpi=150)
    assert pdf_stats.input_type == "scanned_pdf"
    assert len(pdf_pages) == 10
    assert [p.page_number for p in pdf_pages] == list(range(1, 11))
    assert "ERR-4291" in pdf_pages[2].raw_text

    dir_pages, dir_stats = load_and_ocr(BASE_DIR / "data" / "sample_pages")
    assert dir_stats.input_type == "page_images_dir"
    assert len(dir_pages) == 10
    assert [p.page_number for p in dir_pages] == list(range(1, 11))


def test_step2_cleaner_removes_all_five_noise_categories():
    sample_pages = [
        OCRPage(1, "HEADER CORP\n\nVERIFIED STAMP\nVERIFIED STAMP\nReal content\u2014one.\n\nPage 1 of 3\nFOOTER", "p1.png", 100, 100, 95.0, 80),
        OCRPage(2, "HEADER CORP\n\nReal   content\ufb01xed   two.\n\nPage 2 of 3\nFOOTER", "p2.png", 100, 100, 95.0, 60),
        OCRPage(3, "HEADER CORP\n\nReal content three.\n\nPage 3 of 3\nFOOTER", "p3.png", 100, 100, 95.0, 50),
    ]
    cleaned, stats = clean_pages(sample_pages)
    assert len(cleaned) == 3
    assert stats.headers_footers_removed >= 6
    assert stats.page_numbers_removed >= 3
    assert stats.duplicate_lines_removed >= 1
    assert stats.normalized_replacements >= 2
    assert "HEADER CORP" not in cleaned[0].cleaned_text
    assert "FOOTER" not in cleaned[0].cleaned_text
    assert "Real content-one." in cleaned[0].cleaned_text
    assert "Real contentfixed two." in cleaned[1].cleaned_text
    assert [c.page_number for c in cleaned] == [1, 2, 3]


def test_steps_3_to_8_pipeline_with_isolated_chroma(tmp_path):
    chroma_dir = tmp_path / "chroma_test"
    results_csv = tmp_path / "results.csv"

    ocr_pages = [
        OCRPage(1, "SEV-1 outage requires acknowledgment in 5 minutes on channel #inc-sev1.", "p1.png", 100, 100, 95.0, 72),
        OCRPage(3, "Error ERR-4291 happens on /v2/infer. Run acli rate-limit status --shard all and use --burst-override 1800.", "p3.png", 100, 100, 95.0, 108),
        OCRPage(4, "Procedure DR-204 promotes standby via pg-promote --cluster prod-ledger --target us-west-2 --fence-old-primary.", "p4.png", 100, 100, 95.0, 108),
    ]
    cleaned, _ = clean_pages(ocr_pages)
    chunks, chunk_stats = semantic_chunk_pages(cleaned, "all-MiniLM-L6-v2", min_chars=50, max_chars=400)
    assert chunk_stats.total_chunks >= 3

    vectors, emb_stats = embed_texts([c.text for c in chunks], "all-MiniLM-L6-v2")
    assert emb_stats.embedding_dim == 384
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    store = ChromaVectorStore(chroma_dir, "test_col")
    store.upsert_chunks(chunks, vectors)
    assert store.count() == len(chunks)

    retriever = HybridRetriever(store, "all-MiniLM-L6-v2", rrf_k=60)
    ret_res = retriever.retrieve_hybrid_rrf("How do I fix ERR-4291 with --burst-override 1800?", top_k=3)
    assert len(ret_res.chunks) == 3
    assert ret_res.chunks[0]["page_number"] == 3

    settings = Settings.from_env()
    settings.results_csv_path = results_csv
    fake_client = _FakeGeminiClient()
    gen = GroundedLLMGenerator(settings, client_override=fake_client)

    ans_ok = gen.generate("Fix ERR-4291", ret_res.chunks)
    assert not ans_ok.is_refusal
    assert 3 in ans_ok.cited_pages

    ans_refuse = gen.generate("What is dental insurance?", [])
    assert ans_refuse.is_refusal

    # Mini golden CSV for Step 8 evaluation test
    mini_golden = tmp_path / "mini_golden.csv"
    mini_golden.write_text(
        'question_id,question,reference_answer,expected_page,expected_evidence,should_refuse\n'
        'Q1,"Fix ERR-4291","Run acli rate-limit status --shard all and --burst-override 1800",3,--burst-override 1800,False\n'
        'Q2,"What is dental insurance?","REFUSAL",0,,True\n'
    )
    df_out, summaries = evaluate_pipelines(
        settings=settings,
        retriever=retriever,
        generator=gen,
        golden_csv_path=mini_golden,
        results_csv_path=results_csv,
        use_llm_judge=False,
        client_override=fake_client,
    )
    assert results_csv.exists()
    assert len(df_out) == 4
    assert summaries["hybrid_rrf"].hit_rate_at_3 == 1.0
    assert summaries["hybrid_rrf"].mrr == 1.0
    assert summaries["hybrid_rrf"].refusal_rate == 1.0


def test_web_api_routes():
    client = TestClient(web_app.app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "ScanRAG Studio" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.json()
    assert data["top_k"] == 3
    assert data["embedding_model"] == "all-MiniLM-L6-v2"

    r_eval = client.get("/api/evaluate/latest")
    assert r_eval.status_code == 200
