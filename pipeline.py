"""End-to-End Image-to-Text Hybrid RAG Pipeline Orchestrator & CLI.

Produces the exact Terminal Output Guide format (STEP 0 through STEP 8 + RUN COMPLETE)
and supports:
  - Fresh-start rebuilds (--fresh)
  - Any scanned PDF or directory of page images (--input)
  - Demo mode: 3 built-in demo questions + interactive 4th instructor question (--demo)
  - Full Step 8 evaluation comparing Pipeline A (Naive RAG) vs Pipeline B (Required Hybrid)
"""

import argparse
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version as pkg_version
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytesseract

from config import Settings
from embedder import EmbeddingStats, embed_texts
from evaluator import PipelineMetrics, evaluate_pipelines
from llm_generator import GeneratedAnswer, GroundedLLMGenerator
from ocr_loader import OCRPage, OCRStats, load_and_ocr
from retriever import HybridRetriever, RetrievalResult
from semantic_chunker import ChunkingStats, DocumentChunk, semantic_chunk_pages
from text_cleaner import CleanedPage, CleaningStats, clean_pages
from vector_store import ChromaVectorStore, VectorStoreStats


DEMO_QUESTIONS: List[str] = [
    "Customers on /v2/infer are hitting ERR-4291 and getting throttled. How do I check Redis lag and give Enterprise users temporary burst headroom?",
    "Our primary us-east-1 PostgreSQL region went down. How do I promote us-west-2 without split-brain?",
    "What is AetherCloud's annual dental insurance reimbursement cap for remote employees?",
]


def _step_header(title: str) -> str:
    return f"\n============= {title} ============="


def _pkg_ver(name: str) -> str:
    try:
        return pkg_version(name)
    except Exception:
        return "installed"


class RAGPipelineService:
    """Stateful service wrapper used by both CLI (pipeline.py) and Web UI (app.py)."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings.from_env()
        self.vector_store = ChromaVectorStore(
            persist_dir=self.settings.chroma_persist_dir,
            collection_name=self.settings.chroma_collection_name,
        )
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_model=self.settings.embedding_model,
            rrf_k=self.settings.rrf_k,
            dense_candidate_k=self.settings.dense_candidate_k,
            bm25_candidate_k=self.settings.bm25_candidate_k,
        )
        self.generator = GroundedLLMGenerator(self.settings)

        self.last_ocr_pages: List[OCRPage] = []
        self.last_ocr_stats: Optional[OCRStats] = None
        self.last_cleaned_pages: List[CleanedPage] = []
        self.last_cleaning_stats: Optional[CleaningStats] = None
        self.last_chunks: List[DocumentChunk] = []
        self.last_chunking_stats: Optional[ChunkingStats] = None
        self.last_embedding_stats: Optional[EmbeddingStats] = None
        self.last_vector_store_stats: Optional[VectorStoreStats] = None
        self.last_eval_summary: Optional[Dict[str, PipelineMetrics]] = None

    def print_run_info(self, input_path: Path, student_name: str = "Depesh Sikarwar (Assignment02)") -> None:
        print("============= STEP 0: RUN INFO =============")
        print(f"Student / team : {student_name}")
        print(f"Document       : {input_path.name}")
        print(f"Python version : {platform.python_version()}")
        print(
            "Libraries      : "
            f"pymupdf=={_pkg_ver('pymupdf')}, pytesseract=={_pkg_ver('pytesseract')}, "
            f"sentence-transformers=={_pkg_ver('sentence-transformers')},"
        )
        print(
            "                 "
            f"chromadb=={_pkg_ver('chromadb')}, rank-bm25=={_pkg_ver('rank-bm25')}, "
            f"google-genai=={_pkg_ver('google-genai')}"
        )
        try:
            tess_ver = str(pytesseract.get_tesseract_version())
        except Exception:
            tess_ver = "tesseract"
        print(f"OCR engine     : Tesseract {tess_ver}")
        print(f"LLM used       : {self.settings.llm_model} (Google Gemini)")
        print(f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    def build_index(
        self,
        input_path: Optional[Path] = None,
        fresh: bool = True,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        target_path = Path(input_path or self.settings.default_input_path)

        if fresh:
            self.vector_store.clear_disk()

        # STEP 1: Load & Extract (Image to Text)
        ocr_pages, ocr_stats = load_and_ocr(
            target_path, dpi=self.settings.ocr_dpi, lang=self.settings.ocr_lang
        )
        self.last_ocr_pages = ocr_pages
        self.last_ocr_stats = ocr_stats

        if verbose:
            print(_step_header("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)"))
            print(f"File: {Path(ocr_stats.input_path).name}")
            print(f"Pages loaded: {ocr_stats.total_pages}")
            print("Page | Text layer chars | Images | OCR chars | Method")
            for p in ocr_pages:
                print(
                    f"{p.page_number:<4} | {p.text_layer_chars:<16} | {p.image_count:<6} | "
                    f"{p.char_count:<9} | OCR (Tesseract, {ocr_stats.dpi} dpi)"
                )
            print(f"Total characters: {ocr_stats.total_raw_chars}")

        # STEP 2: Clean
        cleaned_pages, clean_stats = clean_pages(ocr_pages)
        self.last_cleaned_pages = cleaned_pages
        self.last_cleaning_stats = clean_stats

        if verbose:
            print(_step_header("STEP 2: CLEAN"))
            print(f"Characters before cleaning: {clean_stats.raw_chars_total}")
            print(f"Characters after cleaning : {clean_stats.cleaned_chars_total}")
            print("Method                    | Count")
            print(f"Whitespace Removal        | {clean_stats.whitespace_chars_collapsed}")
            print(f"Header and Footer Removal | {clean_stats.headers_footers_removed}")
            print(f"Page Number Removal       | {clean_stats.page_numbers_removed}")
            print(f"Duplicate Text Removal    | {clean_stats.duplicate_lines_removed}")
            print(f"Text Normalization        | {clean_stats.normalized_replacements}")
            sample_before = ocr_pages[0].raw_text[:300].strip() if ocr_pages else ""
            sample_after = cleaned_pages[0].cleaned_text[:300].strip() if cleaned_pages else ""
            print("--- Sample BEFORE (page 1, first 300 characters) ---")
            print(sample_before)
            print("--- Sample AFTER (page 1, first 300 characters) ---")
            print(sample_after)

        # STEP 3: Chunk (Semantic)
        chunks, chunk_stats = semantic_chunk_pages(
            cleaned_pages,
            embedding_model_name=self.settings.embedding_model,
            breakpoint_percentile=self.settings.semantic_breakpoint_percentile,
            min_chars=self.settings.semantic_min_chars,
            max_chars=self.settings.semantic_max_chars,
        )
        self.last_chunks = chunks
        self.last_chunking_stats = chunk_stats

        if verbose:
            lengths = [c.char_count for c in chunks] or [0]
            print(_step_header("STEP 3: CHUNK (SEMANTIC)"))
            print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
            print(
                f"Parameters: model={self.settings.embedding_model}, "
                f"breakpoint_percentile={int(self.settings.semantic_breakpoint_percentile)}, "
                f"min_chars={self.settings.semantic_min_chars},"
            )
            print(f"            max_chars={self.settings.semantic_max_chars}, never across pages")
            print(f"Number of chunks: {chunk_stats.total_chunks}")
            print(f"Chunk length (characters): min {min(lengths)} | avg {round(chunk_stats.avg_chunk_chars)} | max {max(lengths)}")
            for idx, ch in enumerate(chunks[:2], start=1):
                print(f"--- Sample chunk {idx} ---")
                print(f"id: {ch.chunk_id} | metadata: page {ch.page_number}")
                print(ch.text)

        # STEP 4: Embed
        vectors, emb_stats = embed_texts(
            [c.text for c in chunks],
            model_name=self.settings.embedding_model,
        )
        self.last_embedding_stats = emb_stats

        if verbose:
            print(_step_header("STEP 4: EMBED"))
            print(f"Model: sentence-transformers/{emb_stats.model_name} (SBERT)")
            print(f"Embedding dimension: {emb_stats.embedding_dim}")
            print(f"Vectors created: {emb_stats.num_vectors}")
            print(f"Time taken: {emb_stats.elapsed_seconds:.2f} s")

        # STEP 5: Vector Store
        vs_stats = self.vector_store.upsert_chunks(chunks, vectors)
        self.last_vector_store_stats = vs_stats
        self.retriever.refresh_bm25()

        if verbose:
            print(_step_header("STEP 5: VECTOR STORE"))
            print("Store: ChromaDB")
            print(f"Collection / index name: {vs_stats.collection_name}")
            print(f"Vectors stored: {vs_stats.stored_count}")
            print(f"Distance metric: {vs_stats.distance_metric}")

        return {
            "ocr": asdict(ocr_stats),
            "clean": asdict(clean_stats),
            "chunk": asdict(chunk_stats),
            "embed": asdict(emb_stats),
            "vector_store": asdict(vs_stats),
        }

    def ask(
        self,
        question: str,
        mode: str = "hybrid_rrf",
        verbose: bool = False,
    ) -> Tuple[RetrievalResult, GeneratedAnswer]:
        if mode == "naive_dense":
            ret_res = self.retriever.retrieve_naive_dense(question, top_k=self.settings.top_k)
        else:
            ret_res = self.retriever.retrieve_hybrid_rrf(question, top_k=self.settings.top_k)

        gen_res = self.generator.generate(question, ret_res.chunks)

        if verbose:
            print(_step_header("STEP 6: RETRIEVE (HYBRID SEARCH)"))
            print(f"Question: {question}")
            print("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
            for ch in ret_res.chunks:
                d_rank = str(ch["dense_rank"]) if ch["dense_rank"] is not None else "-"
                b_rank = str(ch["bm25_rank"]) if ch["bm25_rank"] is not None else "-"
                print(
                    f"{ch['final_rank']:<4} | {ch['chunk_id']:<8} | {ch['page_number']:<4} | "
                    f"{d_rank:<10} | {b_rank:<9} | {ch['rrf_score']:.4f}"
                )

            print(_step_header("STEP 7: ANSWERS"))
            print(f"Q: {question}")
            print(f"A: {gen_res.answer}")
            sources_str = ", ".join(c["chunk_id"] for c in ret_res.chunks)
            top_dense = max((float(c.get("dense_score", 0.0)) for c in ret_res.chunks), default=0.0)
            print(f"Sources: {sources_str}")
            ref_tag = "YES" if gen_res.is_refusal else "NO"
            print(f"Refused: {ref_tag} (top dense score {top_dense:.2f}, threshold {self.settings.min_relevance_score:.2f})")

        return ret_res, gen_res

    def run_demo_questions_guide_format(self, questions: List[str]) -> None:
        """Print Step 6 (first question ranking) and Step 7 (all 3 Q&A blocks) cleanly."""
        results: List[Tuple[str, RetrievalResult, GeneratedAnswer]] = []
        for q in questions:
            ret_res = self.retriever.retrieve_hybrid_rrf(q, top_k=self.settings.top_k)
            gen_res = self.generator.generate(q, ret_res.chunks)
            results.append((q, ret_res, gen_res))

        # STEP 6: Retrieve (Hybrid Search) on the first demo question
        q0, ret0, _ = results[0]
        print(_step_header("STEP 6: RETRIEVE (HYBRID SEARCH)"))
        print(f"Question: {q0}")
        print("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
        for ch in ret0.chunks:
            d_rank = str(ch["dense_rank"]) if ch["dense_rank"] is not None else "-"
            b_rank = str(ch["bm25_rank"]) if ch["bm25_rank"] is not None else "-"
            print(
                f"{ch['final_rank']:<4} | {ch['chunk_id']:<8} | {ch['page_number']:<4} | "
                f"{d_rank:<10} | {b_rank:<9} | {ch['rrf_score']:.4f}"
            )

        # STEP 7: Answers for all 3 demo questions
        print(_step_header("STEP 7: ANSWERS"))
        for idx, (q, ret_res, gen_res) in enumerate(results, start=1):
            label = f"Q{idx} (out of scope)" if idx == 3 else f"Q{idx}"
            print(f"{label}: {q}")
            print(f"A{idx}: {gen_res.answer}")
            sources_str = ", ".join(c["chunk_id"] for c in ret_res.chunks)
            top_dense = max((float(c.get("dense_score", 0.0)) for c in ret_res.chunks), default=0.0)
            print(f"Sources: {sources_str}")
            ref_tag = "YES" if gen_res.is_refusal else "NO"
            print(f"Refused: {ref_tag} (top dense score {top_dense:.2f}, threshold {self.settings.min_relevance_score:.2f})")
            if idx < len(results):
                print("-------")

    def run_evaluation(
        self,
        use_llm_judge: bool = False,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        results_df, summaries = evaluate_pipelines(
            settings=self.settings,
            retriever=self.retriever,
            generator=self.generator,
            use_llm_judge=use_llm_judge,
        )
        self.last_eval_summary = summaries

        if verbose:
            print(_step_header(f"STEP 8: EVALUATION (K = {self.settings.top_k})"))
            for mode_key, display_title in (
                ("naive_dense", "Pipeline: Naive RAG"),
                ("hybrid_rrf", "Pipeline: Required (Hybrid)"),
            ):
                print(display_title)
                print("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")
                sub = results_df[results_df["mode"] == mode_key]
                for _, row in sub.iterrows():
                    qid = str(row["question_id"])
                    if row["should_refuse"]:
                        hit_s, rr_s, corr_s, faith_s = "-", "-", "-", "-"
                    else:
                        hit_s = str(int(float(row["hit_at_3"]))) if row["hit_at_3"] != "" else "0"
                        rr_s = f"{float(row['reciprocal_rank']):.2f}" if row["reciprocal_rank"] != "" else "0.00"
                        corr_s = f"{float(row['answer_correctness']):.2f}"
                        faith_s = f"{float(row['faithfulness']):.2f}"
                    ref_s = "yes" if bool(row["is_refusal"]) else "no"
                    print(f"{qid:<3} | {hit_s:<5} | {rr_s:<4} | {corr_s:<11} | {faith_s:<12} | {ref_s}")
                print()

            m_naive = summaries["naive_dense"]
            m_req = summaries["hybrid_rrf"]
            print("----------- SUMMARY -----------")
            print("Pipeline          | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
            print(
                f"Naive RAG         | {m_naive.hit_rate_at_3:.2f}  | {m_naive.mrr:.2f} | "
                f"{m_naive.answer_correctness:.2f}        | {m_naive.faithfulness:.2f}         | "
                f"{m_naive.refusal_rate:.2f} ({m_naive.refused_correct_count} of {m_naive.refusal_questions})"
            )
            print(
                f"Required (Hybrid) | {m_req.hit_rate_at_3:.2f}  | {m_req.mrr:.2f} | "
                f"{m_req.answer_correctness:.2f}        | {m_req.faithfulness:.2f}         | "
                f"{m_req.refusal_rate:.2f} ({m_req.refused_correct_count} of {m_req.refusal_questions})"
            )
            print(
                f"Wrongly refused in-scope questions: "
                f"Naive {m_naive.wrongly_refused_count} | Required {m_req.wrongly_refused_count}"
            )
            print(
                f"Average time per question: "
                f"Naive {m_naive.avg_time_seconds:.2f} s | Required {m_req.avg_time_seconds:.2f} s"
            )
            print(f"Saved per-question results to {self.settings.results_csv_path.name}")

        return {
            "summary": {k: asdict(v) for k, v in summaries.items()},
            "rows": results_df.to_dict(orient="records"),
            "results_csv": str(self.settings.results_csv_path),
        }


def main() -> None:
    run_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Image-to-Text Hybrid RAG Pipeline (Steps 0-8)")
    parser.add_argument("--input", type=str, default=None, help="Path to scanned PDF or directory of page images")
    parser.add_argument("--fresh", action="store_true", help="Clear ChromaDB and rebuild Steps 1-5 from scratch")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Step 8 evaluation")
    parser.add_argument("--demo", action="store_true", help="Run the 3 demo questions + prompt for 1 instructor question")
    parser.add_argument("--llm-judge", action="store_true", help="Enable Gemini LLM-as-judge grading in Step 8")
    parser.add_argument("--student", type=str, default="Depesh Sikarwar (Assignment02)", help="Student/team label for Step 0")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.fresh and settings.chroma_persist_dir.exists():
        shutil.rmtree(settings.chroma_persist_dir)

    service = RAGPipelineService(settings=settings)
    input_path = Path(args.input) if args.input else service.settings.default_input_path

    service.print_run_info(input_path=input_path, student_name=args.student)

    if args.fresh or service.vector_store.count() == 0:
        service.build_index(input_path=input_path, fresh=True, verbose=True)
    else:
        print(_step_header("STEP 5: VECTOR STORE (EXISTING)"))
        print(f"Collection / index name: {service.settings.chroma_collection_name}")
        print(f"Vectors stored: {service.vector_store.count()}")

    service.run_demo_questions_guide_format(DEMO_QUESTIONS)

    if not args.skip_eval:
        service.run_evaluation(use_llm_judge=args.llm_judge, verbose=True)

    total_elapsed = round(time.perf_counter() - run_start, 1)
    print(_step_header(f"RUN COMPLETE: {total_elapsed:.1f} s"))

    if args.demo:
        print("\n--- LIVE INSTRUCTOR QUESTION (Type 'exit' to quit) ---")
        while True:
            try:
                user_q = input("\nInstructor Question > ").strip()
            except EOFError:
                break
            if not user_q or user_q.lower() in ("exit", "quit", "q"):
                break
            service.ask(user_q, mode="hybrid_rrf", verbose=True)


if __name__ == "__main__":
    main()
