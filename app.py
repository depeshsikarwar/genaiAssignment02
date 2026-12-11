"""FastAPI Web Product Backend for the Image-to-Text Hybrid RAG Pipeline."""

from dataclasses import asdict
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

from config import Settings
from ocr_loader import IMAGE_EXTENSIONS
from pipeline import DEMO_QUESTIONS, RAGPipelineService


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Image-to-Text Hybrid RAG Assistant",
    description="OCR -> Clean -> Semantic Chunking -> SBERT -> ChromaDB -> Hybrid BM25+Dense RRF -> Grounded LLM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: Optional[RAGPipelineService] = None


def get_service() -> RAGPipelineService:
    global _service
    if _service is None:
        _service = RAGPipelineService(Settings.from_env())
    return _service


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    mode: str = Field(default="hybrid_rrf", pattern="^(hybrid_rrf|naive_dense)$")


class EvaluateRequest(BaseModel):
    use_llm_judge: bool = True


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "upload_file"


def _compute_summary_from_csv(df: pd.DataFrame) -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    for mode, grp in df.groupby("mode"):
        ans_grp = grp[grp["should_refuse"] == False]  # noqa: E712
        ref_grp = grp[grp["should_refuse"] == True]  # noqa: E712
        hit_vals = pd.to_numeric(ans_grp["hit_at_3"], errors="coerce").dropna()
        rr_vals = pd.to_numeric(ans_grp["reciprocal_rank"], errors="coerce").dropna()
        corr_vals = pd.to_numeric(grp["answer_correctness"], errors="coerce").dropna()
        faith_vals = pd.to_numeric(grp["faithfulness"], errors="coerce").dropna()
        ref_ok = ref_grp["is_refusal"].astype(bool)
        false_ref = ans_grp["is_refusal"].astype(bool)

        summaries[str(mode)] = {
            "pipeline_name": str(grp["pipeline"].iloc[0]),
            "total_questions": int(len(grp)),
            "answerable_questions": int(len(ans_grp)),
            "refusal_questions": int(len(ref_grp)),
            "hit_rate_at_3": round(float(hit_vals.mean()), 4) if len(hit_vals) else 0.0,
            "mrr": round(float(rr_vals.mean()), 4) if len(rr_vals) else 0.0,
            "answer_correctness": round(float(corr_vals.mean()), 4) if len(corr_vals) else 0.0,
            "faithfulness": round(float(faith_vals.mean()), 4) if len(faith_vals) else 0.0,
            "refusal_rate": round(float(ref_ok.mean()), 4) if len(ref_ok) else 0.0,
            "false_refusal_rate": round(float(false_ref.mean()), 4) if len(false_ref) else 0.0,
        }
    return summaries


@app.get("/")
def serve_home():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_file)


@app.get("/api/status")
def api_status():
    svc = get_service()
    chunks = svc.vector_store.get_all_chunks()
    pages = sorted({c["page_number"] for c in chunks})
    sources = sorted({c["source_file"] for c in chunks if c.get("source_file")})
    return {
        "indexed_chunks": len(chunks),
        "indexed_pages": pages,
        "source_files": sources,
        "embedding_model": svc.settings.embedding_model,
        "llm_model": svc.settings.llm_model,
        "top_k": svc.settings.top_k,
        "rrf_k": svc.settings.rrf_k,
        "has_gemini_key": bool(svc.settings.gemini_api_key),
        "has_results_csv": svc.settings.results_csv_path.exists(),
        "demo_questions": DEMO_QUESTIONS,
    }


@app.post("/api/index/default")
def api_index_default():
    svc = get_service()
    summary = svc.build_index(input_path=svc.settings.default_input_path, fresh=True, verbose=False)
    return {"status": "indexed", "input": svc.settings.default_input_path.name, **summary}


@app.post("/api/index/upload")
async def api_index_upload(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Please upload a scanned PDF or page image(s).")

    svc = get_service()
    batch_dir = UPLOADS_DIR / "latest_upload"
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    for up in files:
        safe_name = _sanitize_filename(up.filename or "page.png")
        ext = Path(safe_name).suffix.lower()
        if ext != ".pdf" and ext not in IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{safe_name}'. Upload a scanned .pdf or image files ({', '.join(sorted(IMAGE_EXTENSIONS))}).",
            )
        dest = batch_dir / safe_name
        content = await up.read()
        dest.write_bytes(content)
        saved_paths.append(dest)

    if len(saved_paths) == 1 and saved_paths[0].suffix.lower() == ".pdf":
        target = saved_paths[0]
    elif all(p.suffix.lower() in IMAGE_EXTENSIONS for p in saved_paths):
        target = batch_dir
    else:
        raise HTTPException(
            status_code=400,
            detail="Upload either a single scanned PDF OR one or more page image files.",
        )

    summary = svc.build_index(input_path=target, fresh=True, verbose=False)
    return {
        "status": "indexed",
        "uploaded_files": [p.name for p in saved_paths],
        **summary,
    }


@app.get("/api/inspector")
def api_inspector():
    svc = get_service()
    stored_chunks = svc.vector_store.get_all_chunks()
    return {
        "ocr_stats": asdict(svc.last_ocr_stats) if svc.last_ocr_stats else None,
        "cleaning_stats": asdict(svc.last_cleaning_stats) if svc.last_cleaning_stats else None,
        "chunking_stats": asdict(svc.last_chunking_stats) if svc.last_chunking_stats else None,
        "embedding_stats": asdict(svc.last_embedding_stats) if svc.last_embedding_stats else None,
        "vector_store_stats": asdict(svc.vector_store.stats()),
        "ocr_pages": [asdict(p) for p in svc.last_ocr_pages],
        "cleaned_pages": [asdict(p) for p in svc.last_cleaned_pages],
        "chunks": stored_chunks,
    }


@app.post("/api/ask")
def api_ask(payload: AskRequest):
    svc = get_service()
    if svc.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector store is empty. Index the sample scanned PDF or upload a document first.",
        )

    ret_res, gen_res = svc.ask(payload.question.strip(), mode=payload.mode, verbose=False)
    return {
        "question": gen_res.question,
        "mode": ret_res.mode,
        "answer": gen_res.answer,
        "cited_pages": gen_res.cited_pages,
        "is_refusal": gen_res.is_refusal,
        "refusal_reason": gen_res.refusal_reason,
        "model": gen_res.model,
        "error": gen_res.error,
        "top_k_chunks": ret_res.chunks,
        "dense_candidates": ret_res.dense_candidates[:5],
        "bm25_candidates": ret_res.bm25_candidates[:5],
    }


@app.post("/api/evaluate")
def api_evaluate(payload: EvaluateRequest):
    svc = get_service()
    if svc.vector_store.count() == 0:
        svc.build_index(input_path=svc.settings.default_input_path, fresh=True, verbose=False)
    eval_out = svc.run_evaluation(use_llm_judge=payload.use_llm_judge, verbose=False)
    return eval_out


@app.get("/api/evaluate/latest")
def api_evaluate_latest():
    svc = get_service()
    csv_path = svc.settings.results_csv_path
    if not csv_path.exists():
        return {"available": False, "summary": {}, "rows": []}
    df = pd.read_csv(csv_path)
    df = df.fillna("")
    return {
        "available": True,
        "summary": _compute_summary_from_csv(df),
        "rows": df.to_dict(orient="records"),
        "results_csv": str(csv_path),
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
