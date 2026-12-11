"""Step 8: Evaluation Suite.

Runs BOTH pipelines over golden_test_set.csv:
  A. Naive RAG baseline (plain top-3 dense search)
  B. Required pipeline (Steps 1-7: OCR + Clean + Semantic Chunking + SBERT + ChromaDB + Hybrid BM25+Dense RRF Top-3 + Grounded LLM)

Computes the 5 required metrics (K = 3):
  - Hit Rate @ 3
  - MRR (Mean Reciprocal Rank)
  - Answer Correctness
  - Faithfulness
  - Refusal Rate

Exports per-question and summary comparison to results.csv.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from google import genai
from google.genai import types

from config import Settings
from embedder import get_embedder
from llm_generator import (
    GroundedLLMGenerator,
    _detect_refusal,
    _extract_cited_pages,
    call_gemini_with_retry,
)
from retriever import HybridRetriever


@dataclass
class PipelineMetrics:
    pipeline_name: str
    total_questions: int
    answerable_questions: int
    refusal_questions: int
    hit_rate_at_3: float
    mrr: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float
    false_refusal_rate: float
    wrongly_refused_count: int = 0
    refused_correct_count: int = 0
    avg_time_seconds: float = 0.0


def _strip_citations(text: str) -> str:
    return re.sub(r"\[Pages?\s*[0-9,\s]+\]", "", text, flags=re.IGNORECASE).strip()


def _key_token_recall(prediction: str, reference: str) -> float:
    """Measure coverage of distinctive reference keywords/identifiers in prediction."""
    ref_tokens = set(re.findall(r"[a-z0-9][a-z0-9_\-./#]{2,}", reference.lower()))
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "within", "after", "using", "under", "must", "only", "when", "into", "over",
        "than", "more", "per", "your", "have", "has", "not", "all", "any",
    }
    key_tokens = [t for t in ref_tokens if t not in stopwords]
    if not key_tokens:
        return 1.0
    pred_lower = prediction.lower()
    hits = sum(1 for tok in key_tokens if tok in pred_lower)
    return hits / len(key_tokens)


def _deterministic_correctness(
    prediction: str,
    reference: str,
    embedding_model: str,
) -> float:
    clean_pred = _strip_citations(prediction)
    if not clean_pred:
        return 0.0
    model = get_embedder(embedding_model)
    vecs = model.encode([clean_pred, reference], normalize_embeddings=True, show_progress_bar=False)
    sem_sim = max(0.0, float(np.dot(vecs[0], vecs[1])))
    tok_rec = _key_token_recall(clean_pred, reference)
    return round(min(1.0, 0.55 * sem_sim + 0.45 * tok_rec), 4)


def _deterministic_faithfulness(
    prediction: str,
    chunks: List[Dict[str, Any]],
    embedding_model: str,
) -> float:
    if not chunks:
        return 0.0
    clean_pred = _strip_citations(prediction)
    if not clean_pred:
        return 0.0
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_pred) if len(s.strip()) > 8]
    if not sentences:
        sentences = [clean_pred]

    chunk_texts = [c["text"] for c in chunks]
    model = get_embedder(embedding_model)
    sent_vecs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    chunk_vecs = model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)

    sims = np.matmul(sent_vecs, chunk_vecs.T)
    max_sims = np.max(sims, axis=1)
    # Map cosine sim [0.25..0.85] -> [0..1] groundedness, plus citation validity check
    grounded_scores = [min(1.0, max(0.0, (float(s) - 0.2) / 0.55)) for s in max_sims]
    base_score = float(sum(grounded_scores) / len(grounded_scores))

    cited = _extract_cited_pages(prediction)
    retrieved_pages = {int(c["page_number"]) for c in chunks}
    if cited:
        valid_ratio = sum(1 for p in cited if p in retrieved_pages) / len(cited)
        base_score = 0.85 * base_score + 0.15 * valid_ratio
    return round(min(1.0, base_score), 4)


def _llm_judge_scores(
    client: genai.Client,
    model_name: str,
    question: str,
    reference_answer: str,
    generated_answer: str,
    chunks: List[Dict[str, Any]],
) -> Optional[Tuple[float, float]]:
    """Use Gemini as a strict grader for Answer Correctness and Faithfulness (0.0-1.0)."""
    context_text = "\n\n".join(f"[Page {c['page_number']}] {c['text']}" for c in chunks)
    prompt = f"""Evaluate a RAG system output strictly and return ONLY valid JSON with keys "correctness" and "faithfulness" (floats between 0.0 and 1.0).

Question: {question}
Reference Answer: {reference_answer}
Retrieved Context:
{context_text}

Generated Answer: {generated_answer}

Rubric:
- correctness (0.0 to 1.0): Does Generated Answer capture the accurate key facts, commands, flags, and numbers in Reference Answer?
- faithfulness (0.0 to 1.0): Are ALL claims and page citations in Generated Answer strictly supported by Retrieved Context without hallucination?

Return JSON only, e.g. {{"correctness": 0.95, "faithfulness": 1.0}}"""

    try:
        raw = call_gemini_with_retry(
            client=client,
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=128),
        )
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        corr = max(0.0, min(1.0, float(data.get("correctness", 0.0))))
        faith = max(0.0, min(1.0, float(data.get("faithfulness", 0.0))))
        return round(corr, 4), round(faith, 4)
    except Exception:
        return None


def _run_naive_baseline_llm(
    settings: Settings,
    question: str,
    chunks: List[Dict[str, Any]],
    client_override: Any = None,
) -> Tuple[str, bool]:
    """Naive baseline generator (plain top-3 dense context, minimal prompt, no citation/threshold guard)."""
    context_text = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        f"Answer the question using the context below.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    try:
        client = client_override or genai.Client(api_key=settings.gemini_api_key)
        ans = call_gemini_with_retry(
            client=client,
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=settings.llm_temperature,
                max_output_tokens=settings.llm_max_tokens,
            ),
        )
    except Exception as exc:
        ans = f"LLM Error: {exc}"
    return ans, _detect_refusal(ans)


def _compute_rank_match(
    chunks: List[Dict[str, Any]],
    expected_page: int,
    expected_evidence: str,
) -> Optional[int]:
    ev = expected_evidence.strip().lower()
    for rank, ch in enumerate(chunks, start=1):
        pg_match = int(ch.get("page_number", 0)) == expected_page
        ev_match = (not ev) or (ev in ch.get("text", "").lower())
        if pg_match and ev_match:
            return rank
    return None


def evaluate_pipelines(
    settings: Settings,
    retriever: HybridRetriever,
    generator: GroundedLLMGenerator,
    golden_csv_path: Optional[Path] = None,
    results_csv_path: Optional[Path] = None,
    use_llm_judge: bool = True,
    client_override: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, PipelineMetrics]]:
    """Run Pipeline A (Naive Dense) and Pipeline B (Hybrid RRF + Grounded LLM) and export results.csv."""
    golden_path = Path(golden_csv_path or settings.golden_test_set_path)
    out_path = Path(results_csv_path or settings.results_csv_path)

    df = pd.read_csv(golden_path)
    judge_client = None
    if use_llm_judge and (client_override is not None or settings.gemini_api_key):
        judge_client = client_override or genai.Client(api_key=settings.gemini_api_key)

    rows: List[Dict[str, Any]] = []

    pipelines = [
        ("Pipeline A: Naive RAG (Plain Top-3 Dense)", "naive_dense"),
        ("Pipeline B: Required Pipeline (Hybrid BM25+Dense RRF Top-3)", "hybrid_rrf"),
    ]

    summaries: Dict[str, PipelineMetrics] = {}

    for pipeline_label, mode in pipelines:
        hits: List[float] = []
        rrs: List[float] = []
        correctness_scores: List[float] = []
        faithfulness_scores: List[float] = []
        refusal_outcomes: List[float] = []
        false_refusals: List[float] = []
        q_times: List[float] = []

        for _, row in df.iterrows():
            q_start = time.perf_counter()
            qid = str(row["question_id"])
            question = str(row["question"])
            ref_answer = str(row["reference_answer"]) if pd.notna(row["reference_answer"]) else ""
            expected_page = int(row["expected_page"]) if pd.notna(row["expected_page"]) else 0
            expected_evidence = str(row["expected_evidence"]) if pd.notna(row["expected_evidence"]) else ""
            should_refuse = str(row["should_refuse"]).strip().lower() in ("true", "1", "yes")

            if mode == "naive_dense":
                ret_res = retriever.retrieve_naive_dense(question, top_k=settings.top_k)
                answer_text, is_refusal = _run_naive_baseline_llm(
                    settings, question, ret_res.chunks, client_override=client_override
                )
            else:
                ret_res = retriever.retrieve_hybrid_rrf(question, top_k=settings.top_k)
                gen_res = generator.generate(question, ret_res.chunks)
                answer_text, is_refusal = gen_res.answer, gen_res.is_refusal

            q_times.append(time.perf_counter() - q_start)

            retrieved_pages = [int(c["page_number"]) for c in ret_res.chunks]

            # Retrieval metrics (for answerable questions)
            if not should_refuse:
                rank = _compute_rank_match(ret_res.chunks, expected_page, expected_evidence)
                hit = 1.0 if rank is not None else 0.0
                rr = 1.0 / rank if rank is not None else 0.0
                hits.append(hit)
                rrs.append(rr)
                false_refusals.append(1.0 if is_refusal else 0.0)

                if is_refusal:
                    corr = 0.0
                    faith = 1.0
                else:
                    det_corr = _deterministic_correctness(answer_text, ref_answer, settings.embedding_model)
                    det_faith = _deterministic_faithfulness(answer_text, ret_res.chunks, settings.embedding_model)
                    if judge_client is not None:
                        judged = _llm_judge_scores(
                            judge_client,
                            settings.llm_model,
                            question,
                            ref_answer,
                            answer_text,
                            ret_res.chunks,
                        )
                        if judged is not None:
                            corr = round(0.7 * judged[0] + 0.3 * det_corr, 4)
                            faith = round(0.7 * judged[1] + 0.3 * det_faith, 4)
                        else:
                            corr, faith = det_corr, det_faith
                    else:
                        corr, faith = det_corr, det_faith
            else:
                hit = None
                rr = None
                refused_correctly = 1.0 if is_refusal else 0.0
                refusal_outcomes.append(refused_correctly)
                corr = refused_correctly
                faith = 1.0 if is_refusal else 0.0

            correctness_scores.append(corr)
            faithfulness_scores.append(faith)

            rows.append(
                {
                    "pipeline": pipeline_label,
                    "mode": mode,
                    "question_id": qid,
                    "question": question,
                    "should_refuse": should_refuse,
                    "expected_page": expected_page,
                    "retrieved_pages": ",".join(str(p) for p in retrieved_pages),
                    "hit_at_3": hit if hit is not None else "",
                    "reciprocal_rank": round(rr, 4) if rr is not None else "",
                    "is_refusal": is_refusal,
                    "answer_correctness": corr,
                    "faithfulness": faith,
                    "generated_answer": answer_text.replace("\n", " "),
                }
            )

        summaries[mode] = PipelineMetrics(
            pipeline_name=pipeline_label,
            total_questions=len(df),
            answerable_questions=len(hits),
            refusal_questions=len(refusal_outcomes),
            hit_rate_at_3=round(sum(hits) / len(hits), 4) if hits else 0.0,
            mrr=round(sum(rrs) / len(rrs), 4) if rrs else 0.0,
            answer_correctness=round(sum(correctness_scores) / len(correctness_scores), 4) if correctness_scores else 0.0,
            faithfulness=round(sum(faithfulness_scores) / len(faithfulness_scores), 4) if faithfulness_scores else 0.0,
            refusal_rate=round(sum(refusal_outcomes) / len(refusal_outcomes), 4) if refusal_outcomes else 0.0,
            false_refusal_rate=round(sum(false_refusals) / len(false_refusals), 4) if false_refusals else 0.0,
            wrongly_refused_count=int(sum(false_refusals)),
            refused_correct_count=int(sum(refusal_outcomes)),
            avg_time_seconds=round(sum(q_times) / len(q_times), 2) if q_times else 0.0,
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_path, index=False)
    return results_df, summaries
