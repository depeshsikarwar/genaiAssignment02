"""Step 6: Hybrid Search RAG (BM25 + Dense Search merged with Reciprocal Rank Fusion, Top K = 3)
and Naive Dense Baseline retrieval for Step 8 comparison.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from embedder import embed_query
from vector_store import ChromaVectorStore


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text while preserving hyphenated identifiers (e.g. ERR-4291, DR-204) and sub-tokens."""
    lower = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", lower)
    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "_" in tok or "/" in tok:
            parts = [p for p in re.split(r"[-_/]", tok) if p]
            tokens.extend(parts)
    return tokens


@dataclass
class RetrievalResult:
    query: str
    mode: str  # "hybrid_rrf" or "naive_dense"
    top_k: int
    chunks: List[Dict[str, Any]]
    dense_candidates: List[Dict[str, Any]] = field(default_factory=list)
    bm25_candidates: List[Dict[str, Any]] = field(default_factory=list)


class HybridRetriever:
    """Retrieves Top-K chunks from ChromaDB using Hybrid BM25 + Dense + RRF or Naive Dense."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_model: str = "all-MiniLM-L6-v2",
        rrf_k: int = 60,
        dense_candidate_k: int = 10,
        bm25_candidate_k: int = 10,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.dense_candidate_k = dense_candidate_k
        self.bm25_candidate_k = bm25_candidate_k
        self._corpus_chunks: List[Dict[str, Any]] = []
        self._bm25: Optional[BM25Okapi] = None
        self.refresh_bm25()

    def refresh_bm25(self) -> int:
        """Rebuild the in-memory BM25 index directly from ChromaDB chunks (Step 5)."""
        self._corpus_chunks = self.vector_store.get_all_chunks()
        if not self._corpus_chunks:
            self._bm25 = None
            return 0
        tokenized_corpus = [tokenize_for_bm25(c["text"]) for c in self._corpus_chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        return len(self._corpus_chunks)

    def retrieve_naive_dense(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Pipeline A: Naive RAG baseline (plain top-K dense search from ChromaDB)."""
        q_vec = embed_query(query, self.embedding_model)
        dense_hits = self.vector_store.query_dense(q_vec, top_k=top_k)
        chunks: List[Dict[str, Any]] = []
        for idx, hit in enumerate(dense_hits, start=1):
            chunks.append(
                {
                    **hit,
                    "final_rank": idx,
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                    "rrf_score": hit["dense_score"],
                }
            )
        return RetrievalResult(
            query=query,
            mode="naive_dense",
            top_k=top_k,
            chunks=chunks,
            dense_candidates=dense_hits,
            bm25_candidates=[],
        )

    def retrieve_hybrid_rrf(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Pipeline B: Hybrid Search (BM25 keyword + Dense search merged with RRF, Top K = 3)."""
        if self._bm25 is None or len(self._corpus_chunks) != self.vector_store.count():
            self.refresh_bm25()

        if not self._corpus_chunks:
            return RetrievalResult(query=query, mode="hybrid_rrf", top_k=top_k, chunks=[])

        # 1. Dense search via ChromaDB
        q_vec = embed_query(query, self.embedding_model)
        dense_hits = self.vector_store.query_dense(q_vec, top_k=self.dense_candidate_k)

        # 2. BM25 keyword search over ChromaDB chunks
        q_tokens = tokenize_for_bm25(query)
        bm25_scores = self._bm25.get_scores(q_tokens) if (self._bm25 and q_tokens) else [0.0] * len(self._corpus_chunks)
        scored_bm25 = [
            (idx, float(score))
            for idx, score in enumerate(bm25_scores)
            if float(score) > 0.0
        ]
        scored_bm25.sort(key=lambda x: x[1], reverse=True)
        scored_bm25 = scored_bm25[: self.bm25_candidate_k]

        bm25_hits: List[Dict[str, Any]] = []
        for rank, (corpus_idx, score) in enumerate(scored_bm25, start=1):
            item = self._corpus_chunks[corpus_idx]
            bm25_hits.append(
                {
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "page_number": item["page_number"],
                    "chunk_index": item["chunk_index"],
                    "source_file": item["source_file"],
                    "bm25_rank": rank,
                    "bm25_score": round(score, 4),
                    "metadata": item["metadata"],
                }
            )

        # 3. Reciprocal Rank Fusion: RRF(d) = sum(1 / (rrf_k + rank_i(d)))
        fused: Dict[str, Dict[str, Any]] = {}
        for hit in dense_hits:
            cid = hit["chunk_id"]
            fused[cid] = {
                "chunk_id": cid,
                "text": hit["text"],
                "page_number": hit["page_number"],
                "chunk_index": hit["chunk_index"],
                "source_file": hit["source_file"],
                "metadata": hit["metadata"],
                "dense_rank": hit["dense_rank"],
                "dense_score": hit["dense_score"],
                "bm25_rank": None,
                "bm25_score": 0.0,
                "rrf_score": 1.0 / (self.rrf_k + hit["dense_rank"]),
            }

        for hit in bm25_hits:
            cid = hit["chunk_id"]
            bm25_contrib = 1.0 / (self.rrf_k + hit["bm25_rank"])
            if cid in fused:
                fused[cid]["bm25_rank"] = hit["bm25_rank"]
                fused[cid]["bm25_score"] = hit["bm25_score"]
                fused[cid]["rrf_score"] += bm25_contrib
            else:
                fused[cid] = {
                    "chunk_id": cid,
                    "text": hit["text"],
                    "page_number": hit["page_number"],
                    "chunk_index": hit["chunk_index"],
                    "source_file": hit["source_file"],
                    "metadata": hit["metadata"],
                    "dense_rank": None,
                    "dense_score": 0.0,
                    "bm25_rank": hit["bm25_rank"],
                    "bm25_score": hit["bm25_score"],
                    "rrf_score": bm25_contrib,
                }

        ranked = sorted(
            fused.values(),
            key=lambda x: (x["rrf_score"], x["dense_score"], x["bm25_score"]),
            reverse=True,
        )[:top_k]

        for rank, item in enumerate(ranked, start=1):
            item["final_rank"] = rank
            item["rrf_score"] = round(item["rrf_score"], 6)

        return RetrievalResult(
            query=query,
            mode="hybrid_rrf",
            top_k=top_k,
            chunks=ranked,
            dense_candidates=dense_hits,
            bm25_candidates=bm25_hits,
        )
