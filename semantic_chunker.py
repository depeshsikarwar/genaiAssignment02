"""Step 3: Semantic Chunking.

Splits cleaned OCR page text into coherent chunks using SBERT sentence embedding
cosine similarity breakpoints, while preserving page_number metadata on every chunk.
"""

from dataclasses import dataclass
import re
from typing import List, Tuple

import numpy as np

from embedder import get_embedder
from text_cleaner import CleanedPage


@dataclass
class DocumentChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    source_file: str
    text: str
    sentence_count: int
    char_count: int
    boundary_similarity: float


@dataclass
class ChunkingStats:
    total_pages: int
    total_sentences: int
    semantic_breakpoints: int
    total_chunks: int
    avg_chunk_chars: float
    similarity_threshold_used: float


def _merge_soft_linebreaks(text: str) -> str:
    """Merge single OCR line breaks inside paragraphs while preserving double newlines."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    merged = [re.sub(r"\s*\n\s*", " ", p) for p in paragraphs]
    return "\n\n".join(merged)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences while respecting abbreviations and paragraph breaks."""
    merged = _merge_soft_linebreaks(text)
    sentences: List[str] = []
    for para in merged.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        # Split after sentence-ending punctuation followed by whitespace + uppercase/digit/quote
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", para)
        for part in parts:
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def semantic_chunk_pages(
    cleaned_pages: List[CleanedPage],
    embedding_model_name: str = "all-MiniLM-L6-v2",
    breakpoint_percentile: float = 25.0,
    min_chars: int = 180,
    max_chars: int = 900,
) -> Tuple[List[DocumentChunk], ChunkingStats]:
    """Chunk cleaned pages semantically using adjacent sentence embedding similarity."""
    model = get_embedder(embedding_model_name)

    all_chunks: List[DocumentChunk] = []
    total_sentences = 0
    total_breakpoints = 0
    thresholds_used: List[float] = []
    global_chunk_idx = 0

    for page in cleaned_pages:
        sentences = _split_sentences(page.cleaned_text)
        total_sentences += len(sentences)
        if not sentences:
            continue

        if len(sentences) == 1:
            text_val = sentences[0]
            chunk_id = f"p{page.page_number:02d}_c{global_chunk_idx:03d}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    page_number=page.page_number,
                    chunk_index=global_chunk_idx,
                    source_file=page.source_file,
                    text=text_val,
                    sentence_count=1,
                    char_count=len(text_val),
                    boundary_similarity=1.0,
                )
            )
            global_chunk_idx += 1
            continue

        sent_embeddings = model.encode(
            sentences,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        # Adjacent cosine similarities
        sims = [
            float(np.dot(sent_embeddings[i], sent_embeddings[i + 1]))
            for i in range(len(sentences) - 1)
        ]

        # Adaptive semantic breakpoint threshold at configured percentile, capped at 0.65
        threshold = float(min(np.percentile(sims, breakpoint_percentile), 0.65))
        thresholds_used.append(threshold)

        current_sents: List[str] = [sentences[0]]
        last_sim = 1.0

        for i in range(len(sims)):
            next_sent = sentences[i + 1]
            sim = sims[i]
            current_text = " ".join(current_sents)
            would_exceed_max = len(current_text) + 1 + len(next_sent) > max_chars
            is_semantic_shift = sim <= threshold and len(current_text) >= min_chars

            if is_semantic_shift or would_exceed_max:
                if is_semantic_shift:
                    total_breakpoints += 1
                chunk_id = f"p{page.page_number:02d}_c{global_chunk_idx:03d}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        chunk_index=global_chunk_idx,
                        source_file=page.source_file,
                        text=current_text,
                        sentence_count=len(current_sents),
                        char_count=len(current_text),
                        boundary_similarity=round(sim, 4),
                    )
                )
                global_chunk_idx += 1
                current_sents = [next_sent]
                last_sim = sim
            else:
                current_sents.append(next_sent)
                last_sim = sim

        if current_sents:
            current_text = " ".join(current_sents)
            chunk_id = f"p{page.page_number:02d}_c{global_chunk_idx:03d}"
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    page_number=page.page_number,
                    chunk_index=global_chunk_idx,
                    source_file=page.source_file,
                    text=current_text,
                    sentence_count=len(current_sents),
                    char_count=len(current_text),
                    boundary_similarity=round(last_sim, 4),
                )
            )
            global_chunk_idx += 1

    avg_chars = round(sum(c.char_count for c in all_chunks) / len(all_chunks), 1) if all_chunks else 0.0
    avg_thresh = round(sum(thresholds_used) / len(thresholds_used), 4) if thresholds_used else 0.0

    stats = ChunkingStats(
        total_pages=len(cleaned_pages),
        total_sentences=total_sentences,
        semantic_breakpoints=total_breakpoints,
        total_chunks=len(all_chunks),
        avg_chunk_chars=avg_chars,
        similarity_threshold_used=avg_thresh,
    )
    return all_chunks, stats
