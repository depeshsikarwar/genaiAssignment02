"""Step 4: Embed with Sentence Transformers (SBERT), e.g. all-MiniLM-L6-v2."""

from dataclasses import dataclass
import os
import time
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


@dataclass
class EmbeddingStats:
    model_name: str
    num_vectors: int
    embedding_dim: int
    normalized: bool
    elapsed_seconds: float


def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Return a cached SentenceTransformer model instance."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def embed_texts(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
) -> Tuple[np.ndarray, EmbeddingStats]:
    """Generate L2-normalized SBERT embeddings for a list of text chunks."""
    start = time.perf_counter()
    model = get_embedder(model_name)
    if not texts:
        dim = model.get_sentence_embedding_dimension() or 384
        return np.zeros((0, dim), dtype=np.float32), EmbeddingStats(
            model_name=model_name,
            num_vectors=0,
            embedding_dim=dim,
            normalized=True,
            elapsed_seconds=0.0,
        )

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    elapsed = round(time.perf_counter() - start, 3)

    stats = EmbeddingStats(
        model_name=model_name,
        num_vectors=int(vectors.shape[0]),
        embedding_dim=int(vectors.shape[1]),
        normalized=True,
        elapsed_seconds=elapsed,
    )
    return vectors, stats


def embed_query(query: str, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Encode a single query string into an L2-normalized SBERT vector."""
    model = get_embedder(model_name)
    vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return np.asarray(vec, dtype=np.float32)
