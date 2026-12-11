"""Step 5: Vector Store using ChromaDB."""

from dataclasses import dataclass
import gc
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np

from semantic_chunker import DocumentChunk


@dataclass
class VectorStoreStats:
    persist_dir: str
    collection_name: str
    stored_count: int
    distance_metric: str = "cosine"


class ChromaVectorStore:
    """Persistent ChromaDB vector store for document chunks and metadata."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "scanned_doc_chunks",
    ):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Delete and recreate the collection for a fresh start."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def clear_disk(self) -> None:
        """Reset the collection cleanly via ChromaDB API (avoids unlinking open Rust SQLite handles)."""
        self.reset()

    def upsert_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: np.ndarray,
    ) -> VectorStoreStats:
        """Persist chunks, SBERT embeddings, and page-number metadata into ChromaDB."""
        if not chunks:
            return self.stats()

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                "source_file": str(c.source_file),
                "sentence_count": int(c.sentence_count),
                "char_count": int(c.char_count),
                "boundary_similarity": float(c.boundary_similarity),
            }
            for c in chunks
        ]
        emb_list = embeddings.tolist()

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=emb_list,
            metadatas=metadatas,
        )
        return self.stats()

    def stats(self) -> VectorStoreStats:
        return VectorStoreStats(
            persist_dir=str(self.persist_dir),
            collection_name=self.collection_name,
            stored_count=int(self.collection.count()),
            distance_metric="cosine",
        )

    def count(self) -> int:
        return int(self.collection.count())

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Fetch all stored chunks and metadata from ChromaDB."""
        total = self.collection.count()
        if total == 0:
            return []
        res = self.collection.get(include=["documents", "metadatas"])
        items: List[Dict[str, Any]] = []
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
            items.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "page_number": int(meta.get("page_number", 0)),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "source_file": str(meta.get("source_file", "")),
                    "metadata": meta,
                }
            )
        items.sort(key=lambda x: (x["page_number"], x["chunk_index"]))
        return items

    def query_dense(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Run dense cosine similarity search against ChromaDB."""
        total = self.collection.count()
        if total == 0:
            return []
        n_results = min(top_k, total)
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        results: List[Dict[str, Any]] = []
        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            cosine_sim = max(0.0, 1.0 - float(dist))
            results.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "page_number": int(meta.get("page_number", 0)),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "source_file": str(meta.get("source_file", "")),
                    "dense_rank": rank,
                    "dense_score": round(cosine_sim, 4),
                    "metadata": meta,
                }
            )
        return results
