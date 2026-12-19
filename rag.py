"""The RAG core: chunk text, embed chunks, store them in FAISS, retrieve by similarity."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

import faiss
import numpy as np

EMBED_MODEL = "all-MiniLM-L6-v2"


@dataclass
class Chunk:
    text: str
    paper_id: str
    paper_title: str
    idx: int  # position of this chunk inside its paper


@lru_cache(maxsize=1)
def _embedder():
    # imported lazily so the model only loads once it is actually needed
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def _embed(texts: List[str]) -> np.ndarray:
    vecs = _embedder().encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype="float32")


def chunk_text(text: str, chunk_words: int = 220, overlap: int = 40) -> List[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks: List[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if len(piece) < 30 and chunks:
            break  # skip a tiny leftover tail
        chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


class PaperIndex:
    """One FAISS index holding chunks from every loaded paper."""

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self.paper_ids: set = set()

    def add_paper(self, paper_id: str, title: str, text: str) -> int:
        if paper_id in self.paper_ids:
            return 0
        pieces = chunk_text(text)
        if not pieces:
            return 0
        vecs = _embed(pieces)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])  # cosine sim (vectors are normalized)
        self.index.add(vecs)
        for i, piece in enumerate(pieces):
            self.chunks.append(Chunk(piece, paper_id, title, i))
        self.paper_ids.add(paper_id)
        return len(pieces)

    def search(
        self, query: str, k: int = 5, paper_id: Optional[str] = None
    ) -> List[Tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        qv = _embed([query])
        # flat index is exact and small here, so searching everything then filtering is fine
        n = len(self.chunks) if paper_id else min(k, len(self.chunks))
        scores, ids = self.index.search(qv, n)
        hits: List[Tuple[Chunk, float]] = []
        for score, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            chunk = self.chunks[i]
            if paper_id and chunk.paper_id != paper_id:
                continue
            hits.append((chunk, float(score)))
            if len(hits) >= k:
                break
        return hits
