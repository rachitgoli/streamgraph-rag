"""Local text embeddings: all-MiniLM-L6-v2, 384 dimensions, on CPU. No API, $0.

The processor embeds entity descriptions and retrieval embeds the query. Both
must use the same model, or the distances between them mean nothing.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class MiniLM:
    """Downloads the model (about 90 MB) on first use, then runs offline."""

    def __init__(self, download: bool = True) -> None:
        # Imported here: it takes seconds, and most of the code never needs it.
        from sentence_transformers import SentenceTransformer

        try:
            self.model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
        except OSError:
            if not download:
                raise
            self.model = SentenceTransformer(MODEL_NAME, device="cpu")

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False).tolist()


def to_pgvector(vector: Sequence[float]) -> str:
    """pgvector's text form, for use with a ::vector cast."""
    return "[" + ",".join(f"{x:.8g}" for x in vector) + "]"
