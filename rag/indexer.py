from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .schemas import ClauseChunk


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _lexical_vector(text: str, size: int = 256) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    if not text:
        return vector
    for token in text.split():
        vector[hash(token) % size] += 1.0
    return vector


class DenseIndex:
    def __init__(
        self,
        chunks: Sequence[ClauseChunk],
        vectors: np.ndarray,
        backend: str,
        model_name: str = "",
        model: object | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.vectors = _normalize_vectors(vectors.astype(np.float32))
        self.backend = backend
        self.model_name = model_name
        self.model = model

    def encode_query(self, query: str) -> np.ndarray:
        if self.backend == "embedding" and self.model is not None:
            try:
                return self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
            except Exception:
                pass
        return _normalize_vectors(np.array([_lexical_vector(query)], dtype=np.float32))[0]

    def search(self, query: str, top_k: int = 5) -> List[Tuple[ClauseChunk, float]]:
        query_vector = self.encode_query(query)
        scores = np.dot(self.vectors, query_vector)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[index], float(scores[index])) for index in top_indices]


def build_index(
    chunks: Sequence[ClauseChunk],
    model_name: str = "./local_models/bge-large-zh-v1.5",
    prefer_embeddings: bool = True,
) -> DenseIndex:
    texts = [f"{chunk.title} {chunk.body}" for chunk in chunks]
    if prefer_embeddings:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
            vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            return DenseIndex(chunks=chunks, vectors=vectors, backend="embedding", model_name=model_name, model=model)
        except Exception:
            pass
    vectors = np.array([_lexical_vector(text) for text in texts], dtype=np.float32)
    return DenseIndex(chunks=chunks, vectors=vectors, backend="lexical", model_name="lexical")


def persist_index(index: DenseIndex, output_path: str | Path) -> None:
    payload = {
        "backend": index.backend,
        "model_name": index.model_name,
        "chunks": [chunk.model_dump() for chunk in index.chunks],
        "vectors": index.vectors.tolist(),
    }
    Path(output_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(index_path: str | Path) -> DenseIndex:
    payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
    chunks = [ClauseChunk.model_validate(item) for item in payload["chunks"]]
    vectors = np.array(payload["vectors"], dtype=np.float32)
    return DenseIndex(
        chunks=chunks,
        vectors=vectors,
        backend=payload.get("backend", "lexical"),
        model_name=payload.get("model_name", "lexical"),
    )
