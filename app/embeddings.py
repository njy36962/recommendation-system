import asyncio
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding


def _normalize(vec: np.ndarray) -> tuple[float, ...]:
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return tuple(vec.astype(np.float32).tolist())


class Embedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self._embed_cached = lru_cache(maxsize=4096)(self._embed_uncached)

    def _embed_uncached(self, text: str) -> tuple[float, ...]:
        vec = next(self._model.embed([text]))
        return _normalize(vec)

    async def embed(self, text: str) -> list[float]:
        # Offload synchronous ONNX inference so RabbitMQ heartbeats never stall.
        return list(await asyncio.to_thread(self._embed_cached, text))

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        matrix = np.vstack(list(self._model.embed(list(texts)))).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return matrix / norms
