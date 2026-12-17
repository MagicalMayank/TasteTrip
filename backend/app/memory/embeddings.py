"""sentence-transformers all-MiniLM-L6-v2 embedder (lazy, cached, CPU by default)."""
from __future__ import annotations

import threading
from typing import Any

_model_lock = threading.Lock()
_models: dict[str, Any] = {}


class Embedder:
    """Thin wrapper around a SentenceTransformer model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        with _model_lock:
            if self._model is None:
                key = f"{self.model_name}|{self.device}"
                if key not in _models:
                    from sentence_transformers import SentenceTransformer  # lazy: heavy import

                    _models[key] = SentenceTransformer(self.model_name, device=self.device)
                self._model = _models[key]
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(map(float, v)) for v in vectors]

    def encode_one(self, text: str) -> list[float]:
        return self.encode([text])[0]


def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    return Embedder(model_name)
