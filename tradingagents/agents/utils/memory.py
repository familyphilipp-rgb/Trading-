"""Long-term memory for agents.

Each agent team keeps a memory of past *situations* (compressed market
context) paired with the *recommendation* / lesson learned afterwards. Before
acting, an agent retrieves the most similar past situations so it can learn
from prior mistakes (the "reflection" mechanism described in the paper).

The original implementation used OpenAI embeddings + ChromaDB. To keep this
project runnable without any embedding API key, we use a pluggable embedder
that prefers ``sentence-transformers`` if installed and otherwise falls back to
a deterministic hashing bag-of-words vectoriser. Both produce numpy vectors we
compare with cosine similarity.
"""

from __future__ import annotations

import hashlib
import re
from typing import List

import numpy as np


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class _HashingEmbedder:
    """Cheap, dependency-free fallback embedder (hashed bag-of-words)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class _SentenceTransformerEmbedder:
    """Higher-quality embedder used when ``sentence-transformers`` is present."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)

    def embed(self, text: str) -> np.ndarray:
        return np.asarray(
            self._model.encode(text, normalize_embeddings=True), dtype=np.float32
        )


def _build_embedder():
    try:
        return _SentenceTransformerEmbedder()
    except Exception:  # noqa: BLE001 - any failure -> fallback
        return _HashingEmbedder()


class FinancialSituationMemory:
    """In-memory similarity store of ``(situation, recommendation)`` pairs."""

    def __init__(self, name: str, config: dict | None = None):
        self.name = name
        self.config = config or {}
        self._embedder = _build_embedder()
        self._situations: List[str] = []
        self._recommendations: List[str] = []
        self._matrix: np.ndarray | None = None

    def add_situations(self, situations_and_advice):
        """Add a list of ``(situation, recommendation)`` tuples."""

        new_vecs = []
        for situation, recommendation in situations_and_advice:
            self._situations.append(situation)
            self._recommendations.append(recommendation)
            new_vecs.append(self._embedder.embed(situation))

        if not new_vecs:
            return

        stacked = np.vstack(new_vecs)
        self._matrix = (
            stacked if self._matrix is None else np.vstack([self._matrix, stacked])
        )

    def save(self, path: str):
        """Persist the stored situations/recommendations to a JSON file."""
        import json
        import os

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "name": self.name,
                    "situations": self._situations,
                    "recommendations": self._recommendations,
                },
                f,
            )

    def load(self, path: str):
        """Load situations/recommendations from disk and re-embed them."""
        import json
        import os

        if not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001
            return
        pairs = list(zip(data.get("situations", []), data.get("recommendations", [])))
        if pairs:
            self.add_situations(pairs)

    def get_memories(self, current_situation: str, n_matches: int = 2):
        """Return up to ``n_matches`` most similar past situations."""

        if self._matrix is None or len(self._situations) == 0:
            return []

        query = self._embedder.embed(current_situation)
        scores = self._matrix @ query  # cosine sim (vectors are normalised)
        top_idx = np.argsort(scores)[::-1][:n_matches]

        return [
            {
                "matched_situation": self._situations[i],
                "recommendation": self._recommendations[i],
                "similarity_score": float(scores[i]),
            }
            for i in top_idx
        ]
