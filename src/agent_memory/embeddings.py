"""
Embedding provider with sentence-transformers primary and TF-IDF fallback.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional


class EmbeddingProvider:
    """
    Provides text embeddings using sentence-transformers if available,
    otherwise falls back to a simple TF-IDF cosine vector.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", use_gpu: bool = False) -> None:
        self.model_name = model_name
        self.use_gpu = use_gpu
        self._model = None
        self._use_transformers = False
        self._corpus: List[str] = []
        self._idf: Dict[str, float] = {}
        self._tfidf_fitted = False
        self._try_load_transformers()

    def _try_load_transformers(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            device = "cuda" if self.use_gpu else "cpu"
            self._model = SentenceTransformer(self.model_name, device=device)
            self._use_transformers = True
        except Exception:
            self._use_transformers = False

    @property
    def backend(self) -> str:
        return "sentence-transformers" if self._use_transformers else "tfidf"

    def embed(self, text: str) -> List[float]:
        """Embed a single text string."""
        if self._use_transformers:
            vec = self._model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        else:
            return self._tfidf_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts."""
        if self._use_transformers:
            vecs = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
            return [v.tolist() for v in vecs]
        else:
            return [self._tfidf_embed(t) for t in texts]

    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    # ------------------------------------------------------------------
    # TF-IDF fallback
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _tfidf_embed(self, text: str) -> List[float]:
        """
        Build a TF-IDF vector for text against accumulated corpus.
        The IDF is incrementally updated as new texts arrive.
        """
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * max(len(self._idf), 1)

        # Update IDF with new tokens
        new_tokens = set(tokens) - set(self._idf)
        if new_tokens or not self._tfidf_fitted:
            self._corpus.append(text)
            self._recompute_idf()

        tf = Counter(tokens)
        total = len(tokens)

        vocab = sorted(self._idf)
        vec = []
        for term in vocab:
            tf_val = tf.get(term, 0) / total
            idf_val = self._idf.get(term, 0.0)
            vec.append(tf_val * idf_val)

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def _recompute_idf(self) -> None:
        N = max(len(self._corpus), 1)
        doc_freq: Dict[str, int] = {}
        for doc in self._corpus:
            for term in set(self._tokenize(doc)):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        self._idf = {
            term: math.log((N + 1) / (freq + 1)) + 1.0
            for term, freq in doc_freq.items()
        }
        self._tfidf_fitted = True
