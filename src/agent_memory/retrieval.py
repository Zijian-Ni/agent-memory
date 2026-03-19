"""
Unified retrieval engine for agent-memory.

Hybrid scoring:
    final_score = relevance_weight * relevance
                + recency_weight  * recency
                + importance_weight * importance

Relevance: cosine similarity between query embedding and memory embedding.
Recency:   exponential decay on time since last access.
Importance: normalized importance field from MemoryItem.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import List, Optional, TYPE_CHECKING

from .models import MemoryItem, MemoryStatus, MemoryType, Query, RetrievalResult

if TYPE_CHECKING:
    from .store import MemoryStore
    from .embeddings import EmbeddingProvider
    from .graph import MemoryGraph
    from .decay import DecayEngine

logger = logging.getLogger(__name__)


def _recency_score(last_accessed: datetime, half_life_days: float = 7.0) -> float:
    """
    Exponential recency score.
    Score = exp(-ln(2)/half_life * elapsed_days)
    At half_life_days elapsed, score = 0.5.
    """
    elapsed = (datetime.utcnow() - last_accessed).total_seconds() / 86400.0
    return math.exp(-math.log(2) / max(half_life_days, 0.01) * elapsed)


class RetrievalEngine:
    """
    Hybrid retrieval over all memory types.
    """

    def __init__(
        self,
        store: "MemoryStore",
        embeddings: "EmbeddingProvider",
        graph: "MemoryGraph",
        decay_engine: "DecayEngine",
        config,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.graph = graph
        self.decay_engine = decay_engine
        self.config = config

    def search(self, query: Query) -> List[RetrievalResult]:
        """
        Execute a retrieval query and return scored, ranked results.
        """
        # 1. Candidate gathering: FTS + full scan
        candidates = self._gather_candidates(query)

        # 2. Filter by type and status
        candidates = self._filter(candidates, query)

        if not candidates:
            return []

        # 3. Embed query
        query_vec = self.embeddings.embed(query.text)

        # 4. Score each candidate
        results = []
        for item in candidates:
            result = self._score(item, query_vec, query)
            results.append(result)

        # 5. Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)

        # 6. Top-k
        results = results[: query.top_k]

        # 7. Apply retrieval boost (spaced repetition)
        for result in results:
            self.decay_engine.boost_on_retrieval(result.memory.id)

        return results

    def find_similar(
        self, memory_id: str, top_k: int = 5
    ) -> List[RetrievalResult]:
        """Find memories similar to an existing memory (by embedding)."""
        item = self.store.get(memory_id)
        if item is None:
            return []
        if item.embedding is None:
            embedding = self.embeddings.embed(item.content)
        else:
            embedding = item.embedding

        query = Query(
            text=item.content,
            top_k=top_k + 1,  # +1 to exclude self
        )
        results = self.search(query)
        # Exclude the source memory itself
        return [r for r in results if r.memory.id != memory_id][:top_k]

    def graph_expand(
        self, memory_id: str, depth: int = 2
    ) -> List[MemoryItem]:
        """Return memories connected to a given memory via the graph."""
        related_ids = self.graph.get_related_cluster(memory_id, depth=depth)
        items = []
        for mid in related_ids:
            item = self.store.get(mid)
            if item and item.status == MemoryStatus.ACTIVE:
                items.append(item)
        return items

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _gather_candidates(self, query: Query) -> List[MemoryItem]:
        """Use FTS + full scan to gather candidate items."""
        fts_hits = {m.id: m for m in self.store.fts_search(query.text, limit=query.top_k * 5)}

        # Also scan all active memories for embedding-based retrieval
        all_active = self.store.get_all_active()
        for m in all_active:
            if m.id not in fts_hits:
                fts_hits[m.id] = m

        return list(fts_hits.values())

    def _filter(self, candidates: List[MemoryItem], query: Query) -> List[MemoryItem]:
        out = []
        allowed_statuses = {MemoryStatus.ACTIVE}
        if query.include_archived:
            allowed_statuses.add(MemoryStatus.ARCHIVED)

        for item in candidates:
            if item.status not in allowed_statuses and item.status != "active" and item.status != "archived":
                if item.status not in ("active", "archived"):
                    continue

            status_ok = item.status in ("active",) or (
                query.include_archived and item.status in ("archived",)
            )
            if not status_ok:
                continue

            if item.strength < query.min_strength:
                continue
            if item.importance < query.min_importance:
                continue
            if query.memory_types:
                allowed = [t.value if hasattr(t, "value") else t for t in query.memory_types]
                if item.memory_type not in allowed:
                    continue

            # Custom filters
            skip = False
            for key, val in query.filters.items():
                if getattr(item, key, None) != val:
                    skip = True
                    break
            if skip:
                continue

            out.append(item)
        return out

    def _score(
        self, item: MemoryItem, query_vec: List[float], query: Query
    ) -> RetrievalResult:
        # Relevance
        if item.embedding:
            relevance = self.embeddings.cosine_similarity(query_vec, item.embedding)
        else:
            # Embed on demand and cache
            item_vec = self.embeddings.embed(item.content)
            relevance = self.embeddings.cosine_similarity(query_vec, item_vec)
            # Persist embedding
            self.store.update_fields(item.id, embedding=item_vec)
            item.embedding = item_vec

        # Recency
        recency = _recency_score(item.last_accessed)

        # Importance
        importance = item.importance

        # Weighted combination
        rw = query.relevance_weight
        rcw = query.recency_weight
        iw = query.importance_weight
        total_w = rw + rcw + iw
        if total_w == 0:
            total_w = 1.0

        score = (
            rw * relevance
            + rcw * recency
            + iw * importance
        ) / total_w

        # Boost by memory strength
        score *= (0.5 + 0.5 * item.strength)

        return RetrievalResult(
            memory=item,
            score=score,
            recency_score=recency,
            relevance_score=relevance,
            importance_score=importance,
        )
