"""
Ebbinghaus forgetting curve implementation with spaced repetition effect.

The forgetting curve:
    S(t) = S0 * exp(-k * t / stability)

Where:
    S(t)       = memory strength at time t
    S0         = initial strength (or strength at last retrieval)
    k          = decay rate constant (configured globally)
    t          = time elapsed since last access (in days)
    stability  = individual memory stability (increases with each retrieval)

Retrieval boosts strength and increases stability (spaced repetition).
Memories below `archive_threshold` are archived (not deleted).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    from .store import MemoryStore
    from .config import MemoryConfig

logger = logging.getLogger(__name__)


def ebbinghaus_strength(
    initial_strength: float,
    elapsed_days: float,
    decay_rate: float,
    stability: float = 1.0,
) -> float:
    """
    Compute memory strength using the Ebbinghaus forgetting curve.

    Args:
        initial_strength: Strength at last access (0.0–1.0)
        elapsed_days: Days since last access
        decay_rate: Global decay constant k
        stability: Individual memory stability (1.0 = normal, >1 = resistant to decay)

    Returns:
        Current strength in [0.0, 1.0]
    """
    if elapsed_days <= 0:
        return initial_strength
    exponent = -(decay_rate * elapsed_days) / max(stability, 0.01)
    return initial_strength * math.exp(exponent)


def retrieval_boost(current_strength: float, stability: float) -> Tuple[float, float]:
    """
    Boost strength on retrieval (spaced repetition effect).

    Returns (new_strength, new_stability).
    Stability increases logarithmically with each retrieval — harder to forget
    the more you've recalled it.
    """
    new_strength = min(1.0, current_strength + (1.0 - current_strength) * 0.3)
    new_stability = stability * 1.2  # 20% more stable per retrieval
    return new_strength, new_stability


class DecayEngine:
    """
    Applies time-based decay to all active memories and archives
    those that fall below the configured threshold.
    """

    def __init__(self, store: "MemoryStore", config: "MemoryConfig") -> None:
        self.store = store
        self.config = config

    def run(self) -> int:
        """
        Run a full decay pass over all active memories.

        Returns:
            Number of memories archived as a result of decay.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        rows = self.store.get_active_ids_and_strength()
        updates: List[Tuple[float, str, str]] = []
        archived = 0

        for memory_id, strength, last_accessed_str in rows:
            last_accessed = datetime.fromisoformat(last_accessed_str)
            elapsed_seconds = (now - last_accessed).total_seconds()
            elapsed_days = elapsed_seconds / 86400.0

            # Get stability from metadata (default 1.0)
            item = self.store.get(memory_id)
            if item is None:
                continue
            stability = item.metadata.get("stability", 1.0)
            importance_bonus = item.importance  # important memories decay slower

            effective_decay = self.config.decay_rate * (1.0 - importance_bonus * 0.5)
            new_strength = ebbinghaus_strength(
                strength, elapsed_days, effective_decay, stability
            )

            if new_strength < self.config.archive_threshold:
                updates.append((new_strength, "archived", memory_id))
                archived += 1
                logger.debug("Archiving memory %s (strength=%.4f)", memory_id, new_strength)
            else:
                updates.append((new_strength, "active", memory_id))

        if updates:
            self.store.bulk_update_strength(updates)

        logger.info(
            "Decay pass complete: %d memories updated, %d archived", len(updates), archived
        )
        return archived

    def boost_on_retrieval(self, memory_id: str) -> None:
        """
        Apply retrieval boost to a memory (spaced repetition).
        Call this whenever a memory is accessed.
        """
        item = self.store.get(memory_id)
        if item is None:
            return

        stability = item.metadata.get("stability", 1.0)
        new_strength, new_stability = retrieval_boost(item.strength, stability)

        metadata = dict(item.metadata)
        metadata["stability"] = new_stability

        self.store.update_fields(
            memory_id,
            strength=new_strength,
            last_accessed=datetime.now(timezone.utc).replace(tzinfo=None),
            access_count=item.access_count + 1,
            metadata=metadata,
        )


class ConsolidationEngine:
    """
    Periodic consolidation: merges related episodic memories into
    semantic knowledge (analogous to sleep memory consolidation in humans).
    """

    def __init__(
        self,
        store: "MemoryStore",
        config: "MemoryConfig",
        embedding_provider=None,
    ) -> None:
        self.store = store
        self.config = config
        self.embeddings = embedding_provider

    def run(self) -> int:
        """
        Scan active episodic memories, cluster similar ones, and
        generate consolidated semantic facts.

        Returns:
            Number of consolidations performed.
        """
        from .models import MemoryType, MemoryItem, MemoryStatus

        episodic = self.store.list_all(
            memory_type=MemoryType.EPISODIC, status=MemoryStatus.ACTIVE
        )
        if len(episodic) < self.config.consolidation_min_cluster_size:
            return 0

        if self.embeddings is None:
            return 0

        # Compute embeddings
        contents = [m.content for m in episodic]
        vecs = self.embeddings.embed_batch(contents)

        # Simple greedy clustering by cosine similarity
        visited = set()
        clusters = []
        for i, item in enumerate(episodic):
            if item.id in visited:
                continue
            cluster = [item]
            visited.add(item.id)
            for j, other in enumerate(episodic):
                if other.id in visited:
                    continue
                sim = self.embeddings.cosine_similarity(vecs[i], vecs[j])
                if sim >= self.config.consolidation_similarity_threshold:
                    cluster.append(other)
                    visited.add(other.id)
            if len(cluster) >= self.config.consolidation_min_cluster_size:
                clusters.append(cluster)

        consolidated = 0
        for cluster in clusters:
            self._consolidate_cluster(cluster)
            consolidated += 1

        logger.info("Consolidation complete: %d clusters processed", consolidated)
        return consolidated

    def _consolidate_cluster(self, cluster: List) -> None:
        """Merge a cluster of episodic memories into a semantic fact."""
        from .models import MemoryItem, MemoryType

        # Extract common themes — simplified: join contents
        combined = " | ".join(m.content[:100] for m in cluster)
        avg_importance = sum(m.importance for m in cluster) / len(cluster)

        fact = MemoryItem(
            memory_type=MemoryType.SEMANTIC,
            content=f"[Consolidated from {len(cluster)} episodes] {combined}",
            importance=min(1.0, avg_importance * 1.1),
            metadata={
                "consolidated_from": [m.id for m in cluster],
                "consolidation_count": len(cluster),
                "stability": 1.5,  # consolidated memories are more stable
            },
        )
        self.store.save(fact)

        # Mark source episodes as consolidated
        for item in cluster:
            self.store.update_fields(item.id, status="consolidated")

        logger.debug(
            "Consolidated %d episodic memories into semantic fact %s",
            len(cluster), fact.id,
        )
