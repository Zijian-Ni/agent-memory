"""
Episodic memory — events, experiences, and autobiographical sequences.

Episodic memories are tied to specific times and places.
They auto-link to related recent episodes via embedding similarity.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from .models import MemoryItem, MemoryType, RelationshipType

if TYPE_CHECKING:
    from .store import MemoryStore
    from .embeddings import EmbeddingProvider
    from .graph import MemoryGraph

logger = logging.getLogger(__name__)


class EpisodicMemory:
    """Manages episodic (event-based) memories."""

    def __init__(
        self,
        store: "MemoryStore",
        embeddings: "EmbeddingProvider",
        graph: "MemoryGraph",
        auto_link_threshold: float = 0.75,
        auto_link_lookback: int = 10,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.graph = graph
        self.auto_link_threshold = auto_link_threshold
        self.auto_link_lookback = auto_link_lookback

    def store_episode(
        self,
        content: str,
        *,
        emotional_valence: Optional[float] = None,
        participants: Optional[List[str]] = None,
        location: Optional[str] = None,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
        context: Optional[str] = None,
    ) -> MemoryItem:
        """
        Store an episodic memory.

        Args:
            content: Description of the event/experience
            emotional_valence: Emotional tone from -1.0 (negative) to 1.0 (positive)
            participants: List of participant names/IDs involved
            location: Where the episode occurred
            importance: How important this episode is (0–1)
            metadata: Extra key-value data
            context: Optional additional context appended to content for embedding

        Returns:
            The stored MemoryItem
        """
        embed_text = content if context is None else f"{content} {context}"
        embedding = self.embeddings.embed(embed_text)

        item = MemoryItem(
            memory_type=MemoryType.EPISODIC,
            content=content,
            embedding=embedding,
            emotional_valence=emotional_valence,
            participants=participants or [],
            location=location,
            importance=importance,
            metadata=metadata or {},
        )
        self.store.save(item)
        self.graph.add_memory(item)

        # Auto-link to recent related episodes
        self._auto_link(item, embedding)

        logger.debug("Stored episodic memory %s: %.60s...", item.id, content)
        return item

    def get_recent(self, n: int = 10) -> List[MemoryItem]:
        """Return the n most recent episodic memories."""
        items = self.store.list_all(memory_type=MemoryType.EPISODIC)
        items.sort(key=lambda m: m.created_at, reverse=True)
        return items[:n]

    def get_by_participant(self, participant: str) -> List[MemoryItem]:
        """Return all episodes involving a specific participant."""
        all_items = self.store.list_all(memory_type=MemoryType.EPISODIC)
        return [m for m in all_items if participant in (m.participants or [])]

    def get_by_location(self, location: str) -> List[MemoryItem]:
        """Return all episodes at a specific location."""
        all_items = self.store.list_all(memory_type=MemoryType.EPISODIC)
        return [m for m in all_items if m.location == location]

    def get_by_valence(
        self,
        min_valence: float = -1.0,
        max_valence: float = 1.0,
    ) -> List[MemoryItem]:
        """Return episodes within an emotional valence range."""
        all_items = self.store.list_all(memory_type=MemoryType.EPISODIC)
        return [
            m
            for m in all_items
            if m.emotional_valence is not None
            and min_valence <= m.emotional_valence <= max_valence
        ]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _auto_link(self, new_item: MemoryItem, new_vec: List[float]) -> None:
        """Auto-link the new episode to similar recent episodes."""
        recent = self.get_recent(self.auto_link_lookback)
        for existing in recent:
            if existing.id == new_item.id:
                continue
            if existing.embedding is None:
                continue
            sim = self.embeddings.cosine_similarity(new_vec, existing.embedding)
            if sim >= self.auto_link_threshold:
                try:
                    self.graph.link_memories(
                        source_id=new_item.id,
                        target_id=existing.id,
                        relationship_type=RelationshipType.RELATED_TO,
                        weight=float(sim),
                    )
                    logger.debug(
                        "Auto-linked episode %s -> %s (sim=%.3f)",
                        new_item.id[:8], existing.id[:8], sim,
                    )
                except Exception as exc:
                    logger.warning("Auto-link failed: %s", exc)
