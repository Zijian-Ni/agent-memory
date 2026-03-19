"""
Semantic memory — facts, knowledge, and world model.

Facts are stored as subject-predicate-object triples (inspired by knowledge graphs)
plus free-text content. Deduplication prevents storing the same fact twice.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from .models import MemoryItem, MemoryType, RelationshipType

if TYPE_CHECKING:
    from .store import MemoryStore
    from .embeddings import EmbeddingProvider
    from .graph import MemoryGraph

logger = logging.getLogger(__name__)


class SemanticMemory:
    """Manages semantic (fact-based) memories."""

    def __init__(
        self,
        store: "MemoryStore",
        embeddings: "EmbeddingProvider",
        graph: "MemoryGraph",
        dedup_threshold: float = 0.92,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.graph = graph
        self.dedup_threshold = dedup_threshold

    def store_fact(
        self,
        content: str,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object_: Optional[str] = None,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """
        Store a semantic fact.

        If an identical triple already exists, returns the existing fact.
        If a very similar fact exists (cosine > dedup_threshold), updates it
        instead of creating a duplicate.

        Args:
            content: Free-text description of the fact
            subject: SPO triple subject (e.g. "Paris")
            predicate: SPO triple predicate (e.g. "is_capital_of")
            object_: SPO triple object (e.g. "France")
            importance: Fact importance (0–1)
            metadata: Extra metadata

        Returns:
            The stored (or existing) MemoryItem
        """
        # Check exact SPO match first
        if subject and predicate and object_:
            existing = self.store.get_by_triple(subject, predicate, object_)
            if existing is not None:
                logger.debug(
                    "Semantic dedup: exact triple match %s", existing.id[:8]
                )
                # Boost importance if new fact is more important
                if importance > existing.importance:
                    self.store.update_fields(existing.id, importance=importance)
                    existing.importance = importance
                return existing

        # Embedding-based deduplication
        embedding = self.embeddings.embed(content)
        duplicate = self._find_duplicate(embedding)
        if duplicate is not None:
            logger.debug(
                "Semantic dedup: similar content match %s", duplicate.id[:8]
            )
            if importance > duplicate.importance:
                self.store.update_fields(duplicate.id, importance=importance)
            return duplicate

        item = MemoryItem(
            memory_type=MemoryType.SEMANTIC,
            content=content,
            embedding=embedding,
            subject=subject,
            predicate=predicate,
            object_=object_,
            importance=importance,
            metadata=metadata or {},
        )
        self.store.save(item)
        self.graph.add_memory(item)

        # Auto-link contradicting/supporting facts
        self._link_related_facts(item, embedding)

        logger.debug("Stored semantic fact %s: %.60s...", item.id, content)
        return item

    def query_triple(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object_: Optional[str] = None,
    ) -> List[MemoryItem]:
        """Query facts matching any combination of SPO components."""
        all_facts = self.store.list_all(memory_type=MemoryType.SEMANTIC)
        results = []
        for fact in all_facts:
            if subject and fact.subject != subject:
                continue
            if predicate and fact.predicate != predicate:
                continue
            if object_ and fact.object_ != object_:
                continue
            results.append(fact)
        return results

    def get_all_facts(self) -> List[MemoryItem]:
        return self.store.list_all(memory_type=MemoryType.SEMANTIC)

    def retract_fact(
        self,
        subject: str,
        predicate: str,
        object_: str,
    ) -> bool:
        """Remove a fact by triple."""
        existing = self.store.get_by_triple(subject, predicate, object_)
        if existing:
            return self.store.delete(existing.id)
        return False

    def update_fact(
        self,
        fact_id: str,
        new_content: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[MemoryItem]:
        """Update a semantic fact's content or metadata."""
        item = self.store.get(fact_id)
        if item is None:
            return None
        updates: Dict[str, Any] = {}
        if new_content is not None:
            updates["content"] = new_content
            updates["embedding"] = self.embeddings.embed(new_content)
        updates.update(kwargs)
        if updates:
            self.store.update_fields(fact_id, **updates)
        return self.store.get(fact_id)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _find_duplicate(self, embedding: List[float]) -> Optional[MemoryItem]:
        """Find a sufficiently similar existing semantic fact."""
        all_facts = self.store.list_all(memory_type=MemoryType.SEMANTIC)
        best_sim = 0.0
        best_item = None
        for fact in all_facts:
            if fact.embedding is None:
                continue
            sim = self.embeddings.cosine_similarity(embedding, fact.embedding)
            if sim > best_sim:
                best_sim = sim
                best_item = fact
        if best_sim >= self.dedup_threshold:
            return best_item
        return None

    def _link_related_facts(self, new_item: MemoryItem, new_vec: List[float]) -> None:
        """Link new fact to related/contradicting existing facts."""
        all_facts = self.store.list_all(memory_type=MemoryType.SEMANTIC)
        for fact in all_facts:
            if fact.id == new_item.id or fact.embedding is None:
                continue
            sim = self.embeddings.cosine_similarity(new_vec, fact.embedding)
            if sim >= 0.6:
                rel_type = (
                    RelationshipType.CONTRADICTS
                    if sim < 0.75
                    else RelationshipType.SUPPORTS
                )
                try:
                    self.graph.link_memories(
                        source_id=new_item.id,
                        target_id=fact.id,
                        relationship_type=rel_type,
                        weight=float(sim),
                    )
                except Exception as exc:
                    logger.warning("Fact linking failed: %s", exc)
