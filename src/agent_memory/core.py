"""
AgentMemory — the main facade for the agent-memory library.

All public operations go through this class. It wires together all subsystems:
store, embeddings, graph, decay, retrieval, episodic, semantic, procedural.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .config import MemoryConfig
from .decay import ConsolidationEngine, DecayEngine
from .embeddings import EmbeddingProvider
from .episodic import EpisodicMemory
from .graph import MemoryGraph
from .models import (
    MemoryItem,
    MemoryStatus,
    MemoryType,
    Query,
    RelationshipType,
    RetrievalResult,
)
from .procedural import ProceduralMemory
from .retrieval import RetrievalEngine
from .semantic import SemanticMemory
from .store import MemoryStore

logger = logging.getLogger(__name__)


class AgentMemory:
    """
    Human-like memory system for AI agents.

    Provides episodic, semantic, and procedural memory with:
    - Time-based decay (Ebbinghaus forgetting curve)
    - Graph relationships between memories
    - Hybrid retrieval (relevance × recency × importance)
    - Spaced repetition effect on retrieval
    - Periodic consolidation of episodic → semantic knowledge

    Example::

        from agent_memory import AgentMemory

        memory = AgentMemory()
        memory.remember("The user prefers Python over JavaScript")
        memory.add_episode("User asked about sorting algorithms", importance=0.7)

        results = memory.recall("programming language preferences")
        for r in results:
            print(r.memory.content, r.score)
    """

    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self.config = config or MemoryConfig()

        # Core storage
        self.store = MemoryStore(db_path=self.config.db_path)

        # Embedding provider (sentence-transformers or TF-IDF fallback)
        self.embeddings = EmbeddingProvider(
            model_name=self.config.embedding_model,
            use_gpu=self.config.use_gpu,
        )
        logger.info("Embedding backend: %s", self.embeddings.backend)

        # Graph layer
        self.graph = MemoryGraph(
            store=self.store,
            max_edges_per_node=self.config.max_graph_edges_per_node,
        )

        # Decay engine
        self.decay = DecayEngine(store=self.store, config=self.config)

        # Retrieval engine
        self.retrieval = RetrievalEngine(
            store=self.store,
            embeddings=self.embeddings,
            graph=self.graph,
            decay_engine=self.decay,
            config=self.config,
        )

        # Memory type subsystems
        self.episodic = EpisodicMemory(
            store=self.store,
            embeddings=self.embeddings,
            graph=self.graph,
        )
        self.semantic = SemanticMemory(
            store=self.store,
            embeddings=self.embeddings,
            graph=self.graph,
            dedup_threshold=self.config.semantic_dedup_threshold,
        )
        self.procedural = ProceduralMemory(
            store=self.store,
            embeddings=self.embeddings,
            graph=self.graph,
        )

        # Consolidation engine
        self.consolidation = ConsolidationEngine(
            store=self.store,
            config=self.config,
            embedding_provider=self.embeddings,
        )

    # ------------------------------------------------------------------
    # High-level convenience API
    # ------------------------------------------------------------------

    def remember(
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
        Store a semantic fact (short, declarative knowledge).

        This is the simplest way to add knowledge to the agent's memory.
        For richer episodic storage, use ``add_episode()``.

        Returns:
            The stored MemoryItem
        """
        return self.semantic.store_fact(
            content,
            subject=subject,
            predicate=predicate,
            object_=object_,
            importance=importance,
            metadata=metadata,
        )

    def add_episode(
        self,
        content: str,
        *,
        emotional_valence: Optional[float] = None,
        participants: Optional[List[str]] = None,
        location: Optional[str] = None,
        importance: float = 0.5,
        context: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """
        Store an episodic memory (event, experience, conversation turn).

        Args:
            content: What happened
            emotional_valence: Emotional tone (-1.0 negative → 1.0 positive)
            participants: Who was involved
            location: Where it happened
            importance: How important this episode is
            context: Additional context for embedding (not stored separately)
            metadata: Extra key-value pairs

        Returns:
            The stored MemoryItem
        """
        return self.episodic.store_episode(
            content,
            emotional_valence=emotional_valence,
            participants=participants,
            location=location,
            importance=importance,
            context=context,
            metadata=metadata,
        )

    def learn_skill(
        self,
        skill_name: str,
        description: str,
        *,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """
        Register a procedural skill/strategy.

        Args:
            skill_name: Short unique identifier (e.g. "use_calculator")
            description: How and when to use this skill
            importance: Initial importance

        Returns:
            The stored MemoryItem
        """
        return self.procedural.store_skill(
            skill_name, description, importance=importance, metadata=metadata
        )

    def record_skill_outcome(
        self,
        skill_name: str,
        success: bool,
        context: Optional[str] = None,
    ) -> Optional[MemoryItem]:
        """
        Update a skill's confidence based on success or failure.

        Args:
            skill_name: The skill that was used
            success: Whether the skill worked
            context: Optional description of the situation

        Returns:
            Updated MemoryItem
        """
        return self.procedural.record_outcome(skill_name, success, context=context)

    def recall(
        self,
        query: str,
        *,
        top_k: int = 5,
        memory_types: Optional[List[MemoryType]] = None,
        min_strength: float = 0.0,
        recency_weight: Optional[float] = None,
        relevance_weight: Optional[float] = None,
        importance_weight: Optional[float] = None,
        include_archived: bool = False,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """
        Search memory using hybrid scoring (relevance + recency + importance).

        Args:
            query: Natural language query
            top_k: Maximum results to return
            memory_types: Filter to specific memory types (None = all)
            min_strength: Only return memories above this strength
            recency_weight: Override default recency weight
            relevance_weight: Override default relevance weight
            importance_weight: Override default importance weight
            include_archived: Whether to include archived memories
            filters: Additional field-level filters

        Returns:
            List of RetrievalResult sorted by score descending
        """
        q = Query(
            text=query,
            top_k=top_k,
            memory_types=memory_types,
            min_strength=min_strength,
            recency_weight=recency_weight or self.config.recency_weight,
            relevance_weight=relevance_weight or self.config.relevance_weight,
            importance_weight=importance_weight or self.config.importance_weight,
            include_archived=include_archived,
            filters=filters or {},
        )
        return self.retrieval.search(q)

    def find_similar(self, memory_id: str, top_k: int = 5) -> List[RetrievalResult]:
        """Find memories similar to an existing one."""
        return self.retrieval.find_similar(memory_id, top_k=top_k)

    def get_related(self, memory_id: str, depth: int = 2) -> List[MemoryItem]:
        """Return all graph-connected memories within `depth` hops."""
        return self.retrieval.graph_expand(memory_id, depth=depth)

    def link(
        self,
        source_id: str,
        target_id: str,
        relationship: RelationshipType,
        weight: float = 1.0,
    ) -> None:
        """Manually create a relationship between two memories."""
        self.graph.link_memories(source_id, target_id, relationship, weight=weight)

    def forget(self, memory_id: str) -> bool:
        """Hard-delete a memory by ID."""
        self.graph.remove_memory(memory_id)
        return self.store.delete(memory_id)

    def archive(self, memory_id: str) -> bool:
        """Archive a memory (soft-delete; retrievable with include_archived=True)."""
        return self.store.update_fields(memory_id, status="archived")

    def run_decay(self) -> int:
        """
        Apply time-based decay to all memories.
        Call this periodically (e.g. once per session).

        Returns:
            Number of memories archived due to decay
        """
        return self.decay.run()

    def consolidate(self) -> int:
        """
        Run memory consolidation (episodic → semantic).
        Similar episodes are merged into semantic facts.

        Returns:
            Number of consolidation clusters processed
        """
        return self.consolidation.run()

    def get_all(
        self, memory_type: Optional[MemoryType] = None
    ) -> List[MemoryItem]:
        """Return all active memories, optionally filtered by type."""
        return self.store.list_all(memory_type=memory_type)

    def get(self, memory_id: str) -> Optional[MemoryItem]:
        """Retrieve a memory by ID."""
        return self.store.get(memory_id)

    def stats(self) -> Dict[str, Any]:
        """Return memory system statistics."""
        all_items = self.store.list_all()
        archived = self.store.list_all(status=MemoryStatus.ARCHIVED)
        type_counts: Dict[str, int] = {}
        for item in all_items:
            key = item.memory_type
            type_counts[key] = type_counts.get(key, 0) + 1

        avg_strength = (
            sum(m.strength for m in all_items) / len(all_items)
            if all_items
            else 0.0
        )
        avg_importance = (
            sum(m.importance for m in all_items) / len(all_items)
            if all_items
            else 0.0
        )

        return {
            "total_active": len(all_items),
            "total_archived": len(archived),
            "by_type": type_counts,
            "avg_strength": round(avg_strength, 4),
            "avg_importance": round(avg_importance, 4),
            "embedding_backend": self.embeddings.backend,
        }

    def close(self) -> None:
        """Close the database connection."""
        self.store.close()

    def __enter__(self) -> "AgentMemory":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
