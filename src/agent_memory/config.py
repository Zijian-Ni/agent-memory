"""
Configuration for agent-memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class MemoryConfig(BaseModel):
    """Global configuration for the AgentMemory system."""

    # Storage
    db_path: str = ":memory:"
    """SQLite database path. Use ':memory:' for in-memory (testing)."""

    # Decay parameters
    decay_rate: float = Field(default=0.1, ge=0.0)
    """Ebbinghaus decay rate constant (k). Higher = faster forgetting."""

    archive_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    """Memories with strength below this are archived (not deleted)."""

    consolidation_min_cluster_size: int = Field(default=3, ge=2)
    """Minimum number of related episodic memories to trigger consolidation."""

    consolidation_similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    """Cosine similarity threshold to consider two memories related for consolidation."""

    # Retrieval
    default_top_k: int = Field(default=5, ge=1)
    recency_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    relevance_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    importance_weight: float = Field(default=0.2, ge=0.0, le=1.0)

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    """sentence-transformers model name. Falls back to TF-IDF if unavailable."""

    use_gpu: bool = False

    # Graph
    max_graph_edges_per_node: int = 50
    """Prune oldest/weakest edges beyond this per node."""

    # Deduplication
    semantic_dedup_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    """Similarity above which two semantic facts are considered duplicates."""

    model_config = ConfigDict(validate_assignment=True)
