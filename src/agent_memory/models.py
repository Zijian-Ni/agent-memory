"""
Pydantic models for agent-memory.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    CONSOLIDATED = "consolidated"


class RelationshipType(str, Enum):
    CAUSED_BY = "caused_by"
    RELATED_TO = "related_to"
    CONTRADICTS = "contradicts"
    SUPPORTS = "supports"
    PART_OF = "part_of"
    PRECEDES = "precedes"
    FOLLOWS = "follows"


def _utcnow() -> datetime:
    """Return a timezone-naive UTC datetime (for backwards compat with existing ISO strings)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class MemoryItem(BaseModel):
    """Core memory unit stored in the memory system."""

    model_config = ConfigDict(use_enum_values=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    memory_type: MemoryType
    content: str
    summary: Optional[str] = None

    # Temporal
    created_at: datetime = Field(default_factory=_utcnow)
    last_accessed: datetime = Field(default_factory=_utcnow)
    access_count: int = 0

    # Strength / decay
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    status: MemoryStatus = MemoryStatus.ACTIVE

    # Embedding (stored as bytes, deserialized on demand)
    embedding: Optional[List[float]] = None

    # Type-specific metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Episodic-specific
    emotional_valence: Optional[float] = None   # -1.0 to 1.0
    participants: List[str] = Field(default_factory=list)
    location: Optional[str] = None

    # Semantic-specific
    subject: Optional[str] = None
    predicate: Optional[str] = None
    object_: Optional[str] = None  # "object" is a Python builtin

    # Procedural-specific
    skill_name: Optional[str] = None
    success_count: int = 0
    failure_count: int = 0
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @property
    def age_seconds(self) -> float:
        return (_utcnow() - self.created_at).total_seconds()

    @property
    def time_since_access_seconds(self) -> float:
        return (_utcnow() - self.last_accessed).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        d = self.model_dump()
        d["created_at"] = self.created_at.isoformat()
        d["last_accessed"] = self.last_accessed.isoformat()
        return d


class MemoryRelationship(BaseModel):
    """Directed relationship between two memory items."""

    model_config = ConfigDict(use_enum_values=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    target_id: str
    relationship_type: RelationshipType
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=_utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Query(BaseModel):
    """A retrieval query."""

    text: str
    memory_types: Optional[List[MemoryType]] = None
    top_k: int = Field(default=5, ge=1, le=100)
    min_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    min_importance: float = Field(default=0.0, ge=0.0, le=1.0)
    recency_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    relevance_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    importance_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    include_archived: bool = False
    filters: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """A single result from retrieval."""

    memory: MemoryItem
    score: float
    recency_score: float
    relevance_score: float
    importance_score: float
