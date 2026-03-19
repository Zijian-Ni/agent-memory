"""
agent-memory: Human-like memory for AI agents.

Provides episodic, semantic, and procedural memory with time-based decay,
graph relationships, and intelligent retrieval.
"""

from .config import MemoryConfig
from .core import AgentMemory
from .models import (
    MemoryItem,
    MemoryRelationship,
    MemoryStatus,
    MemoryType,
    Query,
    RelationshipType,
    RetrievalResult,
)

__version__ = "0.1.0"
__author__ = "Zijian Ni"
__license__ = "MIT"

__all__ = [
    "AgentMemory",
    "MemoryConfig",
    "MemoryItem",
    "MemoryRelationship",
    "MemoryStatus",
    "MemoryType",
    "Query",
    "RelationshipType",
    "RetrievalResult",
]
