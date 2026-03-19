"""
Procedural memory — learned skills, strategies, and behavioral patterns.

Procedural memories track how well an agent performs certain tasks.
Each skill has a confidence score that updates based on success/failure.
Uses a Bayesian-inspired update rule: confidence = successes / (successes + failures + smoothing).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from .models import MemoryItem, MemoryType

if TYPE_CHECKING:
    from .store import MemoryStore
    from .embeddings import EmbeddingProvider
    from .graph import MemoryGraph

logger = logging.getLogger(__name__)

_SMOOTHING = 2.0  # Laplace smoothing to avoid 0 or 1 confidence on sparse data


class ProceduralMemory:
    """Manages procedural (skill-based) memories."""

    def __init__(
        self,
        store: "MemoryStore",
        embeddings: "EmbeddingProvider",
        graph: "MemoryGraph",
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.graph = graph

    def store_skill(
        self,
        skill_name: str,
        description: str,
        *,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """
        Register a new skill/strategy.

        Args:
            skill_name: Short unique name for the skill (e.g. "web_search")
            description: Natural language description of how/when to use it
            importance: Initial importance score
            metadata: Extra metadata

        Returns:
            The stored MemoryItem
        """
        existing = self.get_skill(skill_name)
        if existing is not None:
            logger.debug("Skill %s already exists, returning existing", skill_name)
            return existing

        embedding = self.embeddings.embed(f"{skill_name}: {description}")
        item = MemoryItem(
            memory_type=MemoryType.PROCEDURAL,
            content=description,
            embedding=embedding,
            skill_name=skill_name,
            success_count=0,
            failure_count=0,
            confidence=0.5,
            importance=importance,
            metadata=metadata or {},
        )
        self.store.save(item)
        self.graph.add_memory(item)
        logger.debug("Stored procedural skill %s (%s)", skill_name, item.id[:8])
        return item

    def record_outcome(
        self,
        skill_name: str,
        success: bool,
        context: Optional[str] = None,
        outcome_weight: float = 1.0,
    ) -> Optional[MemoryItem]:
        """
        Update a skill's confidence based on a success or failure.

        Args:
            skill_name: The skill that was exercised
            success: Whether the outcome was successful
            context: Optional context for this specific outcome
            outcome_weight: How much this outcome counts (0–1); partial successes < 1

        Returns:
            Updated MemoryItem or None if skill not found
        """
        item = self.get_skill(skill_name)
        if item is None:
            logger.warning("Skill %s not found; creating with outcome", skill_name)
            item = self.store_skill(
                skill_name,
                context or skill_name,
                importance=0.4,
            )

        if success:
            new_success = item.success_count + outcome_weight
            new_failure = item.failure_count
        else:
            new_success = item.success_count
            new_failure = item.failure_count + outcome_weight

        # Bayesian confidence update with Laplace smoothing
        new_confidence = (new_success + _SMOOTHING / 2) / (
            new_success + new_failure + _SMOOTHING
        )

        # Importance grows as a skill is exercised more
        exercise_count = new_success + new_failure
        new_importance = min(1.0, item.importance + 0.01 * exercise_count ** 0.5)

        self.store.update_fields(
            item.id,
            success_count=new_success,
            failure_count=new_failure,
            confidence=new_confidence,
            importance=new_importance,
        )

        logger.debug(
            "Skill %s: success=%s, confidence=%.3f -> %.3f",
            skill_name, success, item.confidence, new_confidence,
        )
        return self.store.get(item.id)

    def get_skill(self, skill_name: str) -> Optional[MemoryItem]:
        """Retrieve a skill by name."""
        items = self.store.get_by_skill(skill_name)
        return items[0] if items else None

    def get_all_skills(self) -> List[MemoryItem]:
        """Return all procedural memories."""
        return self.store.list_all(memory_type=MemoryType.PROCEDURAL)

    def get_best_skills(self, n: int = 5) -> List[MemoryItem]:
        """Return top-n skills by confidence."""
        skills = self.get_all_skills()
        skills.sort(key=lambda s: s.confidence, reverse=True)
        return skills[:n]

    def get_skill_confidence(self, skill_name: str) -> float:
        """Quick accessor for a skill's confidence score. Returns 0.5 if unknown."""
        item = self.get_skill(skill_name)
        return item.confidence if item else 0.5

    def find_applicable_skills(
        self, situation_description: str, top_k: int = 3
    ) -> List[MemoryItem]:
        """
        Find skills most relevant to a given situation using embedding similarity.
        Scores are weighted by confidence (more confident = more applicable).
        """
        query_vec = self.embeddings.embed(situation_description)
        all_skills = self.get_all_skills()

        scored = []
        for skill in all_skills:
            if skill.embedding is None:
                skill_vec = self.embeddings.embed(
                    f"{skill.skill_name}: {skill.content}"
                )
            else:
                skill_vec = skill.embedding
            sim = self.embeddings.cosine_similarity(query_vec, skill_vec)
            # Blend similarity with confidence
            score = 0.6 * sim + 0.4 * skill.confidence
            scored.append((score, skill))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [skill for _, skill in scored[:top_k]]
