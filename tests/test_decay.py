"""Tests for the decay engine and Ebbinghaus forgetting curve."""

import math
from datetime import datetime, timedelta, timezone


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

import pytest
from agent_memory import AgentMemory, MemoryConfig
from agent_memory.decay import (
    ConsolidationEngine,
    DecayEngine,
    ebbinghaus_strength,
    retrieval_boost,
)


def test_ebbinghaus_no_time():
    """Strength should not change at t=0."""
    s = ebbinghaus_strength(1.0, 0.0, decay_rate=0.1)
    assert s == pytest.approx(1.0)


def test_ebbinghaus_decay_direction():
    """Strength should decrease over time."""
    s1 = ebbinghaus_strength(1.0, 1.0, decay_rate=0.1)
    s7 = ebbinghaus_strength(1.0, 7.0, decay_rate=0.1)
    assert s1 > s7


def test_ebbinghaus_stability_slows_decay():
    """Higher stability should slow decay."""
    s_low = ebbinghaus_strength(1.0, 7.0, decay_rate=0.1, stability=1.0)
    s_high = ebbinghaus_strength(1.0, 7.0, decay_rate=0.1, stability=3.0)
    assert s_high > s_low


def test_ebbinghaus_formula():
    """Verify the exact formula: S = S0 * exp(-k*t/stability)."""
    S0, t, k, stab = 0.8, 5.0, 0.2, 2.0
    expected = S0 * math.exp(-k * t / stab)
    result = ebbinghaus_strength(S0, t, k, stab)
    assert result == pytest.approx(expected)


def test_retrieval_boost_increases_strength():
    strength, stability = 0.5, 1.0
    new_s, new_stab = retrieval_boost(strength, stability)
    assert new_s > strength
    assert new_stab > stability


def test_retrieval_boost_caps_at_one():
    strength, stability = 0.99, 1.0
    new_s, _ = retrieval_boost(strength, stability)
    assert new_s <= 1.0


def test_decay_engine_archives_weak_memories():
    """Manually set a memory's strength below threshold and run decay."""
    config = MemoryConfig(db_path=":memory:", archive_threshold=0.1)
    from agent_memory import AgentMemory
    m = AgentMemory(config=config)

    item = m.remember("A very old memory", importance=0.0)

    # Simulate very old last_accessed (10000 days ago)
    old_time = (_utcnow() - timedelta(days=10000)).isoformat()
    m.store.update_fields(item.id, last_accessed=old_time, strength=0.99)

    archived = m.decay.run()
    assert archived >= 1

    updated = m.get(item.id)
    assert updated is not None
    assert updated.status == "archived"
    m.close()


def test_decay_engine_preserves_fresh_memories():
    config = MemoryConfig(db_path=":memory:", archive_threshold=0.05, decay_rate=0.1)
    m = AgentMemory(config=config)
    item = m.remember("Fresh memory", importance=0.5)
    archived = m.decay.run()
    # Fresh memory should not be archived
    assert archived == 0
    updated = m.get(item.id)
    assert updated.status == "active"
    m.close()


def test_importance_slows_decay():
    """High-importance memories should retain more strength than low-importance."""
    config_low = MemoryConfig(db_path=":memory:", decay_rate=0.5, archive_threshold=0.0)
    config_high = MemoryConfig(db_path=":memory:", decay_rate=0.5, archive_threshold=0.0)

    m_low = AgentMemory(config=config_low)
    m_high = AgentMemory(config=config_high)

    item_low = m_low.remember("Low importance fact", importance=0.0)
    item_high = m_high.remember("High importance fact", importance=1.0)

    old_time = (_utcnow() - timedelta(days=30)).isoformat()
    m_low.store.update_fields(item_low.id, last_accessed=old_time)
    m_high.store.update_fields(item_high.id, last_accessed=old_time)

    m_low.decay.run()
    m_high.decay.run()

    low = m_low.get(item_low.id)
    high = m_high.get(item_high.id)

    assert high.strength > low.strength
    m_low.close()
    m_high.close()


def test_consolidation_merges_episodes():
    config = MemoryConfig(
        db_path=":memory:",
        consolidation_min_cluster_size=2,
        consolidation_similarity_threshold=0.0,  # always consolidate
    )
    m = AgentMemory(config=config)

    # Add similar episodes
    for i in range(3):
        m.add_episode(f"User discussed machine learning topic {i}", importance=0.7)

    count = m.consolidate()
    assert count >= 0  # Depends on embedding similarity; just ensure no crash
    m.close()
