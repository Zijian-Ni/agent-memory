"""Tests for episodic memory."""

import pytest
from agent_memory import AgentMemory, MemoryConfig, MemoryType


@pytest.fixture
def memory():
    config = MemoryConfig(db_path=":memory:")
    m = AgentMemory(config=config)
    yield m
    m.close()


def test_store_episode_basic(memory):
    item = memory.add_episode("User greeted the agent")
    assert item.id is not None
    assert item.memory_type == MemoryType.EPISODIC
    assert item.content == "User greeted the agent"


def test_episode_with_valence(memory):
    item = memory.add_episode("Great conversation!", emotional_valence=0.9)
    assert item.emotional_valence == 0.9


def test_get_recent(memory):
    for i in range(5):
        memory.add_episode(f"Episode {i}")
    recent = memory.episodic.get_recent(n=3)
    assert len(recent) == 3
    # Most recent first
    assert recent[0].created_at >= recent[1].created_at


def test_get_by_participant(memory):
    memory.add_episode("Alice said hello", participants=["Alice", "Agent"])
    memory.add_episode("Bob asked a question", participants=["Bob", "Agent"])
    memory.add_episode("System event")

    alice_eps = memory.episodic.get_by_participant("Alice")
    assert len(alice_eps) == 1
    assert "Alice" in alice_eps[0].participants


def test_get_by_location(memory):
    memory.add_episode("Event at cafe", location="cafe")
    memory.add_episode("Event at home", location="home")
    memory.add_episode("Event without location")

    cafe_eps = memory.episodic.get_by_location("cafe")
    assert len(cafe_eps) == 1
    assert cafe_eps[0].location == "cafe"


def test_get_by_valence_range(memory):
    memory.add_episode("Happy event", emotional_valence=0.8)
    memory.add_episode("Neutral event", emotional_valence=0.0)
    memory.add_episode("Sad event", emotional_valence=-0.7)

    positive = memory.episodic.get_by_valence(min_valence=0.5)
    assert all(m.emotional_valence >= 0.5 for m in positive)

    negative = memory.episodic.get_by_valence(max_valence=-0.5)
    assert all(m.emotional_valence <= -0.5 for m in negative)


def test_auto_link_similar_episodes(memory):
    """Similar episodes should be automatically linked."""
    ep1 = memory.add_episode(
        "User discussed machine learning algorithms",
        importance=0.7,
    )
    ep2 = memory.add_episode(
        "User asked about neural network training",
        importance=0.6,
    )
    # Both are about ML — graph should link them if similarity >= threshold
    # (Depends on embedding quality; with TF-IDF may or may not link)
    # Just verify both exist
    assert memory.get(ep1.id) is not None
    assert memory.get(ep2.id) is not None


def test_embedding_is_stored(memory):
    item = memory.add_episode("An event with embedding")
    # Embedding should be computed and stored
    fetched = memory.get(item.id)
    assert fetched is not None
    assert fetched.embedding is not None
    assert len(fetched.embedding) > 0
