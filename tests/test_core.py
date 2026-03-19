"""Tests for AgentMemory core facade."""

import pytest
from agent_memory import AgentMemory, MemoryConfig, MemoryType


@pytest.fixture
def memory():
    config = MemoryConfig(db_path=":memory:", decay_rate=0.1)
    m = AgentMemory(config=config)
    yield m
    m.close()


def test_init(memory):
    assert memory is not None
    assert memory.embeddings is not None
    assert memory.store is not None


def test_remember_and_recall(memory):
    memory.remember("The sky is blue", importance=0.8)
    results = memory.recall("what color is the sky")
    assert len(results) >= 1
    assert any("sky" in r.memory.content.lower() for r in results)


def test_add_episode(memory):
    item = memory.add_episode(
        "User asked about sorting algorithms",
        emotional_valence=0.3,
        participants=["user", "agent"],
        importance=0.7,
    )
    assert item.memory_type == MemoryType.EPISODIC
    assert item.emotional_valence == 0.3
    assert "user" in item.participants


def test_learn_and_use_skill(memory):
    memory.learn_skill("web_search", "Search the web for information", importance=0.6)
    updated = memory.record_skill_outcome("web_search", success=True)
    assert updated is not None
    assert updated.success_count == 1
    assert updated.confidence > 0.5


def test_skill_confidence_decreases_on_failure(memory):
    memory.learn_skill("risky_action", "A risky strategy", importance=0.5)
    for _ in range(3):
        memory.record_skill_outcome("risky_action", success=False)
    skill = memory.procedural.get_skill("risky_action")
    assert skill.confidence < 0.5


def test_recall_returns_sorted_results(memory):
    memory.remember("Python is a programming language", importance=0.9)
    memory.remember("The weather is sunny today", importance=0.2)
    memory.remember("Python lists are mutable", importance=0.8)
    results = memory.recall("Python programming")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_stats(memory):
    memory.remember("fact one")
    memory.add_episode("event one")
    s = memory.stats()
    assert s["total_active"] >= 2
    assert "by_type" in s
    assert "embedding_backend" in s


def test_get_and_forget(memory):
    item = memory.remember("temporary fact")
    assert memory.get(item.id) is not None
    deleted = memory.forget(item.id)
    assert deleted
    assert memory.get(item.id) is None


def test_archive(memory):
    item = memory.remember("archivable fact", importance=0.1)
    memory.archive(item.id)
    archived = memory.get(item.id)
    assert archived is not None
    assert archived.status == "archived"

    # Should not appear in normal recall
    results = memory.recall("archivable fact", include_archived=False)
    ids = [r.memory.id for r in results]
    assert item.id not in ids

    # Should appear if include_archived=True
    results_with_archived = memory.recall("archivable fact", include_archived=True)
    ids_archived = [r.memory.id for r in results_with_archived]
    assert item.id in ids_archived


def test_decay_run(memory):
    memory.remember("old fact")
    archived_count = memory.run_decay()
    # Fresh memory shouldn't be archived immediately
    assert archived_count == 0


def test_context_manager():
    config = MemoryConfig(db_path=":memory:")
    with AgentMemory(config=config) as m:
        m.remember("test fact")
        results = m.recall("test")
        assert len(results) >= 1
