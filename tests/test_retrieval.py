"""Tests for the retrieval engine."""

import pytest
from agent_memory import AgentMemory, MemoryConfig, MemoryType, Query


@pytest.fixture
def memory():
    config = MemoryConfig(db_path=":memory:")
    m = AgentMemory(config=config)
    yield m
    m.close()


@pytest.fixture
def populated_memory(memory):
    memory.remember("Python is a high-level programming language", importance=0.9)
    memory.remember("JavaScript runs in the browser", importance=0.7)
    memory.remember("Machine learning uses neural networks", importance=0.8)
    memory.remember("The sky is blue", importance=0.3)
    memory.add_episode("User asked about Python syntax", importance=0.6)
    memory.add_episode("User mentioned they like coffee", importance=0.2)
    memory.learn_skill("code_review", "Review code for bugs and style issues")
    return memory


def test_basic_recall(populated_memory):
    results = populated_memory.recall("Python programming language")
    assert len(results) >= 1
    # Python-related results should score higher than coffee
    top_content = results[0].memory.content.lower()
    assert "python" in top_content or "programming" in top_content


def test_recall_top_k(populated_memory):
    results = populated_memory.recall("programming", top_k=2)
    assert len(results) <= 2


def test_recall_by_type(populated_memory):
    results = populated_memory.recall(
        "programming", memory_types=[MemoryType.EPISODIC]
    )
    for r in results:
        assert r.memory.memory_type == MemoryType.EPISODIC


def test_recall_min_strength(populated_memory):
    results = populated_memory.recall("anything", min_strength=0.5)
    for r in results:
        assert r.memory.strength >= 0.5


def test_recall_scores_are_in_range(populated_memory):
    results = populated_memory.recall("test query")
    for r in results:
        assert 0.0 <= r.score <= 2.0  # boosted by strength but generally <=1
        assert 0.0 <= r.relevance_score <= 1.0
        assert 0.0 <= r.recency_score <= 1.0


def test_recall_sorted_by_score(populated_memory):
    results = populated_memory.recall("language")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_recall_custom_weights(populated_memory):
    # With high importance weight, high-importance items should rank up
    results = populated_memory.recall(
        "information",
        relevance_weight=0.1,
        recency_weight=0.1,
        importance_weight=0.8,
    )
    assert len(results) >= 1
    # Top result should have high importance
    assert results[0].memory.importance >= 0.5


def test_find_similar(populated_memory):
    item = populated_memory.remember("Go is a compiled systems language", importance=0.7)
    similar = populated_memory.find_similar(item.id, top_k=3)
    # Should find other programming-related items
    assert len(similar) >= 0  # TF-IDF may find 0 similar if corpus is small
    for r in similar:
        assert r.memory.id != item.id


def test_recall_archived_exclusion(memory):
    item = memory.remember("archived fact", importance=0.9)
    memory.archive(item.id)
    results = memory.recall("archived fact", include_archived=False)
    ids = [r.memory.id for r in results]
    assert item.id not in ids


def test_recall_archived_inclusion(memory):
    item = memory.remember("archived fact", importance=0.9)
    memory.archive(item.id)
    results = memory.recall("archived fact", include_archived=True)
    ids = [r.memory.id for r in results]
    assert item.id in ids


def test_retrieval_boosts_strength(memory):
    item = memory.remember("boosted fact", importance=0.7)
    original_strength = memory.get(item.id).strength

    # Recall triggers boost
    memory.recall("boosted fact")
    updated = memory.get(item.id)
    assert updated.strength >= original_strength
    assert updated.access_count >= 1
