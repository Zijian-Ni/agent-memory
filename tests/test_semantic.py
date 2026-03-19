"""Tests for semantic memory."""

import pytest
from agent_memory import AgentMemory, MemoryConfig, MemoryType


@pytest.fixture
def memory():
    config = MemoryConfig(db_path=":memory:", semantic_dedup_threshold=0.92)
    m = AgentMemory(config=config)
    yield m
    m.close()


def test_store_fact_basic(memory):
    item = memory.remember("The Earth orbits the Sun")
    assert item.memory_type == MemoryType.SEMANTIC
    assert "Earth" in item.content


def test_store_fact_with_triple(memory):
    item = memory.remember(
        "Paris is the capital of France",
        subject="Paris",
        predicate="is_capital_of",
        object_="France",
    )
    assert item.subject == "Paris"
    assert item.predicate == "is_capital_of"
    assert item.object_ == "France"


def test_exact_triple_deduplication(memory):
    item1 = memory.remember(
        "Paris is the capital of France",
        subject="Paris",
        predicate="is_capital_of",
        object_="France",
    )
    item2 = memory.remember(
        "Paris is the capital of France",
        subject="Paris",
        predicate="is_capital_of",
        object_="France",
        importance=0.9,
    )
    # Should return the same item
    assert item1.id == item2.id
    # Importance should be updated to the higher value
    updated = memory.get(item1.id)
    assert updated.importance == pytest.approx(0.9, abs=0.01)


def test_query_triple(memory):
    memory.remember(
        "Paris is the capital of France",
        subject="Paris",
        predicate="is_capital_of",
        object_="France",
    )
    memory.remember(
        "Berlin is the capital of Germany",
        subject="Berlin",
        predicate="is_capital_of",
        object_="Germany",
    )
    memory.remember(
        "Python is a programming language",
        subject="Python",
        predicate="is_a",
        object_="programming language",
    )

    capitals = memory.semantic.query_triple(predicate="is_capital_of")
    assert len(capitals) == 2

    berlin_facts = memory.semantic.query_triple(subject="Berlin")
    assert len(berlin_facts) == 1
    assert berlin_facts[0].object_ == "Germany"


def test_retract_fact(memory):
    memory.remember(
        "Earth is flat",
        subject="Earth",
        predicate="shape",
        object_="flat",
    )
    removed = memory.semantic.retract_fact("Earth", "shape", "flat")
    assert removed
    remaining = memory.semantic.query_triple(subject="Earth", predicate="shape")
    assert len(remaining) == 0


def test_update_fact(memory):
    item = memory.remember("Initial content", importance=0.3)
    updated = memory.semantic.update_fact(item.id, new_content="Updated content", importance=0.8)
    assert updated is not None
    assert updated.content == "Updated content"
    assert updated.importance == pytest.approx(0.8, abs=0.01)


def test_get_all_facts(memory):
    # Use SPO triples so deduplication does not collapse dissimilar facts
    memory.remember(
        "The Python programming language was designed for readability",
        subject="Python",
        predicate="designed_for",
        object_="readability",
    )
    memory.remember(
        "The Eiffel Tower is located in Paris France",
        subject="Eiffel Tower",
        predicate="located_in",
        object_="Paris",
    )
    memory.add_episode("User started a new conversation")  # Should not appear in semantic facts
    facts = memory.semantic.get_all_facts()
    assert len(facts) == 2
    for fact in facts:
        assert fact.memory_type == MemoryType.SEMANTIC
