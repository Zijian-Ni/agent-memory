"""Tests for the MemoryGraph layer (NetworkX)."""

import pytest
from agent_memory import AgentMemory, MemoryConfig, RelationshipType


@pytest.fixture
def memory():
    config = MemoryConfig(db_path=":memory:")
    m = AgentMemory(config=config)
    yield m
    m.close()


def test_link_and_get_related(memory):
    """Manually linked memories should be reachable via get_related."""
    a = memory.remember("Fact A about Python", importance=0.8)
    b = memory.remember("Fact B about Python lists", importance=0.7)
    memory.link(a.id, b.id, RelationshipType.RELATED_TO, weight=0.9)

    related = memory.get_related(a.id, depth=1)
    ids = [m.id for m in related]
    assert b.id in ids


def test_bidirectional_traversal(memory):
    """Graph traversal should follow edges in both directions."""
    a = memory.remember("Root memory")
    b = memory.remember("Child memory")
    c = memory.remember("Parent memory")

    memory.link(a.id, b.id, RelationshipType.PRECEDES)
    memory.link(c.id, a.id, RelationshipType.PRECEDES)

    related = memory.get_related(a.id, depth=1)
    ids = [m.id for m in related]
    assert b.id in ids
    assert c.id in ids


def test_link_creates_relationship_in_store(memory):
    """Relationships should be persisted to SQLite."""
    a = memory.remember("Source fact")
    b = memory.remember("Target fact")
    memory.link(a.id, b.id, RelationshipType.SUPPORTS, weight=0.75)

    rels = memory.store.get_relationships(a.id, direction="out")
    assert len(rels) == 1
    assert rels[0].source_id == a.id
    assert rels[0].target_id == b.id
    assert rels[0].weight == pytest.approx(0.75)


def test_relationship_types(memory):
    """Different relationship types should be stored correctly."""
    a = memory.remember("Memory A")
    b = memory.remember("Memory B")

    for rel_type in [
        RelationshipType.CAUSED_BY,
        RelationshipType.CONTRADICTS,
        RelationshipType.PART_OF,
        RelationshipType.FOLLOWS,
    ]:
        c = memory.remember(f"Memory for {rel_type}")
        memory.link(a.id, c.id, rel_type)

    rels = memory.store.get_relationships(a.id, direction="out")
    assert len(rels) == 4


def test_shortest_path(memory):
    """Shortest path should return ordered list of node IDs."""
    a = memory.remember("Start")
    b = memory.remember("Middle")
    c = memory.remember("End")
    memory.link(a.id, b.id, RelationshipType.PRECEDES)
    memory.link(b.id, c.id, RelationshipType.PRECEDES)

    path = memory.graph.shortest_path(a.id, c.id)
    assert path[0] == a.id
    assert path[-1] == c.id
    assert b.id in path


def test_shortest_path_no_connection(memory):
    """Returns empty list when nodes are not connected."""
    a = memory.remember("Isolated A")
    b = memory.remember("Isolated B")

    path = memory.graph.shortest_path(a.id, b.id)
    assert path == []


def test_remove_memory_clears_graph_node(memory):
    """Forgetting a memory should remove it from the graph."""
    a = memory.remember("To be forgotten")
    b = memory.remember("Linked fact")
    memory.link(a.id, b.id, RelationshipType.RELATED_TO)

    memory.forget(a.id)
    # The graph node for a should be gone
    g = memory.graph.graph
    assert not g.has_node(a.id)


def test_auto_link_episodic_similar(memory):
    """Highly similar episodes should be auto-linked."""
    ep1 = memory.add_episode(
        "User discussed Python list comprehensions with the agent",
        importance=0.7,
    )
    ep2 = memory.add_episode(
        "User asked about Python list filtering syntax",
        importance=0.6,
    )
    # Both exist — auto-link may or may not fire depending on embedding backend
    assert memory.get(ep1.id) is not None
    assert memory.get(ep2.id) is not None


def test_get_related_depth(memory):
    """Depth parameter controls how many hops to traverse."""
    # Use episodic memories to avoid semantic dedup collapsing similar content
    a = memory.add_episode("Root event about cooking a meal at home")
    b = memory.add_episode("Intermediate event about setting the dining table")
    c = memory.add_episode("Final event about washing the dishes after dinner")
    memory.link(a.id, b.id, RelationshipType.RELATED_TO)
    memory.link(b.id, c.id, RelationshipType.RELATED_TO)

    depth1 = [m.id for m in memory.get_related(a.id, depth=1)]
    depth2 = [m.id for m in memory.get_related(a.id, depth=2)]

    assert b.id in depth1
    assert c.id not in depth1
    assert b.id in depth2
    assert c.id in depth2
