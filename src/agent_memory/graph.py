"""
NetworkX relationship graph for agent-memory.

Memories are nodes; relationships are directed weighted edges.
Supports graph traversal queries like "find all memories caused by X".
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

from .models import MemoryItem, MemoryRelationship, RelationshipType

if TYPE_CHECKING:
    from .store import MemoryStore

logger = logging.getLogger(__name__)


class MemoryGraph:
    """
    In-memory NetworkX DiGraph that mirrors relationship data stored in SQLite.
    Loaded lazily from the store and kept in sync on writes.
    """

    def __init__(self, store: "MemoryStore", max_edges_per_node: int = 50) -> None:
        self.store = store
        self.max_edges_per_node = max_edges_per_node
        self._graph = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if not HAS_NETWORKX:
            raise ImportError(
                "networkx is required for graph features. Install it with: pip install networkx"
            )
        if not self._loaded:
            self._rebuild()

    def _rebuild(self) -> None:
        if not HAS_NETWORKX:
            return
        import networkx as nx
        self._graph = nx.DiGraph()
        # Load all memories as nodes
        for item in self.store.get_all_active():
            self._graph.add_node(
                item.id,
                memory_type=item.memory_type,
                importance=item.importance,
                strength=item.strength,
            )
        # Load all relationships as edges — we re-query from DB
        # (simplified: scan via store's relationship table)
        conn = self.store._connect()
        rows = conn.execute("SELECT * FROM relationships").fetchall()
        for row in rows:
            self._graph.add_edge(
                row["source_id"],
                row["target_id"],
                rel_id=row["id"],
                relationship_type=row["relationship_type"],
                weight=row["weight"],
            )
        self._loaded = True

    @property
    def graph(self):
        self._ensure_loaded()
        return self._graph

    def add_memory(self, item: MemoryItem) -> None:
        """Add a memory node to the graph."""
        if not HAS_NETWORKX or not self._loaded:
            return
        self._graph.add_node(
            item.id,
            memory_type=item.memory_type,
            importance=item.importance,
            strength=item.strength,
        )

    def remove_memory(self, memory_id: str) -> None:
        """Remove a memory node and all its edges."""
        if not HAS_NETWORKX or not self._loaded:
            return
        if self._graph.has_node(memory_id):
            self._graph.remove_node(memory_id)

    def add_relationship(self, rel: MemoryRelationship) -> None:
        """Add a relationship edge."""
        if not HAS_NETWORKX or not self._loaded:
            return
        self._graph.add_edge(
            rel.source_id,
            rel.target_id,
            rel_id=rel.id,
            relationship_type=rel.relationship_type,
            weight=rel.weight,
        )
        self._prune_edges(rel.source_id)

    def _prune_edges(self, node_id: str) -> None:
        """Prune weakest edges if a node exceeds max_edges_per_node."""
        if not self._graph.has_node(node_id):
            return
        out_edges = list(self._graph.out_edges(node_id, data=True))
        if len(out_edges) > self.max_edges_per_node:
            # Sort by weight ascending (weakest first)
            out_edges.sort(key=lambda e: e[2].get("weight", 0.0))
            to_remove = out_edges[: len(out_edges) - self.max_edges_per_node]
            for src, tgt, _ in to_remove:
                self._graph.remove_edge(src, tgt)

    def get_neighbors(
        self,
        memory_id: str,
        relationship_type: Optional[RelationshipType] = None,
        direction: str = "out",
        max_depth: int = 1,
    ) -> List[str]:
        """
        Get neighboring memory IDs via BFS.

        Args:
            memory_id: Starting node
            relationship_type: Filter by edge type (None = all)
            direction: 'out' (successors), 'in' (predecessors), 'both'
            max_depth: BFS depth

        Returns:
            List of reachable memory IDs (excluding start)
        """
        g = self.graph
        if not g.has_node(memory_id):
            return []

        visited: Set[str] = {memory_id}
        frontier = {memory_id}
        result = []

        for _ in range(max_depth):
            next_frontier: Set[str] = set()
            for node in frontier:
                if direction in ("out", "both"):
                    for nbr, edge_data in g[node].items() if node in g else []:
                        if relationship_type is None or edge_data.get("relationship_type") == (
                            relationship_type.value if hasattr(relationship_type, "value") else relationship_type
                        ):
                            if nbr not in visited:
                                next_frontier.add(nbr)
                                result.append(nbr)
                                visited.add(nbr)
                if direction in ("in", "both"):
                    for pred in g.predecessors(node):
                        edge_data = g[pred][node]
                        if relationship_type is None or edge_data.get("relationship_type") == (
                            relationship_type.value if hasattr(relationship_type, "value") else relationship_type
                        ):
                            if pred not in visited:
                                next_frontier.add(pred)
                                result.append(pred)
                                visited.add(pred)
            frontier = next_frontier
            if not frontier:
                break

        return result

    def shortest_path(self, source_id: str, target_id: str) -> List[str]:
        """Find shortest path between two memories."""
        import networkx as nx
        g = self.graph
        try:
            return nx.shortest_path(g, source=source_id, target=target_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def get_related_cluster(self, memory_id: str, depth: int = 2) -> List[str]:
        """Return all memories within `depth` hops in any direction."""
        return self.get_neighbors(memory_id, direction="both", max_depth=depth)

    def link_memories(
        self,
        source_id: str,
        target_id: str,
        relationship_type: RelationshipType,
        weight: float = 1.0,
        metadata: Optional[Dict] = None,
    ) -> MemoryRelationship:
        """Create and persist a relationship between two memories."""
        rel = MemoryRelationship(
            source_id=source_id,
            target_id=target_id,
            relationship_type=relationship_type,
            weight=weight,
            metadata=metadata or {},
        )
        self.store.save_relationship(rel)
        self.add_relationship(rel)
        return rel
