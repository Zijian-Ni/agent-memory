"""
SQLite storage backend for agent-memory.

Uses FTS5 for full-text search and stores memory items as JSON blobs
alongside indexed columns for efficient querying.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .models import MemoryItem, MemoryRelationship, MemoryStatus, MemoryType


_CREATE_MEMORIES_TABLE = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    memory_type TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT,
    created_at TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    strength REAL DEFAULT 1.0,
    importance REAL DEFAULT 0.5,
    status TEXT DEFAULT 'active',
    embedding BLOB,
    metadata TEXT DEFAULT '{}',
    emotional_valence REAL,
    participants TEXT DEFAULT '[]',
    location TEXT,
    subject TEXT,
    predicate TEXT,
    object_ TEXT,
    skill_name TEXT,
    success_count INTEGER DEFAULT 0,
    failure_count INTEGER DEFAULT 0,
    confidence REAL DEFAULT 0.5
);
"""

_CREATE_FTS_TABLE = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    id UNINDEXED,
    content,
    summary,
    subject,
    predicate,
    object_,
    skill_name,
    content='memories',
    content_rowid='rowid'
);
"""

_CREATE_FTS_TRIGGERS = """
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, id, content, summary, subject, predicate, object_, skill_name)
    VALUES (new.rowid, new.id, new.content, new.summary, new.subject, new.predicate, new.object_, new.skill_name);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, id, content, summary, subject, predicate, object_, skill_name)
    VALUES ('delete', old.rowid, old.id, old.content, old.summary, old.subject, old.predicate, old.object_, old.skill_name);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, id, content, summary, subject, predicate, object_, skill_name)
    VALUES ('delete', old.rowid, old.id, old.content, old.summary, old.subject, old.predicate, old.object_, old.skill_name);
    INSERT INTO memories_fts(rowid, id, content, summary, subject, predicate, object_, skill_name)
    VALUES (new.rowid, new.id, new.content, new.summary, new.subject, new.predicate, new.object_, new.skill_name);
END;

CREATE TRIGGER IF NOT EXISTS memories_bir BEFORE INSERT ON memories
WHEN EXISTS (SELECT 1 FROM memories WHERE id = new.id) BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, id, content, summary, subject, predicate, object_, skill_name)
    SELECT 'delete', rowid, id, content, summary, subject, predicate, object_, skill_name
    FROM memories WHERE id = new.id;
END;
"""

_CREATE_RELATIONSHIPS_TABLE = """
CREATE TABLE IF NOT EXISTS relationships (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relationship_type TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    metadata TEXT DEFAULT '{}',
    FOREIGN KEY (source_id) REFERENCES memories(id),
    FOREIGN KEY (target_id) REFERENCES memories(id)
);
"""

_CREATE_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(strength);
CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_skill_name ON memories(skill_name);
CREATE INDEX IF NOT EXISTS idx_relationships_source ON relationships(source_id);
CREATE INDEX IF NOT EXISTS idx_relationships_target ON relationships(target_id);
"""


class MemoryStore:
    """SQLite-backed persistent store for memory items and relationships."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES,
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    def _init_db(self) -> None:
        conn = self._connect()
        conn.executescript(_CREATE_MEMORIES_TABLE)
        conn.executescript(_CREATE_FTS_TABLE)
        conn.executescript(_CREATE_FTS_TRIGGERS)
        conn.executescript(_CREATE_RELATIONSHIPS_TABLE)
        conn.executescript(_CREATE_INDEXES)
        conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Memory CRUD
    # ------------------------------------------------------------------

    def save(self, item: MemoryItem) -> MemoryItem:
        """Insert or replace a memory item."""
        import json as _json

        embedding_bytes: Optional[bytes] = None
        if item.embedding is not None:
            import struct
            embedding_bytes = struct.pack(f"{len(item.embedding)}f", *item.embedding)

        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO memories (
                id, memory_type, content, summary, created_at, last_accessed,
                access_count, strength, importance, status, embedding, metadata,
                emotional_valence, participants, location,
                subject, predicate, object_,
                skill_name, success_count, failure_count, confidence
            ) VALUES (
                :id, :memory_type, :content, :summary, :created_at, :last_accessed,
                :access_count, :strength, :importance, :status, :embedding, :metadata,
                :emotional_valence, :participants, :location,
                :subject, :predicate, :object_,
                :skill_name, :success_count, :failure_count, :confidence
            )
            """,
            {
                "id": item.id,
                "memory_type": item.memory_type,
                "content": item.content,
                "summary": item.summary,
                "created_at": item.created_at.isoformat(),
                "last_accessed": item.last_accessed.isoformat(),
                "access_count": item.access_count,
                "strength": item.strength,
                "importance": item.importance,
                "status": item.status,
                "embedding": embedding_bytes,
                "metadata": _json.dumps(item.metadata),
                "emotional_valence": item.emotional_valence,
                "participants": _json.dumps(item.participants),
                "location": item.location,
                "subject": item.subject,
                "predicate": item.predicate,
                "object_": item.object_,
                "skill_name": item.skill_name,
                "success_count": item.success_count,
                "failure_count": item.failure_count,
                "confidence": item.confidence,
            },
        )
        conn.commit()
        return item

    def get(self, memory_id: str) -> Optional[MemoryItem]:
        """Retrieve a memory item by ID."""
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_item(row)

    def delete(self, memory_id: str) -> bool:
        """Delete a memory item (hard delete). Also removes associated relationships."""
        conn = self._connect()
        # Delete relationships first to satisfy the FK constraint
        conn.execute(
            "DELETE FROM relationships WHERE source_id = ? OR target_id = ?",
            (memory_id, memory_id),
        )
        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.commit()
        return cursor.rowcount > 0

    def update_fields(self, memory_id: str, **fields: Any) -> bool:
        """Patch specific fields on a memory item."""
        if not fields:
            return False
        import json as _json

        # Serialize special types
        if "participants" in fields and isinstance(fields["participants"], list):
            fields["participants"] = _json.dumps(fields["participants"])
        if "metadata" in fields and isinstance(fields["metadata"], dict):
            fields["metadata"] = _json.dumps(fields["metadata"])
        if "embedding" in fields and isinstance(fields["embedding"], list):
            import struct
            emb = fields["embedding"]
            fields["embedding"] = struct.pack(f"{len(emb)}f", *emb)
        if isinstance(fields.get("created_at"), datetime):
            fields["created_at"] = fields["created_at"].isoformat()
        if isinstance(fields.get("last_accessed"), datetime):
            fields["last_accessed"] = fields["last_accessed"].isoformat()

        set_clause = ", ".join(f"{k} = :{k}" for k in fields)
        fields["_id"] = memory_id
        conn = self._connect()
        cursor = conn.execute(
            f"UPDATE memories SET {set_clause} WHERE id = :_id", fields
        )
        conn.commit()
        return cursor.rowcount > 0

    def list_all(
        self,
        memory_type: Optional[MemoryType] = None,
        status: Optional[MemoryStatus] = MemoryStatus.ACTIVE,
        min_strength: float = 0.0,
    ) -> List[MemoryItem]:
        """List memory items with optional filters.

        Args:
            memory_type: Filter by memory type; ``None`` means all types.
            status: Filter by status; ``None`` means all statuses (active + archived + consolidated).
            min_strength: Only return memories at or above this strength.
        """
        conditions = ["strength >= :min_strength"]
        params: Dict[str, Any] = {"min_strength": min_strength}

        if memory_type is not None:
            conditions.append("memory_type = :memory_type")
            params["memory_type"] = memory_type.value if hasattr(memory_type, "value") else memory_type
        if status is not None:
            conditions.append("status = :status")
            params["status"] = status.value if hasattr(status, "value") else status

        where = " AND ".join(conditions)
        conn = self._connect()
        rows = conn.execute(
            f"SELECT * FROM memories WHERE {where} ORDER BY created_at DESC",
            params,
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def fts_search(self, query: str, limit: int = 20) -> List[MemoryItem]:
        """Full-text search using FTS5."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT m.* FROM memories m
                JOIN memories_fts f ON m.id = f.id
                WHERE memories_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # FTS query parse error — fall back to LIKE
            rows = conn.execute(
                "SELECT * FROM memories WHERE content LIKE ? LIMIT ?",
                (f"%{query}%", limit),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def get_all_active(self) -> List[MemoryItem]:
        """Return all memories with status='active'."""
        return self.list_all(status=MemoryStatus.ACTIVE)

    def get_by_skill(self, skill_name: str) -> List[MemoryItem]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM memories WHERE skill_name = ? AND status = 'active'",
            (skill_name,),
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def get_by_triple(
        self, subject: str, predicate: str, object_: str
    ) -> Optional[MemoryItem]:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM memories WHERE subject = ? AND predicate = ? AND object_ = ?",
            (subject, predicate, object_),
        ).fetchone()
        return self._row_to_item(row) if row else None

    # ------------------------------------------------------------------
    # Relationship CRUD
    # ------------------------------------------------------------------

    def save_relationship(self, rel: MemoryRelationship) -> MemoryRelationship:
        import json as _json

        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO relationships
            (id, source_id, target_id, relationship_type, weight, created_at, metadata)
            VALUES (:id, :source_id, :target_id, :relationship_type, :weight, :created_at, :metadata)
            """,
            {
                "id": rel.id,
                "source_id": rel.source_id,
                "target_id": rel.target_id,
                "relationship_type": rel.relationship_type,
                "weight": rel.weight,
                "created_at": rel.created_at.isoformat(),
                "metadata": _json.dumps(rel.metadata),
            },
        )
        conn.commit()
        return rel

    def get_relationships(
        self, memory_id: str, direction: str = "both"
    ) -> List[MemoryRelationship]:
        conn = self._connect()
        if direction == "out":
            cond = "source_id = ?"
        elif direction == "in":
            cond = "target_id = ?"
        else:
            cond = "(source_id = ? OR target_id = ?)"

        params = (memory_id,) if direction != "both" else (memory_id, memory_id)
        rows = conn.execute(
            f"SELECT * FROM relationships WHERE {cond}", params
        ).fetchall()
        return [self._row_to_rel(r) for r in rows]

    def delete_relationship(self, rel_id: str) -> bool:
        conn = self._connect()
        cursor = conn.execute("DELETE FROM relationships WHERE id = ?", (rel_id,))
        conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Bulk operations for decay
    # ------------------------------------------------------------------

    def get_active_ids_and_strength(self) -> List[Tuple[str, float, str]]:
        """Return (id, strength, last_accessed) for all active memories."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT id, strength, last_accessed FROM memories WHERE status = 'active'"
        ).fetchall()
        return [(r["id"], r["strength"], r["last_accessed"]) for r in rows]

    def bulk_update_strength(self, updates: List[Tuple[float, str, str]]) -> None:
        """Update (strength, status) for multiple memories. updates = [(strength, status, id), ...]"""
        conn = self._connect()
        conn.executemany(
            "UPDATE memories SET strength = ?, status = ? WHERE id = ?", updates
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        import json as _json

        d = dict(row)

        # Deserialize JSON fields
        d["metadata"] = _json.loads(d.get("metadata") or "{}")
        d["participants"] = _json.loads(d.get("participants") or "[]")

        # Deserialize embedding
        if d.get("embedding") is not None:
            import struct
            raw = d["embedding"]
            count = len(raw) // 4
            d["embedding"] = list(struct.unpack(f"{count}f", raw))

        # Parse datetimes
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        d["last_accessed"] = datetime.fromisoformat(d["last_accessed"])

        return MemoryItem(**d)

    def _row_to_rel(self, row: sqlite3.Row) -> MemoryRelationship:
        import json as _json

        d = dict(row)
        d["metadata"] = _json.loads(d.get("metadata") or "{}")
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        return MemoryRelationship(**d)
