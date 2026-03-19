"""
Basic usage example for agent-memory.

Shows episodic, semantic, and procedural memory in action.
"""

from agent_memory import AgentMemory, MemoryConfig, MemoryType


def main():
    # Initialize with default config (in-memory SQLite for this demo)
    config = MemoryConfig(
        db_path="demo_memory.db",
        decay_rate=0.05,
        recency_weight=0.3,
        relevance_weight=0.5,
        importance_weight=0.2,
    )

    with AgentMemory(config=config) as memory:
        print(f"Embedding backend: {memory.embeddings.backend}\n")

        # ---------------------------------------------------------------
        # 1. Semantic memory — store facts
        # ---------------------------------------------------------------
        print("=== Semantic Memory ===")
        memory.remember(
            "Python is a high-level, interpreted programming language",
            subject="Python",
            predicate="is_a",
            object_="programming language",
            importance=0.9,
        )
        memory.remember(
            "Python was created by Guido van Rossum in 1991",
            subject="Python",
            predicate="created_by",
            object_="Guido van Rossum",
            importance=0.7,
        )
        memory.remember(
            "Machine learning uses statistical algorithms to learn from data",
            importance=0.8,
        )
        print("Stored 3 semantic facts.\n")

        # ---------------------------------------------------------------
        # 2. Episodic memory — store events
        # ---------------------------------------------------------------
        print("=== Episodic Memory ===")
        memory.add_episode(
            "User asked: 'How do I sort a list in Python?'",
            participants=["user", "agent"],
            emotional_valence=0.1,
            importance=0.6,
        )
        memory.add_episode(
            "Agent explained list.sort() and sorted() with examples",
            participants=["agent"],
            importance=0.5,
        )
        memory.add_episode(
            "User said 'Thank you, that was very helpful!'",
            participants=["user"],
            emotional_valence=0.8,
            importance=0.4,
        )
        print("Stored 3 episodes.\n")

        # ---------------------------------------------------------------
        # 3. Procedural memory — skills
        # ---------------------------------------------------------------
        print("=== Procedural Memory ===")
        memory.learn_skill(
            "explain_code",
            "Explain Python code with clear examples and step-by-step breakdown",
            importance=0.7,
        )
        memory.learn_skill(
            "web_search",
            "Search the web to find up-to-date information",
            importance=0.6,
        )

        # Simulate using skills and recording outcomes
        memory.record_skill_outcome("explain_code", success=True, context="sorting tutorial")
        memory.record_skill_outcome("explain_code", success=True, context="list comprehensions")
        memory.record_skill_outcome("web_search", success=False, context="obscure query")

        explain_skill = memory.procedural.get_skill("explain_code")
        print(f"explain_code confidence: {explain_skill.confidence:.3f}")

        best_skills = memory.procedural.get_best_skills(n=2)
        print(f"Best skills: {[s.skill_name for s in best_skills]}\n")

        # ---------------------------------------------------------------
        # 4. Retrieval
        # ---------------------------------------------------------------
        print("=== Retrieval ===")
        results = memory.recall("Python programming", top_k=3)
        print(f"Query: 'Python programming' — {len(results)} results")
        for r in results:
            print(
                f"  [{r.memory.memory_type}] score={r.score:.3f} | "
                f"{r.memory.content[:60]}..."
            )

        print()
        results = memory.recall(
            "sorting tutorial",
            memory_types=[MemoryType.EPISODIC],
            top_k=3,
        )
        print(f"Query: 'sorting tutorial' (episodic only) — {len(results)} results")
        for r in results:
            print(f"  score={r.score:.3f} | {r.memory.content[:60]}...")

        # ---------------------------------------------------------------
        # 5. Find applicable skills
        # ---------------------------------------------------------------
        print()
        print("=== Find Applicable Skills ===")
        situation = "User wants me to explain a complex algorithm"
        applicable = memory.procedural.find_applicable_skills(situation, top_k=2)
        print(f"Situation: '{situation}'")
        for s in applicable:
            print(f"  {s.skill_name} (confidence={s.confidence:.3f}): {s.content[:60]}...")

        # ---------------------------------------------------------------
        # 6. Stats
        # ---------------------------------------------------------------
        print()
        print("=== Memory Stats ===")
        stats = memory.stats()
        for key, val in stats.items():
            print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
