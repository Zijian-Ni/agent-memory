"""
Integration example: agent-memory as a LangChain memory backend.

Implements a custom LangChain BaseChatMemory that stores conversation
history as episodic memories and retrieves relevant context on each turn.

Requirements:
    pip install langchain langchain-openai agent-memory
    export OPENAI_API_KEY=sk-...
"""

from __future__ import annotations

from typing import Any, Dict, List

from agent_memory import AgentMemory, MemoryConfig, MemoryType


class AgentMemoryLangChain:
    """
    LangChain-compatible memory wrapper for agent-memory.

    Usage::

        from langchain_openai import ChatOpenAI
        from langchain.chains import ConversationChain

        memory_backend = AgentMemoryLangChain(db_path="lc_memory.db")
        llm = ChatOpenAI(model="gpt-4o-mini")

        chain = ConversationChain(llm=llm, memory=memory_backend)
        response = chain.predict(input="What do you know about me?")
    """

    memory_key: str = "history"
    input_key: str = "input"
    output_key: str = "output"

    def __init__(
        self,
        db_path: str = ":memory:",
        top_k: int = 5,
        **config_kwargs: Any,
    ) -> None:
        config = MemoryConfig(db_path=db_path, **config_kwargs)
        self.memory = AgentMemory(config=config)
        self.top_k = top_k

    # ---- LangChain Memory Protocol ----

    @property
    def memory_variables(self) -> List[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, str]:
        """Retrieve relevant memories for the current input."""
        query = inputs.get(self.input_key, "")
        if not query:
            return {self.memory_key: ""}

        results = self.memory.recall(query, top_k=self.top_k)
        if not results:
            return {self.memory_key: ""}

        lines = []
        for r in results:
            mem = r.memory
            if mem.memory_type == MemoryType.EPISODIC:
                lines.append(f"[Past event] {mem.content}")
            elif mem.memory_type == MemoryType.SEMANTIC:
                lines.append(f"[Known fact] {mem.content}")
            else:
                lines.append(f"[Skill] {mem.content}")

        return {self.memory_key: "\n".join(lines)}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]) -> None:
        """Store the conversation turn as episodic memories."""
        user_input = inputs.get(self.input_key, "")
        agent_output = outputs.get(self.output_key, "")

        if user_input:
            self.memory.add_episode(
                f"Human: {user_input}",
                participants=["human"],
                importance=0.6,
            )
        if agent_output:
            self.memory.add_episode(
                f"AI: {agent_output}",
                participants=["ai"],
                importance=0.5,
            )

    def clear(self) -> None:
        """Clear all memories (hard reset)."""
        for item in self.memory.get_all():
            self.memory.forget(item.id)

    # ---- Convenience methods ----

    def add_knowledge(self, fact: str, **kwargs: Any) -> None:
        """Add a semantic fact to long-term memory."""
        self.memory.remember(fact, **kwargs)

    def consolidate(self) -> int:
        """Merge related episodic memories into semantic knowledge."""
        return self.memory.consolidate()

    def run_decay(self) -> int:
        """Apply Ebbinghaus decay to all memories."""
        return self.memory.run_decay()

    def stats(self) -> Dict[str, Any]:
        return self.memory.stats()

    def close(self) -> None:
        self.memory.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def demo():
    """Demo without LangChain installed — shows the memory interface."""
    print("=== AgentMemory LangChain Demo ===\n")

    lc_memory = AgentMemoryLangChain(db_path=":memory:", top_k=3)

    # Pre-load knowledge
    lc_memory.add_knowledge("The user's name is Jordan", importance=0.9)
    lc_memory.add_knowledge("Jordan is learning about reinforcement learning", importance=0.8)

    # Simulate conversation turns
    turns = [
        ("What topics am I studying?", "You are studying reinforcement learning."),
        ("Can you explain Q-learning?", "Q-learning is a model-free RL algorithm..."),
        ("How does the Bellman equation work?", "The Bellman equation decomposes the value..."),
    ]

    for user_msg, ai_response in turns:
        # Load relevant memories
        context = lc_memory.load_memory_variables({"input": user_msg})
        print(f"User: {user_msg}")
        print(f"Memory context:\n  {context['history'] or '(none)'}")
        print(f"AI: {ai_response}\n")

        # Save context
        lc_memory.save_context({"input": user_msg}, {"output": ai_response})

    print("=== Memory Stats ===")
    import json
    print(json.dumps(lc_memory.stats(), indent=2))
    lc_memory.close()


if __name__ == "__main__":
    demo()
