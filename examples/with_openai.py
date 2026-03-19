"""
Integration example: agent-memory + OpenAI ChatCompletion.

Shows how to inject retrieved memories as system context before each LLM call,
and store the conversation as episodic memories.

Requirements:
    pip install openai agent-memory
    export OPENAI_API_KEY=sk-...
"""

import os
from typing import List

from agent_memory import AgentMemory, MemoryConfig, MemoryType


def format_memories_for_context(results) -> str:
    """Format retrieved memories into a system context string."""
    if not results:
        return ""
    lines = ["[Relevant memories from past interactions:]"]
    for r in results:
        mem = r.memory
        type_label = mem.memory_type
        lines.append(f"- [{type_label}] {mem.content}")
    return "\n".join(lines)


def chat_with_memory(memory: AgentMemory, user_message: str) -> str:
    """
    Process a user message with memory-augmented context.
    Stores the conversation as episodic memories.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    except ImportError:
        return "[OpenAI not installed — install with: pip install openai]"

    # 1. Retrieve relevant memories
    results = memory.recall(user_message, top_k=5)
    memory_context = format_memories_for_context(results)

    # 2. Build messages
    system_content = (
        "You are a helpful assistant with persistent memory. "
        "Use the provided memory context to give more personalized responses.\n\n"
    )
    if memory_context:
        system_content += memory_context

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_message},
    ]

    # 3. Call OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=500,
    )
    assistant_message = response.choices[0].message.content

    # 4. Store the exchange as episodic memories
    memory.add_episode(
        f"User: {user_message}",
        participants=["user"],
        importance=0.6,
        context=assistant_message[:200],  # Use response as context for embedding
    )
    memory.add_episode(
        f"Assistant: {assistant_message}",
        participants=["assistant"],
        importance=0.5,
    )

    return assistant_message


def main():
    config = MemoryConfig(
        db_path="openai_agent_memory.db",
        decay_rate=0.03,  # Slow decay for persistent agent
    )
    memory = AgentMemory(config=config)

    # Pre-load some semantic knowledge about the user
    memory.remember("User's name is Alex", subject="user", predicate="name", object_="Alex")
    memory.remember(
        "User prefers Python over JavaScript",
        subject="user",
        predicate="prefers",
        object_="Python",
        importance=0.8,
    )
    memory.remember(
        "User is learning machine learning",
        subject="user",
        predicate="currently_studying",
        object_="machine learning",
        importance=0.7,
    )

    print("Memory-augmented OpenAI agent ready.")
    print("Type 'quit' to exit, 'stats' for memory stats\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "stats":
            import json
            print(json.dumps(memory.stats(), indent=2))
            continue

        response = chat_with_memory(memory, user_input)
        print(f"Assistant: {response}\n")

    # Run decay on exit
    archived = memory.run_decay()
    print(f"\n[Session end] Archived {archived} weak memories.")
    memory.close()


if __name__ == "__main__":
    main()
