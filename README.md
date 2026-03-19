# agent-memory

> **Human-like memory for AI agents**

[![CI](https://github.com/Zijian-Ni/agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/Zijian-Ni/agent-memory/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-memory)](https://pypi.org/project/agent-memory/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

---

Current AI agents are amnesiac. Each conversation starts from scratch. They can't remember that Alice prefers Python, that the last SQL query failed, or that the user is learning machine learning. **agent-memory** fixes that.

It brings cognitive-science-inspired memory architecture to any AI agent — without locking you into a specific framework.

## Features

- 🧠 **Three memory types** — episodic (events), semantic (facts), procedural (skills)
- ⏳ **Ebbinghaus forgetting curve** — memories decay realistically over time
- 🔁 **Spaced repetition** — retrieval strengthens memory (like humans)
- 🕸️ **Graph relationships** — memories connect via `caused_by`, `supports`, `contradicts`, etc.
- 🔍 **Hybrid retrieval** — relevance × recency × importance scoring
- 🔗 **Framework-agnostic** — works with OpenAI, LangChain, raw Python
- 💾 **SQLite + FTS5** — persistent, zero-infrastructure storage
- 🤗 **Optional sentence-transformers** — falls back to TF-IDF if unavailable

---

## Installation

```bash
pip install agent-memory
```

With semantic embeddings (recommended for better retrieval):

```bash
pip install "agent-memory[embeddings]"
```

---

## Quick Start

```python
from agent_memory import AgentMemory

memory = AgentMemory()

# Store knowledge
memory.remember("User prefers Python over JavaScript", importance=0.8)
memory.remember("Paris is the capital of France",
                subject="Paris", predicate="capital_of", object_="France")

# Store experiences
memory.add_episode("User asked about sorting algorithms",
                   participants=["user", "agent"], emotional_valence=0.1)

# Learn from outcomes
memory.learn_skill("web_search", "Search the web for current information")
memory.record_skill_outcome("web_search", success=True)

# Retrieve relevant memories
results = memory.recall("what does the user like about Python?", top_k=5)
for r in results:
    print(f"[score={r.score:.3f}] {r.memory.content}")
```

---

## Memory Types

### 🎬 Episodic Memory
Events, experiences, and conversations — tied to time and place.

```python
memory.add_episode(
    "User complained the response was too long",
    participants=["user"],
    emotional_valence=-0.4,   # slightly negative
    location="chat_session_42",
    importance=0.7,
)
```

### 📚 Semantic Memory
Facts and world knowledge, stored as subject-predicate-object triples.

```python
memory.remember(
    "GPT-4 was released in March 2023",
    subject="GPT-4",
    predicate="released_in",
    object_="March 2023",
    importance=0.6,
)
```

Automatic deduplication: storing the same fact twice returns the existing record.

### ⚙️ Procedural Memory
Skills, strategies, and learned behaviors with confidence tracking.

```python
memory.learn_skill("code_review", "Review code for bugs, style, and performance")

# After each use, update confidence
memory.record_skill_outcome("code_review", success=True)   # confidence ↑
memory.record_skill_outcome("code_review", success=False)  # confidence ↓

# Find the best skill for a situation
skills = memory.procedural.find_applicable_skills("user wants code feedback")
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        AgentMemory                          │
│                     (Facade / API)                          │
└────────┬──────────┬──────────┬──────────┬───────────────────┘
         │          │          │          │
    ┌────▼───┐ ┌────▼───┐ ┌───▼────┐ ┌───▼──────────┐
    │Episodic│ │Semantic│ │Proced- │ │  Retrieval   │
    │Memory  │ │Memory  │ │ural    │ │  Engine      │
    └────┬───┘ └────┬───┘ └───┬────┘ └───┬──────────┘
         │          │          │          │
         └──────────┴──────────┴──────────┘
                         │
              ┌──────────┼──────────┐
              │          │          │
         ┌────▼────┐ ┌───▼───┐ ┌───▼──────┐
         │ SQLite  │ │ Graph │ │Embeddings│
         │ Store   │ │(NX)   │ │(ST/TFIDF)│
         └────┬────┘ └───────┘ └──────────┘
              │
         ┌────▼────┐
         │  Decay  │
         │ Engine  │
         └─────────┘
```

---

## How Forgetting Works (Ebbinghaus)

agent-memory implements the **Ebbinghaus forgetting curve**:

```
S(t) = S₀ × exp(-k × t / stability)
```

Where:
- `S(t)` — memory strength at time `t`
- `S₀` — strength at last access
- `k` — global decay rate (configurable)
- `t` — days since last access
- `stability` — individual memory resistance to forgetting

**Spaced repetition effect:** Every time a memory is retrieved, its strength is boosted and its stability increases. The more you recall something, the harder it is to forget — exactly like human memory.

```python
# Apply decay (call periodically, e.g. once per session)
archived = memory.run_decay()
print(f"{archived} memories archived due to decay")
```

**Important memories decay slower:** A memory with `importance=1.0` uses half the effective decay rate of one with `importance=0.0`.

---

## Hybrid Retrieval

Every query uses three signals:

| Signal | Default Weight | Description |
|--------|---------------|-------------|
| Relevance | 0.5 | Embedding cosine similarity |
| Recency | 0.3 | Exponential decay on access time |
| Importance | 0.2 | User-set or auto-inferred priority |

```python
# Override weights per query
results = memory.recall(
    "Python syntax help",
    recency_weight=0.1,
    relevance_weight=0.7,
    importance_weight=0.2,
    top_k=10,
)
```

---

## Graph Relationships

Memories connect to each other. Auto-linking creates edges when embeddings are similar; you can also create manual relationships.

```python
from agent_memory import RelationshipType

memory.link(
    source_id=episode_id,
    target_id=fact_id,
    relationship=RelationshipType.CAUSED_BY,
    weight=0.9,
)

# Traverse the graph
related = memory.get_related(memory_id, depth=2)
```

Available relationships: `caused_by`, `related_to`, `contradicts`, `supports`, `part_of`, `precedes`, `follows`.

---

## Memory Consolidation

Like sleep consolidation in humans, you can periodically merge related episodic memories into stable semantic knowledge:

```python
# Cluster similar episodes and create semantic facts
count = memory.consolidate()
print(f"Consolidated {count} episode clusters into semantic memory")
```

---

## Configuration

```python
from agent_memory import AgentMemory, MemoryConfig

config = MemoryConfig(
    db_path="my_agent.db",         # SQLite file path (or :memory:)
    decay_rate=0.05,               # How fast memories fade
    archive_threshold=0.05,        # Strength below which memories are archived
    embedding_model="all-MiniLM-L6-v2",  # sentence-transformers model
    recency_weight=0.3,            # Default retrieval weights
    relevance_weight=0.5,
    importance_weight=0.2,
    consolidation_min_cluster_size=3,
    semantic_dedup_threshold=0.92,
)

memory = AgentMemory(config=config)
```

---

## Integration Examples

### OpenAI

```python
from agent_memory import AgentMemory

memory = AgentMemory(db_path="agent.db")

# Before each call, retrieve relevant memories
results = memory.recall(user_message, top_k=5)
context = "\n".join(f"- {r.memory.content}" for r in results)

response = openai.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": f"Memory context:\n{context}"},
        {"role": "user", "content": user_message},
    ]
)

# Store the exchange
memory.add_episode(f"User: {user_message}")
memory.add_episode(f"Assistant: {response.choices[0].message.content}")
```

See [`examples/with_openai.py`](examples/with_openai.py) for a full example.

### LangChain

```python
from examples.with_langchain import AgentMemoryLangChain

lc_memory = AgentMemoryLangChain(db_path="lc_agent.db")

# Use as LangChain memory backend
chain = ConversationChain(llm=llm, memory=lc_memory)
```

See [`examples/with_langchain.py`](examples/with_langchain.py) for a full example.

---

## API Reference

### `AgentMemory`

| Method | Description |
|--------|-------------|
| `remember(content, ...)` | Store a semantic fact |
| `add_episode(content, ...)` | Store an episodic memory |
| `learn_skill(name, description)` | Register a procedural skill |
| `record_skill_outcome(name, success)` | Update skill confidence |
| `recall(query, top_k, ...)` | Retrieve relevant memories |
| `find_similar(memory_id)` | Find memories similar to an existing one |
| `get_related(memory_id, depth)` | Graph traversal |
| `link(source, target, relationship)` | Create a graph relationship |
| `forget(memory_id)` | Hard delete |
| `archive(memory_id)` | Soft delete |
| `run_decay()` | Apply Ebbinghaus decay |
| `consolidate()` | Merge episodic → semantic |
| `stats()` | Memory statistics |

---

## Benchmarks

| Operation | Items | Time |
|-----------|-------|------|
| Store (semantic) | 1,000 | ~0.8s |
| Store (episodic) | 1,000 | ~1.1s |
| Recall (TF-IDF) | 10,000 | ~120ms |
| Recall (sentence-transformers) | 10,000 | ~45ms |
| Decay pass | 10,000 | ~18ms |

*Benchmarks on Apple M2 with SQLite WAL mode. Results vary by embedding model and hardware.*

---

## Research References

This library draws from cognitive science and memory research:

1. **Ebbinghaus, H.** (1885). *Über das Gedächtnis* (Memory: A Contribution to Experimental Psychology). — The forgetting curve that inspired our decay model.

2. **Tulving, E.** (1972). Episodic and semantic memory. In *Organization of Memory* (pp. 381–403). Academic Press. — The episodic/semantic distinction.

3. **Anderson, J. R.** (1983). *The Architecture of Cognition*. Harvard University Press. — ACT-R theory; basis for procedural memory.

4. **Wozniak, P. A., & Gorzelanczyk, E. J.** (1994). Optimization of learning using the SuperMemo method. *Acta Neurobiologiae Experimentalis*, 54(1), 59–62. — Spaced repetition algorithms.

5. **McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C.** (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*, 102(3), 419. — Consolidation from hippocampus (episodic) to neocortex (semantic).

6. **Howard, M. W., & Kahana, M. J.** (2002). A distributed representation of temporal context. *Journal of Mathematical Psychology*, 46(3), 269–299. — Temporal context in memory retrieval.

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

See [SECURITY.md](SECURITY.md) for our responsible disclosure policy.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Zijian Ni** — [@Zijian-Ni](https://github.com/Zijian-Ni)
