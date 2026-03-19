# Contributing to agent-memory

Thank you for your interest in contributing! agent-memory is an open-source project and we welcome contributions of all kinds — bug fixes, new features, documentation improvements, and more.

## Getting Started

### Prerequisites

- Python 3.10+
- Git

### Development Setup

```bash
# Fork and clone the repository
git clone https://github.com/YOUR_USERNAME/agent-memory.git
cd agent-memory

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install in development mode with all dependencies
pip install -e ".[dev]"

# Run tests to verify setup
pytest
```

## Development Workflow

1. **Create a branch** from `main` for your change:
   ```bash
   git checkout -b feat/your-feature-name
   # or
   git checkout -b fix/issue-description
   ```

2. **Make your changes.** Follow the code style guidelines below.

3. **Add tests** for any new functionality or bug fixes.

4. **Run the test suite:**
   ```bash
   pytest
   pytest --cov=agent_memory --cov-report=term-missing
   ```

5. **Run the linter:**
   ```bash
   ruff check src/ tests/
   ruff format src/ tests/
   ```

6. **Commit** with a clear message following [Conventional Commits](https://www.conventionalcommits.org/):
   ```
   feat: add graph traversal depth limit
   fix: prevent duplicate embeddings on update
   docs: add LangChain integration example
   test: cover retrieval edge cases
   ```

7. **Open a Pull Request** against `main` and fill in the PR template.

## Code Style

- Follow [PEP 8](https://peps.python.org/pep-0008/)
- Max line length: 100 characters
- Use type hints on all public functions
- Add docstrings to all public classes and methods
- Use Ruff for formatting and linting

## Testing Guidelines

- All new features must have tests
- Bug fixes should include a regression test
- Tests live in `tests/` and mirror the `src/agent_memory/` structure
- Use `pytest` fixtures; avoid global state
- Tests must work with the in-memory SQLite backend (`db_path=":memory:"`)

## What We're Looking For

### High Priority
- Performance improvements for large memory stores
- Better consolidation algorithms
- Async/await support
- Additional embedding backends (OpenAI embeddings, Ollama)
- CLI tooling

### Ideas Welcome
- Alternative decay models
- Memory visualization tools
- Additional retrieval strategies
- Integration examples (Anthropic, Gemini, AutoGen, CrewAI)

### Please Discuss First
- Breaking changes to the public API
- New mandatory dependencies
- Major architectural changes

Open an issue to discuss before starting large features.

## Reporting Bugs

Please use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md). Include:
- Python version
- agent-memory version (`pip show agent-memory`)
- Minimal reproducible example
- Expected vs actual behavior

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to abide by its terms.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
