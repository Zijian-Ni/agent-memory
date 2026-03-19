# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 0.1.x   | ✅ Yes             |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

If you discover a security vulnerability in agent-memory, please report it responsibly:

1. **Email:** Send a detailed report to the maintainer. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - (Optional) Suggested fix

2. **GitHub Security Advisories:** You may also use [GitHub's private vulnerability reporting](https://github.com/Zijian-Ni/agent-memory/security/advisories/new) feature.

## Response Timeline

- **Acknowledgement:** Within 48 hours of receiving your report
- **Triage:** Within 5 business days
- **Fix:** Depends on severity — critical issues within 7 days, others within 30 days
- **Disclosure:** Coordinated public disclosure after a fix is released

## Security Considerations

### Data Storage
- agent-memory stores data in a local SQLite database. Ensure your database file has appropriate file-system permissions.
- Memory contents may include sensitive conversation data. Do not store the database in publicly accessible locations.

### Embeddings
- When using sentence-transformers, model files are downloaded from Hugging Face. Use trusted, pinned model versions in production.

### SQL Injection
- agent-memory uses parameterized queries throughout. However, do not pass untrusted user input directly as field names or table names.

## Out of Scope

- Vulnerabilities in dependencies (pydantic, networkx, sentence-transformers) — report to their maintainers
- Issues in Python itself
- Social engineering attacks

Thank you for helping keep agent-memory secure!
