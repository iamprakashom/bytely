# Changelog

## Unreleased

The first public release, planned as the 0.1.0a1 alpha on PyPI.

- Prepares the Bytely CLI and library for publication through PyPI.
- Supports verified Python, Rust, and JavaScript graph extraction.
- Includes optional grammar extras for deferred languages.
- Provides graph queries, MCP, agent integration, and the optional LLM pass.
- Credits Graft v0.20.0, which Bytely was ported from, and ships its license.
- Stops a runaway regular expression in `grep` and `bytely_find_all` instead
  of hanging, using the new `regex` dependency.
- No longer indexes or reads symbolic links that lead out of the repository.
- Serves MCP through the official Python SDK, which adds the 2026-07-28
  protocol. The server answers other requests while a tool runs, and marks
  every tool read-only.
- Ranks a docstring's first sentence higher, and classes lower, in `ask`.
- Cuts MCP replies longer than 32,000 characters.
- Alpha status means platform and language coverage remain deliberately scoped;
  see the README for the current support matrix.
