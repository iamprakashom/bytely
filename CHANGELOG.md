# Changelog

## Unreleased

The first public release, planned as the 0.1.0a1 alpha on PyPI.

- Prepares the Bytely CLI and library for publication through PyPI.
- Supports verified Python, Rust, and JavaScript graph extraction.
- Includes optional grammar extras for deferred languages.
- Provides graph queries, MCP, agent integration, and the optional LLM pass.
- Ships the license notice for third-party portions in `NOTICE`.
- Stops a runaway regular expression in `grep` and `bytely_find_all` instead
  of hanging, using the new `regex` dependency.
- No longer indexes or reads symbolic links that lead out of the repository.
- Serves MCP through the official Python SDK, which adds the 2026-07-28
  protocol. The server answers other requests while a tool runs, and marks
  every tool read-only.
- Asks agents for other words the code may use (`also` in `bytely_find_code`,
  `--also` in `ask`), because the search only matches words, and ranks a method
  above the class it is in.
- Names the class a method belongs to in `ask`, `callers`, and `grep` answers.
- Cuts MCP replies longer than 32,000 characters.
- Alpha status means platform and language coverage remain deliberately scoped;
  see the README for the current support matrix.
- Shows the line that makes each call in `callers`, and lists the calls to the
  same name that could not be matched.
- Follows Python calls through types across files: imports and re-exports,
  attributes and properties, return values, `super()`, `with`, loops, and
  containers with a declared element type.
- No longer mistakes `import json` for the project's own `json/`, or a
  parameter for a function of the same name elsewhere.
- Estimates tokens saved against the `grep` output and reads a plain search
  needs, instead of against reading every matching file whole.
