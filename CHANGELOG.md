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
- No longer indexes or reads files outside the repository through symbolic
  links or Windows junctions, and no longer walks a junction that points back
  into the repository round and round.
- Cuts MCP replies longer than 32,000 characters.
- Alpha status means platform and language coverage remain deliberately scoped;
  see the README for the current support matrix.
