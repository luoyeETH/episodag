# Changelog

All notable changes to `episodag` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-01-01

### Added

- **Four-layer memory data model** (`episodag.models`): typed dataclasses for `working`, append-only `episodic`, and bi-temporal `semantic` nodes (`valid_from`, `valid_to`, `recorded_at`), plus typed causal DAG edges (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`), `ContextBundle`, `ProvenanceReceipt`, and pluggable `Tokenizer` / `Embedder` protocols.
- **SQLite WAL + FTS5 storage engine** (`episodag.storage`): zero-dependency persistence with versioned schema migrations (`v1`, `v2`), external-content FTS5 full-text indexing with automatic triggers, branch-scoped views, deterministic SHA-256 content hashing, and bi-temporal valid-time / system-time queries.
- **Causal DAG engine** (`episodag.graph`): strict cycle prevention on causal edges with exact cycle-path diagnostics, deterministic `ancestors()` / `descendants()` traversal, `explain(node_id)` provenance dossiers, and automatic contradiction detection with history-preserving belief supersession.
- **Hybrid deterministic scorer** (`episodag.scoring`): SQLite FTS5 BM25 + zero-dependency TF-IDF cosine similarity + optional cached `Embedder` vectors combined multiplicatively with causal proximity, layer-aware temporal decay, confidence, and pin priority with strict `node_id` tie-breaking.
- **Token-budget context compiler** (`episodag.compiler`): deterministic 0/1 knapsack and greedy packers enforcing `used_tokens <= max_tokens`, causal dependency pulling, and exact `ProvenanceReceipt` inclusion/eviction accounting (`budget_exceeded`, `superseded`, `low_score`, `branch_excluded`, `not_yet_valid`, `layer_excluded`) with SHA-256 `determinism_hash`.
- **Git-like memory branching** (`episodag.branching`): `fork`, `checkout`, `diff`, `merge` (`fail_on_conflict`, `ours`, `theirs`, `latest_timestamp`) with semantic contradiction and causal cycle detection, plus immutable `snapshot` / atomic `rollback`.
- **Built-in stdio MCP server** (`episodag.mcp_server`): zero-dependency JSON-RPC 2.0 server supporting newline-delimited and `Content-Length` framing with 7 tools (`memory_ingest`, `memory_link`, `memory_compile`, `memory_explain`, `memory_branch`, `memory_diff`, `memory_stats`).
- **Full CLI & garbage collection** (`episodag.cli`, `episodag.memory`): `init`, `ingest`, `link`, `compile`, `explain`, `branch`, `diff`, `merge`, `gc`, `stats`, `serve-mcp`, and `demo`.
- **Verification suite & benchmarks**: 20 unit/invariant/subprocess integration tests, 10,000-node latency & determinism benchmark, 4 runnable examples, and GitHub Actions CI matrix across Python 3.11, 3.12, and 3.13.
