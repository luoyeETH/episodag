# Changelog

All notable changes to `episodag` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.2] - 2026-12-15

### Performance

- **Batch causal lookup & SQLite indexing** (`episodag.storage`, `episodag.graph`, `episodag.compiler`): added `get_edges_from_many()`, `batch_ancestor_distances()`, `branch_count()`, and composite `idx_nodes_branch_layer_rec` index to eliminate per-seed graph round-trips during context compilation and skip cross-branch FTS audits on single-branch stores.

### Added

- **10,000-node reproducible benchmark** (`benchmarks/bench_compile.py`): measures on-disk SQLite WAL/FTS5 batch ingest, 5,000-edge causal DAG load, full branch `fork()`, `knapsack` vs. `greedy` compile latency percentiles (`p50`/`p95`/`p99`), token-ceiling invariant, and 100/100 `determinism_hash` stability.
- **Runnable end-to-end examples** (`examples/`): four self-contained scripts covering bi-temporal belief revision & `explain()`, speculative branching & merge conflict handling, live `stdio` MCP client round-trips, and custom `Embedder` caching hooks.
- **CI workflow & OSS documentation**: GitHub Actions test/lint/typecheck matrix across Python 3.11–3.13, architecture diagram, comparison table, verified CLI walkthrough, `CONTRIBUTING.md`, and `SECURITY.md`.

## [0.4.0] - 2026-12-03

### Added

- **Built-in zero-dependency `stdio` MCP server** (`episodag.mcp_server`): JSON-RPC 2.0 server supporting both newline-delimited JSON and `Content-Length` framing with 7 memory tools (`memory_ingest`, `memory_link`, `memory_compile`, `memory_explain`, `memory_branch`, `memory_diff`, `memory_stats`).
- **Full CLI** (`episodag.cli`, `episodag.__main__`): `init`, `ingest`, `link`, `compile`, `explain`, `branch`, `diff`, `merge`, `gc`, `stats`, `serve-mcp`, and `demo` subcommands with `--json` output and deterministic exit codes.
- **Comprehensive verification suite** (`tests/`): 20 unit, invariant, branching, CLI end-to-end, and live subprocess MCP `stdio` integration tests.

### Fixed

- **Branch merge conflict reporting** (`episodag.branching`): avoided double-reporting conflicts on mutually superseded semantic nodes when only `valid_to` / `superseded_by` changed, letting competing active successors surface cleanly as `semantic_contradiction` conflicts.

## [0.3.0] - 2026-11-22

### Added

- **Git-like memory branching** (`episodag.branching`): `BranchManager` implementing `fork`, `checkout`, `diff`, `merge` (`fail_on_conflict`, `ours`, `theirs`, `latest_timestamp`) with semantic contradiction and cross-branch causal cycle detection, plus immutable `snapshot` and atomic `rollback`.
- **Unified `Episodag` facade & garbage collection** (`episodag.memory`): high-level context-managed entry point unifying ingestion, causal linking, compilation, branching, and safe GC pruning of expired `working` and superseded nodes while preserving pinned invariants and causal ancestors.

## [0.2.0] - 2026-11-15

### Added

- **Hybrid deterministic scorer** (`episodag.scoring`): combines SQLite FTS5 BM25, zero-dependency TF-IDF cosine similarity, and optional cached `Embedder` vectors multiplicatively with causal proximity, layer-aware temporal decay, confidence, and pin priority under strict `node_id` tie-breaking.
- **Deterministic token-budget context compiler** (`episodag.compiler`): exact 0/1 knapsack DP and greedy packers enforcing `used_tokens <= max_tokens`, causal dependency pulling, and `ProvenanceReceipt` inclusion/eviction accounting (`budget_exceeded`, `superseded`, `low_score`, `branch_excluded`, `not_yet_valid`, `layer_excluded`) with SHA-256 `determinism_hash`.

## [0.1.0] - 2026-11-08

### Added

- **Four-layer memory data model** (`episodag.models`): typed dataclasses for `working`, append-only `episodic`, and bi-temporal `semantic` nodes (`valid_from`, `valid_to`, `recorded_at`), typed causal DAG edges (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`), `ContextBundle`, `ProvenanceReceipt`, and pluggable `Tokenizer` / `Embedder` protocols.
- **SQLite WAL + FTS5 storage engine** (`episodag.storage`): zero-dependency persistence with versioned schema migrations (`v1`, `v2`), external-content FTS5 indexing with automatic triggers, branch-scoped views, deterministic SHA-256 content hashing, and bi-temporal valid-time / system-time queries.
- **Causal DAG engine** (`episodag.graph`): strict cycle prevention on causal edges with exact cycle-path diagnostics, deterministic `ancestors()` / `descendants()` traversal, `explain(node_id)` provenance dossiers, and automatic contradiction detection with history-preserving belief supersession.

[0.4.2]: https://github.com/luoyeETH/episodag/compare/v0.4.0...v0.4.2
[0.4.0]: https://github.com/luoyeETH/episodag/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/luoyeETH/episodag/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/luoyeETH/episodag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/luoyeETH/episodag/releases/tag/v0.1.0
