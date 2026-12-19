# Changelog

All notable changes to `episodag` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-17

### Added

- **First-class 4-level scope hierarchy & override precedence (Schema v5)** (`episodag.models`, `episodag.storage`, `episodag.graph`, `episodag.compiler`, `episodag.branching`):
  - Added automatic `v4 -> v5` SQLite schema migration introducing `scope` (`global`, `workspace`, `project`, `session`), `scope_id`, `source`, `memory_type`, and `last_verified` on `nodes` and `snapshot_nodes` with automatic backfill for existing `v1`–`v4` rows, composite scope indexes, and full `fork` / `snapshot` / `rollback` / `merge` parity.
  - Scoped semantic belief reconciliation to `(scope, scope_id, subject, predicate)` so project or session exceptions override broader defaults without superseding or closing them (completing the full ADR 004 Jan–Sep timeline natively).
  - Added `ScopeContext` and hierarchical override resolution (`session > project > workspace > global`) in `ContextCompiler.compile()` with explicit `EvictionReason.SCOPE_OVERRIDDEN` and `EvictionReason.SCOPE_EXCLUDED` receipts.
- **Source-trust anti-poisoning guardrails & verification freshness** (`episodag.graph`, `episodag.compiler`, `episodag.scoring`, `episodag.memory`):
  - Added `MemorySource` trust tiers (`explicit_user_statement` > `agent_inferred` > `external_document`), `MemoryType` (`preference`, `decision`, `fact`, `episode`, `failure`, `task`), and `last_verified` temporal decay freshness anchoring.
  - Prevented lower-trust (`agent_inferred` / `external_document`) writes from silently superseding higher-trust beliefs, auditing blocked attempts via `CONTRADICTS` edges (`blocked_by="source_trust_guardrail"`), evicting them during compilation as `EvictionReason.TRUST_BLOCKED` even under adversarial queries, and exposing them via `conflicts()`.
  - Added `verify()` to refresh `last_verified` freshness and optionally update `confidence` or promote `source` trust with atomic reconciliation.
- **Zero-dependency pluggable memory extraction plugins** (`episodag.extractors`, `episodag.memory`):
  - Added PEP 544 `MemoryExtractor` protocol, built-in offline `RuleBasedExtractor` (preserving speaker trust boundaries across `User:` / `Assistant:` / `Doc:` prefixes), `CallableExtractor` adapter for custom or optional LLM extractors, and `Episodag.extract_transcript()` (`dry_run` + trust-conflict reporting).
- **CLI, MCP server (18 tools), demo & tests** (`episodag.cli`, `episodag.mcp_server`, `examples/06_scoped_preferences_and_trust_guardrails.py`, `tests/test_scopes_trust_and_extractors.py`):
  - Added `verify`, `conflicts`, and `extract` CLI subcommands and MCP tools alongside 4-level scope & provenance flags across `remember`, `recall`, `compile`, `explain`, `handoff`, `resume`, `history`, and `ingest` (`43` total tests).

## [0.6.0] - 2026-12-16

### Added

- **First-class cross-agent handoff & continuity engine** (`episodag.handoff`, `episodag.models`, `episodag.memory`):
  - Added high-level `Episodag` workflow methods: `remember()`, `recall()`, `forget()`, `checkpoint()`, `get_checkpoint()`, `list_checkpoints()`, `handoff()`, `resume()`, and `history()`.
  - Added structured, deterministic, strictly token-bounded `HandoffPacket` (`yaml` and `markdown` formats) compiling `Current Goal`, `Completed Tasks`, `Pending Tasks`, `Architecture Decisions` (enriched with upstream causal rationales and superseded predecessors), `Known Issues`, `Failed Attempts`, `Relevant Files`, `Next Steps`, and `Durable Preferences` with SHA-256 `determinism_hash` and priority-ordered post-render trimming under `max_tokens`.
  - Added single-call `ResumePacket` (`resume()`) combining the latest project checkpoint, structured handoff dossier, and project-scoped compiled `ContextBundle` + `ProvenanceReceipt` strictly bounded by `max_tokens`.
  - Added safe `forget()` supporting audit-preserving soft-close (`valid_to` + `metadata["forgotten"]`, default) and hard delete (`hard=True`) with automatic protection for pinned invariants and causal ancestors of surviving active memories unless `force=True`.
  - Added `history(subject)` inspecting chronological bi-temporal belief evolution (`active`, `superseded`, `forgotten`, `not_yet_valid`, `expired`) with supersession and causal lineage pointers.
- **SQLite Schema v4 branch-scoped checkpoints** (`episodag.storage`, `episodag.branching`):
  - Added automatic `v3 -> v4` migration creating `checkpoints` and `snapshot_checkpoints` tables with branch isolation across `fork()`, `snapshot()`, `rollback()`, and `merge()`.
  - Added optional `project` filtering in `ContextCompiler.compile()` and `explain_query()` with explicit `EvictionReason.SCOPE_EXCLUDED` auditing when memories belong to another project while retaining global durable preferences.
- **Streamlined MCP server & CLI workflows** (`episodag.mcp_server`, `episodag.cli`):
  - Exposed 8 streamlined cross-agent MCP tools (`remember`, `recall`, `forget`, `checkpoint`, `handoff`, `resume`, `explain`, `history`) alongside all 7 backward-compatible `memory_*` tools (`15` total).
  - Added matching CLI subcommands (`remember`, `recall`, `forget`, `checkpoint`, `handoff`, `resume`, `history`) and `--project` filtering on `compile` and `explain`.
- **End-to-end Claude Code → Codex demo & verification suite** (`examples/05_claude_to_codex_handoff.py`, `tests/test_handoff_and_workflows.py`):
  - Added a self-contained two-session live `stdio` MCP walkthrough proving zero-re-explanation Claude Code → Codex handoff over one shared SQLite file, plus 9 new unit, migration, budget-boundary, CLI, and MCP integration tests (`37` total).

## [0.5.0] - 2026-12-15

### Added

- **Strict post-render token-budget compilation & tokenizer modes** (`episodag.tokenizers`, `episodag.compiler`, `episodag.models`):
  - `ContextCompiler.compile()` now counts rendered item framing (`[layer|node_id|...]`, `(subject predicate value)`, newlines) and `[edge]` lines using the active `Tokenizer`, verifies final `bundle.text` via a second-pass recount, omits overflowing edge lines first, and deterministically trims lowest-value items if needed so `tokenizer.count_tokens(bundle.text) <= max_tokens` always holds in default `budget_mode="exact"`.
  - Added explicit `budget_mode="exact" | "estimated"` and `tokenizer_mode="exact" | "estimated"` telemetry (`rendered_tokens`, `content_tokens`, `tokenizer_name`, `omitted_edges`, `trimmed_items`) to `ContextBundle`, `ProvenanceReceipt`, CLI `--budget-mode`, and MCP `memory_compile`.
  - Added calibrated zero-dependency `DefaultTokenizer` (CJK, code, JSON, newlines, and multi-codepoint Emoji), ergonomic `CallableTokenizer`, and optional `TiktokenTokenizer` adapter (`pip install 'episodag[tiktoken]'`) while keeping the core package 100% pure Python stdlib.
- **Multilingual CJK FTS5 + TF-IDF retrieval (Schema v3 migration)** (`episodag.storage`, `episodag.scoring`, `episodag.branching`):
  - Added automatic `v2 -> v3` SQLite schema migration introducing `search_terms` (zero overhead for ASCII-only rows) and rebuilding `nodes_fts` so Chinese, Japanese, and Korean queries match natively in both SQLite FTS5 BM25 and TF-IDF cosine.
- **Query-level retrieval `explain`** (`episodag.compiler`, `episodag.memory`, `episodag.cli`, `episodag.mcp_server`):
  - Added `Episodag.explain_query()`, CLI `episodag explain "<query>"` (auto-detecting node ID vs. natural-language query, plus `--query` / `--node`), and `query` support in MCP `memory_explain`, outputting selected memories with reasons (`user_preference`, `pinned_invariant`, `semantic_match`, `causal_dependency`, `lexical_match`, etc.) and excluded memories (including directly superseded lineage) with human-readable content.
- **Reproducible memory quality evaluation suite** (`benchmarks/eval_memory.py`, `benchmarks/datasets/coding_continuity.json`):
  - Evaluates `Recall@K`, `Precision@K`, `Temporal Accuracy`, `Contradiction Accuracy`, `Causal Recall`, `CJK Recall`, `Token Efficiency (Gold/1k tokens)`, `Determinism`, `Budget Compliance`, `P95 Latency`, and `Memory Footprint` against local baselines (`concat_recent`, `sqlite_fts5`, `flat_vector`), with built-in loaders for `LongMemEval` and `LoCoMo`.

### Fixed

- **Long-horizon retrieval scoring calibration** (`episodag.scoring`):
  - Replaced over-aggressive temporal decay floor (`0.05` across all layers) and fast-saturating BM25 normalization with query-relative + smooth BM25 scaling and layer-appropriate decay floors (`0.70` semantic, `0.45` episodic, `0.05` working), lifting coding-continuity `Recall@K` from `56.7%` to `97.5%` and `Contradiction Accuracy` from `20.0%` to `90.0%` under identical strict token budgets.
- **Superseded predecessor auditing** (`episodag.compiler`):
  - Audited beliefs directly superseded by active candidates via `SUPERSEDES` edges so `ProvenanceReceipt` and `explain_query()` surface superseded lineage even when the obsolete wording was absent from the user query.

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

[0.7.0]: https://github.com/luoyeETH/episodag/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/luoyeETH/episodag/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/luoyeETH/episodag/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/luoyeETH/episodag/compare/v0.4.0...v0.4.2
[0.4.0]: https://github.com/luoyeETH/episodag/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/luoyeETH/episodag/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/luoyeETH/episodag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/luoyeETH/episodag/releases/tag/v0.1.0
