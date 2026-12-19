# `episodag` Architecture

> **Positioning:** *Switch models. Keep your memory.* — **Git for AI Memory.**
>
> This document describes the internal architecture of `episodag` as implemented in `v0.7.0`, along with clearly labeled extensions planned for `v0.8.0`–`v1.0.0`.

---

## 1. Design Principles

1. **Local-first & model-agnostic**: Memory lives in a single SQLite file on disk, owned by the user rather than locked inside a single model vendor's chat history or hosted memory API. Any MCP-capable client (Claude Code, Codex, Cursor, custom Python agents) reads and writes the same store.
2. **Zero-dependency standard-library core**: Everything under `src/episodag/` runs on pure Python 3.11+ stdlib (`sqlite3`, `json`, `hashlib`, `math`, `re`, `dataclasses`, `argparse`). Exact tokenizers (`tiktoken`), neural embeddings, and future auto-extractors attach via optional PEP 544 protocols or optional package extras.
3. **Auditability over magic**: Every memory belief carries bi-temporal validity (`valid_from`, `valid_to`, `recorded_at`), causal provenance edges, and explicit supersession chains. Every compiled context window produces a deterministic `ProvenanceReceipt` with a SHA-256 `determinism_hash`.
4. **Git semantics for agent state**: Speculative agent planning is isolated with `fork`, inspected with `diff`, reconciled with conflict-aware `merge`, and protected by atomic `snapshot` / `rollback`.

---

## 2. System Topology & Module Map

```mermaid
flowchart TB
    subgraph Clients["AI Agents & Developer Interfaces"]
        CC["Claude Code / Codex / Cursor"]
        CLI["episodag CLI (cli.py)"]
        SDK["Python SDK (Episodag facade)"]
    end

    CC -->|"JSON-RPC 2.0 over stdio"| MCP["MCPServer (mcp_server.py)"]
    CLI --> Facade["Episodag (memory.py)"]
    SDK --> Facade
    MCP --> Facade

    subgraph Core["Core Engine (Pure Python Stdlib)"]
        Graph["CausalGraph (graph.py)\nCycle checks, explain(), supersession"]
        Branch["BranchManager (branching.py)\nfork, diff, merge, snapshot, rollback"]
        Scorer["HybridScorer (scoring.py)\nBM25 + TF-IDF + optional Embedder"]
        Compiler["ContextCompiler (compiler.py)\n0/1 Knapsack / Greedy + ProvenanceReceipt"]
        Models["Models & Protocols (models.py)\nMemoryNode, CausalEdge, Tokenizer, Embedder"]
    end

    Facade --> Graph
    Facade --> Branch
    Facade --> Compiler
    Compiler --> Scorer
    Compiler --> Graph
    Scorer --> Graph

    subgraph Persistence["SQLite WAL + FTS5 Storage (storage.py)"]
        Tables["branches, nodes, edges, kv_state"]
        FTS["nodes_fts (FTS5 external-content + triggers)"]
        Snaps["snapshots, snapshot_nodes, snapshot_edges"]
        Emb["node_embeddings (optional vector cache)"]
    end

    Facade --> Persistence
    Graph --> Persistence
    Branch --> Persistence
    Scorer --> Persistence
    Compiler --> Persistence
```

### Source Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `src/episodag/tokenizers.py` | Zero-dependency calibrated `DefaultTokenizer` (`estimated` mode), `CallableTokenizer`, optional lazy-imported `TiktokenTokenizer` (`exact` mode), and `Tokenizer` PEP 544 protocol. |
| `src/episodag/models.py` | Immutable dataclasses (`MemoryNode`, `CausalEdge`, `MemoryScope`, `MemorySource`, `MemoryType`, `ScopeContext`, `BeliefConflict`, `ExtractedMemory`, `ExtractionReport`, `ScoreBreakdown`, `ContextBundle`, `ProvenanceReceipt`, `Explanation`, `QueryExplanation`, `Checkpoint`, `HandoffDecision`, `HandoffPacket`, `ResumePacket`, `ForgetResult`, `HistoryEntry`, `SubjectHistory`, `BranchDiff`, `MergeResult`, `GCReport`), deterministic SHA-256 ID/content hashing, and `Embedder` protocol. |
| `src/episodag/storage.py` | SQLite connection lifecycle, WAL/PRAGMA setup, versioned migrations (`SCHEMA_VERSION = 5` with multilingual CJK `search_terms` FTS5 indexing, branch-scoped `checkpoints`, and 4-level scopes + trust provenance columns), nested savepoint transactions, external-content FTS5 triggers, bi-temporal queries, and embedding cache CRUD. |
| `src/episodag/graph.py` | Cycle enforcement on causal lineage edges (`caused_by`, `derived_from`, `supersedes`), deterministic BFS traversal (`ancestors`, `descendants`, `batch_ancestor_distances`, `causal_distances`), `explain(node_id)`, scope-isolated `beliefs_contradict()`, source-trust-guarded `reconcile_belief()`, and unresolved `list_conflicts()`. |
| `src/episodag/scoring.py` | Zero-dependency `TfidfCosineScorer` and multiplicative `HybridScorer` blending SQLite FTS5 BM25, TF-IDF cosine, optional cached vector similarity, causal hop proximity, `last_verified`-aware temporal decay, confidence, and pin priority. |
| `src/episodag/compiler.py` | Deterministic `ContextCompiler` orchestrating candidate collection, cross-branch, 4-level scope (`SCOPE_EXCLUDED` / `SCOPE_OVERRIDDEN`), source-trust (`TRUST_BLOCKED`), and bi-temporal eviction auditing, pinned allocation, 0/1 knapsack DP / greedy packing, causal prerequisite pulling, strict post-render verification, and SHA-256 `ProvenanceReceipt` generation. |
| `src/episodag/handoff.py` | Cross-agent continuity engine (`HandoffEngine`) powering `remember`, `recall`, `forget` (soft/hard with pinned & causal-ancestor guards), `checkpoint`, token-bounded `handoff` (`yaml`/`markdown`), single-call `resume`, and scoped bi-temporal `history`. |
| `src/episodag/extractors.py` | PEP 544 `MemoryExtractor` protocol, built-in zero-dependency offline `RuleBasedExtractor` (preserving speaker trust boundaries), and `CallableExtractor` adapter for optional custom or LLM extractors. |
| `src/episodag/branching.py` | `BranchManager` implementing `fork`, `checkout`, `delete_branch`, immutable `snapshot` / atomic `rollback` (preserving nodes, scopes/provenance, edges, and checkpoints), structural & semantic `diff`, and conflict-aware `merge` (`fail_on_conflict`, `ours`, `theirs`, `latest_timestamp`). |
| `src/episodag/memory.py` | High-level `Episodag` context-managed facade unifying ingestion, cross-agent handoff workflows, `verify()`, `conflicts()`, `extract_transcript()`, graph queries, compilation, branching, and ancestor-preserving `gc()`. |
| `src/episodag/mcp_server.py` | Zero-dependency JSON-RPC 2.0 `stdio` MCP server supporting both newline-delimited JSON and `Content-Length` framing, exposing 11 streamlined workflow & lifecycle tools alongside 7 backward-compatible `memory_*` tools (`18` total). |
| `src/episodag/cli.py` | `argparse`-based CLI exposing `remember`, `recall`, `forget`, `checkpoint`, `handoff`, `resume`, `history`, `verify`, `conflicts`, `extract`, `explain`, `init`, `ingest`, `link`, `compile`, `branch`, `diff`, `merge`, `gc`, `stats`, `serve-mcp`, and `demo` with `--json` output and deterministic exit codes. |

---

## 3. Data Model & Four-Layer Memory Architecture

Every memory item is represented as a frozen `MemoryNode` scoped to a `branch` and assigned to one of three storage layers, connected by a fourth relational layer of typed edges:

| Layer | ID Prefix | Intended Semantics | Decay Half-Life (Default) |
| --- | --- | --- | --- |
| `working` | `wrk_` | Short-lived task scratchpad, active plan, in-flight debugging state | `1.0` day |
| `episodic` | `epi_` | Append-only observations, tool outcomes, incidents, failed attempts | `14.0` days |
| `semantic` | `sem_` | Bi-temporal structured beliefs `(subject, predicate, value)`, architecture decisions, durable preferences | `90.0` days |
| *Causal DAG* | `edg_` | Typed directed edges (`caused_by`, `derived_from`, `supersedes`, `supports`, `contradicts`) | N/A |

### Bi-Temporal Time Model

Every node tracks two independent time axes:

- **Valid time (`valid_from`, `valid_to`)**: When a fact was true in the real world (half-open interval `[valid_from, valid_to)` where `valid_to IS NULL` means currently active).
- **Transaction / System time (`recorded_at`)**: When `episodag` learned about the fact.

Queries at an arbitrary historical point (`as_of`, optional `recorded_as_of`) reconstruct exactly what was true—and what the agent knew—at that timestamp without destructive updates.

### Deterministic Identifiers

- `content_hash`: SHA-256 of canonical sorted JSON over `(layer, content, lower(subject), lower(predicate), value)`.
- `node_id`: `<prefix>_<sha256[:16]>` over canonical JSON including `valid_from`, `recorded_at`, and optional batch salt (unless overridden by caller).
- `edge_id`: `edg_<sha256[:16]>` over `source_id|edge_type|target_id`.

---

## 4. SQLite Storage & Schema (`v5`)

`Storage` configures every SQLite connection with:

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
PRAGMA busy_timeout = 5000;
```

Nested transactions use explicit `BEGIN` / `SAVEPOINT sp_N` / `RELEASE` / `ROLLBACK TO` semantics rather than SQLite's implicit Python autocommit behavior.

### Core Tables & Indexes

- **`branches(name PK, parent_branch, forked_at, description)`**: Branch registry seeded with `main`.
- **`nodes(...)`** *(Schema `v5`)*: Composite uniqueness on `(branch, node_id)` with `ON DELETE CASCADE` from `branches`, first-class scope & trust provenance columns (`scope`, `scope_id`, `source`, `memory_type`, `last_verified`), and composite indexes for temporal range (`(branch, valid_from, valid_to)`), scope/belief reconciliation (`(branch, scope, scope_id, subject, predicate, valid_to)`), scope validity (`(branch, scope, scope_id, valid_to)`), layer/validity (`(branch, layer, valid_to, valid_from)`), pinned scan (`(branch, pinned, valid_to)`), and recent-layer fallback (`(branch, layer, recorded_at DESC)`).
- **`edges(...)`**: Composite uniqueness on `(branch, edge_id)` and `(branch, source_id, target_id, edge_type)`, with foreign keys to `nodes(branch, node_id) ON DELETE CASCADE` and outgoing/incoming indexes.
- **`nodes_fts`**: External-content FTS5 virtual table over `(content, subject, predicate, value, tags_text, search_terms)` (`content='nodes', content_rowid='id', tokenize='porter unicode61'`) synchronized automatically by `AFTER INSERT`, `AFTER DELETE`, and `AFTER UPDATE` triggers. For rows containing CJK characters, `search_terms` stores space-separated character bigrams/unigrams (empty string for ASCII-only rows).
- **`snapshots` / `snapshot_nodes` / `snapshot_edges` / `snapshot_checkpoints`**: Immutable branch checkpoints for atomic `rollback()` and automatic pre-merge safety snapshots.
- **`checkpoints(branch, checkpoint_id, project, agent, goal, ...)`** *(Schema `v4`)*: Branch-scoped working-state snapshots storing completed/pending tasks, known issues, failed attempts, relevant files, and next steps with composite index `(branch, project, created_at DESC, checkpoint_id ASC)`.
- **`node_embeddings(branch, node_id, model, vector_json)`**: Per-model embedding cache keyed by `(branch, node_id, model)` so optional `Embedder` plugins compute each vector once.
- **`kv_state(key PK, value)`**: Stores runtime pointers such as `current_branch`.
- **Views**: `v_active_nodes`, `v_semantic_beliefs`, `v_branch_summary`.

> **Shipped in `v0.7.0` (Schema `v5`):** Additive migration introducing `scope`, `scope_id`, `source`, `memory_type`, and `last_verified` on `nodes` and `snapshot_nodes` with automatic backfill from existing `v1`–`v4` rows.

---

## 5. Causal DAG Engine (`graph.py`)

Edges fall into two structural categories:

- **DAG-enforced lineage edges (`DAG_EDGE_TYPES`)**: `caused_by`, `derived_from`, `supersedes`. Before inserting any lineage edge `u -> v`, `CausalGraph._find_cycle_if_added()` runs a BFS from `v` over outgoing lineage edges; if `u` is reachable, `CycleError` is raised with the exact cycle path `u -> ... -> u`. Self-loops are always rejected.
- **Epistemic edges**: `supports`, `contradicts`. These capture corroboration and conflict without constraining cyclic mutual contradiction.

### Key Operations

- **`explain(node_id)`**: Computes the minimal ancestor subgraph over `CAUSAL_CHAIN_EDGE_TYPES` (`caused_by`, `derived_from`), orders nodes topologically from root cause to target (breaking ties deterministically by `valid_from`, `recorded_at`, `node_id`), and attaches `supporting`, `contradicting`, `supersedes`, and `superseded_by` dossiers.
- **`batch_ancestor_distances(node_ids, max_depth)`**: Expands causal frontiers level-by-level using batched `IN (...)` queries (`get_edges_from_many`) to eliminate N+1 SQLite round-trips during context compilation.
- **`reconcile_belief(node)`**: When a new open-ended semantic belief with a `subject` is ingested, detects active conflicting beliefs via `beliefs_contradict()` and (when `auto_supersede=True` and `new.valid_from >= old.valid_from`) closes old beliefs by setting `valid_to` and `superseded_by`, linking `SUPERSEDES` and `CONTRADICTS` edges in the same transaction.

---

## 6. Hybrid Deterministic Scoring (`scoring.py`)

`HybridScorer.score_candidates()` computes an inspectable `ScoreBreakdown` for every eligible active candidate sorted deterministically by `node_id` before scoring (ensuring IDF and floating-point sums are order-independent):

1. **Normalized BM25**: Maps SQLite FTS5's negative BM25 rank $r \le 0$ ($p = \max(0, -r)$) into $[0, 1]$ by blending smooth saturation with query-relative scaling against $p_{\max}$:
   $$\text{bm25} = 0.5 \cdot \frac{p}{2.0 + p} + 0.5 \cdot \frac{p}{p_{\max}}$$
2. **TF-IDF Cosine**: Zero-dependency log-TF smoothed-IDF cosine over `content + subject + predicate + value + tags` (supporting both Latin words and CJK bigrams) across the candidate set using `math.fsum`.
3. **Optional Vector Cosine**: If an `Embedder` is configured, computes query embedding and looks up (or lazily caches) node embeddings in `node_embeddings`.
4. **Blended Text Relevance**: Weighted average of active lexical/vector channels scaled into $[\text{base\_relevance}, 1.0]$ (default `base_relevance = 0.02`, weights `0.55 / 0.45` without embedder or `0.55 / 0.45 / 0.35` with embedder). Empty queries default to `1.0`.
5. **Causal Proximity**: Shortest undirected hop distance $h \in \{0, 1, \dots, \text{max\_causal\_hops}\}$ from the top lexical/vector (or pinned) seeds:
   $$\text{causal\_proximity} = 1 + \frac{\text{causal\_boost}}{1 + h} \quad (\text{default } \text{causal\_boost}=0.45)$$
6. **Layer-Aware Temporal Decay**: Exponential decay from `valid_from` to `as_of` with layer-specific half-lives and query-time floors (`1d` / floor `0.05` for `working`; `30d` / floor `0.45` for `episodic`; `180d` / floor `0.70` for `semantic`) so durable decisions and historical failure episodes are never drowned out by unrelated recent scratchpad notes.
7. **Confidence & Pin Factors**: $\text{confidence\_factor} = 0.25 + 0.75 \cdot c$, $\text{pin\_boost} = 2.0$ if pinned else $1.0$.
8. **Final Multiplicative Score**:
   $$\text{final\_score} = \text{round}(\text{text\_rel} \times \text{causal\_prox} \times \text{decay} \times \text{conf\_factor} \times \text{pin\_boost}, 12)$$
   Ties break strictly on ascending `node_id`.

---

## 7. Deterministic Context Compiler (`compiler.py`)

`ContextCompiler.compile()` transforms a query and a hard `max_tokens` ceiling into a `(ContextBundle, ProvenanceReceipt)` pair in six deterministic stages:

1. **Candidate Gathering & Audit Classification**:
   - Pulls FTS5 lexical hits on the target branch (including superseded rows so they appear in `receipt.evicted` as `superseded`).
   - Pulls active `pinned` nodes, up to 16 recent `working` nodes, and a recent-node fallback (`recent_fallback_limit = 32`) when queries are empty or sparse.
   - Expands causal ancestors up to `max_causal_depth` for top seed nodes so upstream causes enter scoring.
   - When `branch_count() > 1` and `audit_other_branches=True`, audits matching active nodes on other branches as `branch_excluded`.
   - Every filtered node receives a typed `EvictionReason`: `not_yet_valid`, `superseded`, `layer_excluded`, or `branch_excluded`.
2. **Multiplicative Scoring**: Scores all active eligible candidates via `HybridScorer`.
3. **Pinned Allocation**: Packs `pinned` nodes first in deterministic order while respecting `max_tokens`; oversized pinned nodes are evicted as `budget_exceeded`.
4. **Budget Packing (`knapsack` or `greedy`)**:
   - **`knapsack` (default)**: Exact 0/1 knapsack dynamic programming using integer micro-score weights (`round(final_score * 1e6)`), guarded by `_KNAPSACK_DP_CELL_LIMIT = 250_000`. Above that cell limit, deterministically falls back to the better of value-density greedy vs. score-order greedy (a classic deterministic $1/2$-approximation).
   - **`greedy`**: Packs candidates strictly in `(-final_score, node_id)` order.
5. **Causal Prerequisite Pull**: For selected items, pulls missing direct causal ancestors if budget remains—or swaps out strictly lower-value, non-pinned, non-protected leaves (`victim.score < 0.5 * anchor.score`) when doing so fits the ancestor cleanly.
6. **Rendering & Determinism Hashing**:
   - Emits deterministic text lines (`[layer|node_id|...] (subject predicate value) content` followed by `[edge] src --type--> dst` for induced edges between included nodes).
   - Computes `determinism_hash = SHA-256(canonical_json(query, branch, as_of, budget, included, evicted, edges, text))`.

> **Shipped in `v0.5.0`:** In default `budget_mode="exact"`, `ContextCompiler` counts rendered item framing + newline overhead during packing, runs a final post-render recount on `bundle.text` with deterministic re-trimming if needed, omits overflowing `[edge]` lines before exceeding `max_tokens`, and reports `rendered_tokens`, `content_tokens`, `budget_mode`, `tokenizer_name`, and `tokenizer_mode` in `ProvenanceReceipt`. See [ADR 003](./design-decisions/003-token-budget-strategy.md).

---

## 8. Git-Like Branching, Merging & Garbage Collection

- **`fork(new_branch, from_branch)`**: Atomically copies branch nodes, edges, and cached embeddings into an isolated namespace inside one SQLite transaction.
- **`snapshot()` / `rollback(snapshot_id)`**: Captures immutable rows in `snapshot_nodes` / `snapshot_edges` and restores a branch atomically. Every `merge()` automatically creates a `pre_merge_snapshot_id` first.
- **`diff(branch_a, branch_b)`**: Produces deterministic `added_nodes`, `removed_nodes`, `modified_nodes`, `added_edges`, `removed_edges`, and `potential_conflicts` across three conflict classes:
  - `semantic_contradiction`: Competing active beliefs on the same `(subject, predicate)`.
  - `node_divergence`: Same `node_id` mutated differently across branches (ignoring harmless mutual supersession timestamps).
  - `causal_cycle`: Union of DAG edges from both branches would introduce a cycle.
- **`merge(source, target, strategy)`**: Supports `fail_on_conflict`, `ours`, `theirs`, and `latest_timestamp`. Always aborts on `causal_cycle`.
- **`gc()`**: Prunes expired `working` scratchpad nodes and/or superseded beliefs while automatically preserving pinned nodes and all causal ancestors of surviving active nodes (`preserve_causal_ancestors=True`).

---

## 9. MCP Server (`mcp_server.py`)

`MCPServer` implements JSON-RPC 2.0 over `stdio` without any third-party MCP SDK:

- Negotiates MCP protocol versions (`2024-11-05`, `2025-03-26`, `2025-06-18`).
- Auto-detects both newline-delimited JSON and LSP-style `Content-Length` framing per message.
- Returns both human-readable JSON text in `content` and structured payloads in `structuredContent`, mapping `CycleError` and `MergeConflictError` to rich structured tool errors.
- Exposes 11 streamlined cross-agent & lifecycle tools (`remember`, `recall`, `forget`, `checkpoint`, `handoff`, `resume`, `explain`, `history`, `verify`, `conflicts`, `extract`) alongside 7 backward-compatible low-level primitives (`memory_ingest`, `memory_link`, `memory_compile`, `memory_explain`, `memory_branch`, `memory_diff`, `memory_stats`).
