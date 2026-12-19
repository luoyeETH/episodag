# episodag

[![CI](https://github.com/luoyeETH/episodag/actions/workflows/ci.yml/badge.svg)](https://github.com/luoyeETH/episodag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/core%20deps-0%20(stdlib%20only)-2ea44f)](./pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

**Switch models. Keep your memory.**

*Git for AI Memory* — a local-first, model-agnostic SQLite causal-episodic memory layer, deterministic context compiler, and built-in MCP server that lets your AI agents share continuous, auditable memory across models, tools, and sessions.

**Zero external databases. Zero mandatory API keys. 100% pure Python stdlib core.**

---

## The Problem: Context Dies When You Switch Models

Suppose you spend today building a service in **Claude Code**. Over the session, you debate the architecture, choose SQLite over PostgreSQL for offline portability, try and reject two caching strategies, fix three bugs, and leave two follow-up tasks for tomorrow.

Tomorrow your Claude quota runs out, so you switch to **Codex** or **Cursor** and type:

> *"Continue yesterday's work."*

Without a shared, model-independent memory layer, the new agent starts from scratch—and you spend twenty minutes re-explaining decisions, preferences, and dead ends.

With `episodag` mounted over MCP against a single local SQLite file, the next agent immediately knows:

- **Where the project currently stands** and what was finished vs. pending.
- **Why** you chose SQLite over PostgreSQL—linked to the underlying constraints and episodes.
- **Which approaches were already tried and rejected**, so the agent does not repeat dead ends.
- **Which bugs remain open** and what caused them.
- **Your durable coding style and preferences**, separated from superseded historical facts.
- **What you planned to do next.**

---

## Cross-Agent Memory Architecture

```mermaid
flowchart LR
    CC["Claude Code"] --> MCP["episodag MCP Server (stdio)"]
    CX["Codex"] --> MCP
    CU["Cursor"] --> MCP
    OT["Other AI Clients / Python SDK"] --> MCP

    MCP --> Engine["Retrieval & Deterministic Context Compiler"]
    Engine --> DB[("Single Local SQLite DB (WAL + FTS5)")]

    DB --> Pref["Durable Preferences & Invariants"]
    DB --> Dec["Project Decisions & Bi-Temporal Beliefs"]
    DB --> Hist["Causal History, Episodes & Failed Attempts"]
```

For a deep dive into internal modules, schema design, scoring math, and compilation invariants, see [docs/architecture.md](./docs/architecture.md).

---

## Why `episodag`?

Most agent memory layers treat memory as a flat vector bucket or require cloud APIs and external graph databases on every write. When an agent makes a bad decision, you cannot inspect *why* a stale fact entered the prompt, *which* observation triggered a belief update, or *reproduce* the exact context bundle under a budget.

`episodag` treats agent memory like version-controlled source code (**Git for AI Memory**):

- **4 Explicit Memory Layers**: `working` scratchpad, append-only `episodic` event log, bi-temporal `semantic` beliefs (`valid_from` / `valid_to` + `recorded_at`), and typed causal DAG edges (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`).
- **Cycle-Free Causal Provenance & `explain()`**: Enforces acyclicity on lineage edges (`caused_by`, `derived_from`, `supersedes`), detects contradicting semantic beliefs automatically, closes superseded beliefs with `valid_to` while preserving full audit history, and traces minimal causal chains.
- **Deterministic Token-Budget Context Compiler**: Combines SQLite FTS5 BM25 + zero-dep TF-IDF cosine (plus optional pluggable `Embedder` & `Tokenizer` protocols) multiplicatively with causal proximity, layer-aware temporal decay, confidence, and pin priority—packing with exact 0/1 knapsack DP and returning a SHA-256 **`ProvenanceReceipt`** explaining every included and evicted candidate (`budget_exceeded`, `superseded`, `low_score`, `branch_excluded`, `not_yet_valid`, `layer_excluded`).
- **Git-Like Memory Branching**: `fork`, `checkout`, `diff`, `merge` (with semantic contradiction and causal cycle detection across `fail_on_conflict`, `ours`, `theirs`, and `latest_timestamp`), and atomic `snapshot` / `rollback` for speculative exploration.
- **Built-In Zero-Dep MCP Server**: Mount directly into Claude Code, Codex, or Cursor via `episodag serve-mcp` over `stdio` JSON-RPC 2.0 (supporting both newline-delimited JSON and `Content-Length` framing).
- **Pure Stdlib Core, Optional Adapters**: Zero third-party runtime dependencies in the core package; exact tokenizers (e.g., `tiktoken`), neural embeddings, and future extractors plug in via minimal PEP 544 protocols or optional extras without forcing cloud lock-in.

> **Honest status (`v0.7.0`):** Core local storage (Schema v5 with CJK FTS5 indexing, branch-scoped checkpoints, 4-level scopes & trust provenance), causal DAG, bi-temporal belief revision, **4-level hierarchical scope overrides (`session > project > workspace > global`)**, **source-trust anti-poisoning guardrails (`explicit_user_statement` > `agent_inferred` > `external_document`)**, **pluggable offline `MemoryExtractor` plugins**, branching/merging, **strict post-render token-budget compilation** (`exact` vs. `estimated` modes), query-level & node-level `explain`, **first-class cross-agent `checkpoint` / `handoff` / `resume` continuity**, streamlined CLI & 18-tool MCP server, and reproducible quality & 10k-node benchmarks ship today. The local web dashboard (`episodag dashboard`) and portable export/sync recipes are tracked openly on the [Roadmap](./docs/roadmap.md) and [Known Limitations](./docs/limitations.md).

---

## Comparison

| Capability | `episodag` | Mem0 | Graphiti | Flat Vector RAG |
| --- | --- | --- | --- | --- |
| External DB required | **None (single SQLite file)** | Vector DB / cloud | Neo4j / FalkorDB | Vector DB |
| Works 100% offline / zero API keys | **Yes (pure stdlib core)** | No (LLM on write) | No (LLM on write) | Optional |
| Cross-agent shared local store (MCP) | **Built-in `stdio` MCP** | Separate | Separate | No |
| Bi-temporal `as_of` time travel | **Yes (`valid_from`/`valid_to` + `recorded_at`)** | No | Yes | No |
| Cycle-enforced causal DAG & `explain()` | **Yes** | No | Partial | No |
| Deterministic token-budget compiler | **Yes (0/1 knapsack + SHA-256 receipt)** | Top-K only | Top-K only | Top-K only |
| Exact inclusion/eviction `ProvenanceReceipt` | **Yes** | No | No | No |
| Git-like `fork` / `diff` / `merge` / `rollback` | **Yes (with conflict detection)** | No | No | No |

---

## Installation

Requires **Python 3.11+** (tested on 3.11, 3.12, and 3.13) with SQLite FTS5 enabled (bundled with standard Python builds). Zero third-party core runtime dependencies.

```bash
git clone https://github.com/luoyeETH/episodag.git
cd episodag
pip install -e .
```

Or run directly from source without installing:

```bash
PYTHONPATH=src python3 -m episodag demo
```

---

## Quickstart

### 1. Share One Memory Store Across Claude Code, Codex, and Cursor (MCP)

Point every MCP-capable client at the **same local SQLite database**:

```json
{
  "mcpServers": {
    "episodag": {
      "command": "episodag",
      "args": ["serve-mcp", "--db", "/path/to/shared-memory.db"]
    }
  }
}
```

Or without a global install:

```json
{
  "mcpServers": {
    "episodag": {
      "command": "python3",
      "args": ["-m", "episodag", "serve-mcp", "--db", "/path/to/shared-memory.db"],
      "env": {
        "PYTHONPATH": "/path/to/episodag/src"
      }
    }
  }
}
```

#### Exposed MCP Tools (`v0.7.0`)

**Streamlined Cross-Agent & Lifecycle Tools**

| Tool | Purpose |
| --- | --- |
| `remember` | Save a memory with ergonomic layer/type inference, 4-level scope (`global`/`workspace`/`project`/`session`), causal links, and trust source |
| `recall` | Retrieve and compile a strict token-bounded context bundle with hierarchical scope override (`SCOPE_OVERRIDDEN`) & trust guardrails (`TRUST_BLOCKED`) |
| `forget` | Safely soft-close (audit-preserving default) or hard-prune memories while protecting pinned invariants and causal ancestors |
| `checkpoint` | Snapshot current working goal, completed/pending tasks, known issues, failed attempts, files, and next steps |
| `handoff` | Generate a deterministic, token-bounded cross-agent handoff dossier (`yaml` or `markdown`) with causal rationales |
| `resume` | Restore the latest checkpoint + structured handoff + compiled durable project/global context in one call |
| `explain` | Explain *why* memories were selected/excluded for a natural-language `query`, or trace a `node_id`'s causal lineage |
| `history` | Inspect chronological bi-temporal belief evolution (`active`, `superseded`, `forgotten`, `not_yet_valid`) for a subject & optional scope |
| `verify` | Refresh `last_verified` temporal freshness and optionally update `confidence` or promote source trust (`agent_inferred` → `explicit_user_statement`) |
| `conflicts` | List unresolved active belief contradictions, including untrusted writes blocked by `source_trust_guardrail` |
| `extract` | Distill structured memories from a raw transcript via the offline `MemoryExtractor` plugin (`dry_run` + trust-guardrail enforcement) |

**Backward-Compatible Low-Level Primitives (`memory_*`)**

| Tool | Purpose |
| --- | --- |
| `memory_ingest` | Store a `working`, `episodic`, or bi-temporal `semantic` node with causal links & auto-supersession |
| `memory_link` | Add a typed edge (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`) with cycle enforcement |
| `memory_compile` | Deterministically compile a token-bounded context bundle (`exact` rendered ceiling or `estimated` mode) + `ProvenanceReceipt` |
| `memory_explain` | Explain a `query` selection/eviction audit or a `node_id`'s causal lineage |
| `memory_branch` | Execute `list`, `fork`, `checkout`, `snapshot`, `list_snapshots`, `rollback`, `merge`, or `delete` |
| `memory_diff` | Diff two branches including semantic contradiction & cycle conflict preview |
| `memory_stats` | Inspect schema version, branch count, checkpoint count, layer distribution, edge counts, and DB size |

See [docs/case-studies/claude-code-to-codex-handoff.md](./docs/case-studies/claude-code-to-codex-handoff.md) and run `python3 examples/05_claude_to_codex_handoff.py` for a live two-session Claude Code → Codex MCP handoff walkthrough.

### 2. Python SDK

```python
from episodag import Episodag

with Episodag("agent_memory.db") as mem:
    # Pin a durable user preference / invariant
    mem.add_belief(
        "All agent memory must stay local-first with zero external DB daemons.",
        subject="project.storage",
        predicate="constraint",
        value="local-only",
        pinned=True,
        valid_from="2026-01-01T00:00:00Z",
        recorded_at="2026-01-01T00:00:00Z",
    )

    # Record an early architecture plan
    mem.add_belief(
        "Planned to use PostgreSQL for memory persistence.",
        subject="project.storage",
        predicate="engine",
        value="postgresql",
        valid_from="2026-01-02T00:00:00Z",
        recorded_at="2026-01-02T00:00:00Z",
    )

    # Record the observation that triggered a decision change
    episode = mem.add_episode(
        "PostgreSQL setup added Docker and migration friction for local CLI users.",
        valid_from="2026-01-05T10:00:00Z",
        recorded_at="2026-01-05T10:00:00Z",
    )

    # Automatic contradiction detection closes the old belief with valid_to while keeping audit history
    decision = mem.add_belief(
        "Chose single-file SQLite WAL + FTS5 for zero-setup offline portability.",
        subject="project.storage",
        predicate="engine",
        value="sqlite",
        valid_from="2026-01-05T10:15:00Z",
        recorded_at="2026-01-05T10:15:00Z",
        derived_from=[episode.node_id],
    )

    # Bi-temporal time travel: what did we believe before vs. after the decision?
    before = mem.list_nodes(subject="project.storage", predicate="engine", as_of="2026-01-03T00:00:00Z")
    after = mem.list_nodes(subject="project.storage", predicate="engine", as_of="2026-01-06T00:00:00Z")
    assert [n.value for n in before] == ["postgresql"]
    assert [n.value for n in after] == ["sqlite"]

    # Causal explanation
    print(mem.explain(decision.node_id).summary)

    # Deterministic token-bounded compilation with exact provenance receipt
    bundle = mem.compile(
        "why did we choose sqlite storage",
        max_tokens=80,
        as_of="2026-01-06T00:00:00Z",
    )
    print(bundle.text)
    print("Receipt hash:", bundle.receipt.determinism_hash)
    print("Evicted:", bundle.receipt.evicted_by_reason())
```

### 3. CLI Workflow

```bash
$ episodag init --db agent.db
Initialized episodag store at agent.db (schema v5, branch=main)

# Streamlined cross-agent handoff workflow (v0.6.0):
$ episodag remember "Use single-file SQLite WAL + FTS5 for offline portability." \
    --db agent.db --project my-app --kind decision \
    --subject my-app.storage --predicate engine --value sqlite --agent claude-code

$ episodag checkpoint --db agent.db --project my-app --agent claude-code \
    --goal "Ship deterministic local-first search with full CJK support" \
    --completed "Migrated storage plan from PostgreSQL to SQLite WAL + FTS5" \
    --pending "Add CJK regression tests" \
    --next-step "Run full unittest suite"

$ episodag handoff --db agent.db --project my-app --from-agent claude-code --to-agent codex --max-tokens 512
$ episodag resume  --db agent.db --project my-app --agent codex --max-tokens 768 --receipt
$ episodag history my-app.storage --db agent.db
```

Low-level primitives & query-level `explain`:

```bash
$ episodag ingest "Observed 950ms p99 write latency on us-east-1 primary" \
    --db agent.db --layer episodic \
    --valid-from 2026-01-10T09:00:00Z --recorded-at 2026-01-10T09:00:00Z
Ingested epi_56e6f8b829eb0e55 [episodic] branch=main tokens=15

$ episodag ingest "Primary DB write region is us-east-1" \
    --db agent.db --layer semantic \
    --subject db.region --predicate is --value us-east-1 \
    --valid-from 2026-01-01T00:00:00Z --recorded-at 2026-01-01T00:00:00Z
Ingested sem_3b6922e52a44218a [semantic] branch=main tokens=11

$ episodag ingest "Primary DB write region is eu-central-1" \
    --db agent.db --layer semantic \
    --subject db.region --predicate is --value eu-central-1 \
    --valid-from 2026-01-10T09:05:00Z --recorded-at 2026-01-10T09:05:00Z \
    --derived-from epi_56e6f8b829eb0e55
Ingested sem_8597b8cbfb271270 [semantic] branch=main tokens=12

$ episodag compile "primary db region latency" \
    --db agent.db --max-tokens 64 --as-of 2026-01-10T09:30:00Z --receipt
[episodic|epi_56e6f8b829eb0e55] Observed 950ms p99 write latency on us-east-1 primary
[semantic|sem_8597b8cbfb271270] (db.region is eu-central-1) Primary DB write region is eu-central-1
[edge] sem_8597b8cbfb271270 --derived_from--> epi_56e6f8b829eb0e55

--- Provenance Receipt ---
branch=main tokens=27/64 included=2 evicted=1 packing=knapsack compile_ms=1.42
determinism_hash=d2ce1d3e987a5b67c9c799064c0ab572a8c715b1889d6101aa46ed43384e471b
evicted_by_reason={'superseded': 1}
  - sem_3b6922e52a44218a (main) [superseded] cost=11 score=0.0000 superseded_by=sem_8597b8cbfb271270
$ episodag explain "为什么项目选择 SQLite?" --db agent.db --max-tokens 512
query: 为什么项目选择 SQLite?
branch: main
budget: 512
used_tokens: 172 (rendered=172, content=52, mode=exact, tokenizer=default-estimated/estimated)

selected:
  - memory: 用户要求所有数据本地保存
    node_id: sem_58a08cde0d15ab68
    score: 0.0396
    tokens: 48
    reason: user_preference
  - memory: 项目要求离线运行，选择 SQLite
    node_id: sem_60890236cb82aa7c
    score: 0.8984
    tokens: 40
    reason: semantic_match
  - memory: 放弃 PostgreSQL 以降低部署成本
    node_id: epi_26e93ce330c59c34
    score: 0.0230
    tokens: 48
    reason: causal_dependency
    causal_anchor: sem_60890236cb82aa7c

excluded:
  - memory: 早期计划使用 MySQL
    node_id: sem_b81bcb54a12e8e0f
    reason: superseded
    detail: superseded_by=sem_60890236cb82aa7c
```

Available CLI commands: `remember`, `recall`, `forget`, `checkpoint`, `handoff`, `resume`, `history`, `verify`, `conflicts`, `extract`, `explain` (supports both natural-language queries and `node_id`), `init`, `ingest`, `link`, `compile`, `branch` (`list`, `fork`, `checkout`, `snapshot`, `snapshots`, `rollback`, `delete`), `diff`, `merge`, `gc`, `stats`, `serve-mcp`, and `demo`. Every command supports `--json` and returns non-zero exit codes on `CycleError` or `MergeConflictError`.

---

## Engineering Documentation

| Document | Focus |
| --- | --- |
| [Architecture Overview](./docs/architecture.md) | Storage schema, 4-layer model, multiplicative scoring, knapsack compiler, branching, and MCP bridge |
| [ADR 001: Why SQLite](./docs/design-decisions/001-why-sqlite.md) | Single-file SQLite WAL + FTS5 vs. PostgreSQL, Neo4j, and vector databases |
| [ADR 002: Why a Causal DAG](./docs/design-decisions/002-why-causal-dag.md) | Cycle-enforced provenance edges, `explain()`, causal dependency pulling, and safe GC |
| [ADR 003: Token Budget Strategy](./docs/design-decisions/003-token-budget-strategy.md) | 0/1 knapsack DP, pluggable tokenizers, audit of `v0.4.2` content-only counting, and `v0.5.0` exact rendered budgets |
| [ADR 004: Memory Supersession](./docs/design-decisions/004-memory-supersession.md) | Bi-temporal belief revision, non-destructive history, preference drift, and scoped exceptions |
| [Known Limitations & Non-Goals](./docs/limitations.md) | Candid catalog of current `v0.7.0` blind spots, scaling boundaries, and what we intentionally will not build |
| [Roadmap (`v0.5.0` → `v1.0.0`)](./docs/roadmap.md) | Version milestones from strict token budgets & cross-agent handoff through scopes and local dashboard |
| [Benchmarks & Evaluation Plan](./docs/benchmarks/README.md) | Reproducible 10k-node systems benchmark + retrieval/temporal accuracy evaluation suite |
| [Case Study: Claude Code → Codex Handoff](./docs/case-studies/claude-code-to-codex-handoff.md) | Live cross-model continuity walkthrough using `v0.6.0` `remember` / `checkpoint` / `handoff` / `resume` |

---

## Roadmap Snapshot

| Version | Status | Focus |
| --- | --- | --- |
| **`v0.5.0`** | **Shipped** | Strict post-render token budget enforcement (`exact` / `estimated`), CJK FTS5 + TF-IDF indexing (Schema v3), query-level `explain`, and reproducible memory quality benchmarks |
| **`v0.6.0`** | **Shipped** | First-class cross-agent handoff (`checkpoint`, `handoff`, `resume`), Schema v4 branch-scoped checkpoints, streamlined CLI & MCP tools (`remember`, `recall`, `forget`, `history`, `explain`), and live Claude Code → Codex demo |
| **`v0.7.0`** | **Shipped** | Schema v5 4-level hierarchical scopes (`global`/`workspace`/`project`/`session`), source-trust anti-poisoning guardrails (`verify`/`conflicts`), and pluggable offline `MemoryExtractor` plugins (`extract`) |
| **`v0.8.0`** | **Next** | Local web UI (`episodag dashboard`) with interactive Knowledge Graph, Timeline, Branch diff, Playground, and Conflict resolver |
| **`v0.9.0`** | Planned | Export/import, migration, snapshot backup, and portable local-first sync |
| **`v1.0.0`** | Planned | Stable Python/CLI/MCP APIs, adapter plugin ecosystem, and GA release |

Full details and explicit non-goals live in [docs/roadmap.md](./docs/roadmap.md).

---

## Benchmarks (`v0.5.0` Verified Results)

### 1. Memory Quality Evaluation (`benchmarks/eval_memory.py`)

Reproducible bilingual coding-agent continuity benchmark (`204` nodes including `180` distractors, `20` queries covering causal rationale, bi-temporal `as_of`, belief supersession, Chinese/CJK queries, tight budgets, and Codex handoff — all baselines bounded under the **exact same rendered token ceiling**):

```bash
PYTHONPATH=src python3 benchmarks/eval_memory.py
```

| Method | Recall@K | Prec@K | Temporal Acc | Contradiction Acc | Causal Recall | CJK Recall | Gold / 1k Tokens | Determinism | Rendered Budget | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `concat_recent` | 5.8% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.67 | 20/20 | 20/20 | 44.41 |
| `sqlite_fts5` | 87.5% | 29.8% | 0.0% | 0.0% | 66.7% | 83.3% | 5.80 | 20/20 | 20/20 | **2.65** |
| `flat_vector` | 87.5% | 24.4% | 0.0% | 0.0% | 66.7% | 83.3% | 5.31 | 20/20 | 20/20 | 59.29 |
| `episodag_greedy` | **97.5%** | **33.8%** | **100.0%** | **90.0%** | **83.3%** | **100.0%** | **6.65** | 20/20 | 20/20 | 17.77 |
| `episodag_knapsack` | **97.5%** | 33.3% | **100.0%** | **90.0%** | **83.3%** | **100.0%** | 6.59 | 20/20 | 20/20 | 22.00 |

### 2. Systems Scale Benchmark (10,000 Nodes + 5,000 Causal Edges)

Reproducible on-disk SQLite WAL + FTS5 benchmark (`PYTHONPATH=src python3 benchmarks/bench_compile.py`, Python 3.13.5, SQLite 3.46.1, seed `42`, `max_tokens=512`, `budget_mode="exact"`, 100 timed queries):

| Metric | Measured Result |
| --- | --- |
| Batch ingest (10,000 nodes + FTS5 triggers) | **827.23 ms** (`12,088.5 nodes/sec`) |
| Causal DAG edge batch load (5,000 edges) | **70.33 ms** |
| Full branch `fork()` (10,000 nodes + 5,000 edges) | **200.21 ms** |
| On-disk SQLite database size (10k nodes + 10k fork) | **18.03 MB** |
| `compile()` latency — `knapsack` (p50 / p95 / p99) | **35.91 ms** / **45.68 ms** / **53.51 ms** |
| `compile()` latency — `greedy` (p50 / p95 / p99) | **35.65 ms** / **44.52 ms** / **46.97 ms** |
| Determinism verification (`determinism_hash` + `bundle.text`) | **100 / 100 identical** |
| Strict post-render ceiling (`tokenizer.count_tokens(bundle.text) <= 512`) | **100 / 100 passed** |

Full methodology, dataset details, and `LongMemEval` / `LoCoMo` runner instructions live in [docs/benchmarks/README.md](./docs/benchmarks/README.md).

---

## Examples & Tests

```bash
# Run all 43 unit, invariant, rendered-budget, CJK, branching, handoff, scope/trust, CLI, and live MCP tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run all 6 end-to-end Python examples
python3 examples/01_belief_revision_and_explain.py
python3 examples/02_speculative_branching.py
python3 examples/03_mcp_stdio_client.py
python3 examples/04_custom_embedder_hook.py
python3 examples/05_claude_to_codex_handoff.py
python3 examples/06_scoped_preferences_and_trust_guardrails.py
```

---

## Pluggable `Tokenizer` & `Embedder` Protocols

`episodag` keeps its core 100% pure Python stdlib (`DefaultTokenizer` in `estimated` mode + hybrid BM25/TF-IDF), while shipping ergonomic exact tokenizer adapters (`CallableTokenizer` and optional `TiktokenTokenizer` via `pip install 'episodag[tiktoken]'`) and an `Embedder` protocol:

```python
from collections.abc import Sequence
from episodag import CallableTokenizer, Episodag, TiktokenTokenizer

class CustomEmbedder:
    model_name = "my-embedder-v1"
    def embed(self, text: str) -> Sequence[float]:
        ...  # Vectors are cached automatically in SQLite node_embeddings

# Optional exact BPE counting (requires `pip install 'episodag[tiktoken]'`):
# tok = TiktokenTokenizer("cl100k_base")
tok = CallableTokenizer(lambda s: len(s.split()), name="word-exact", mode="exact")

mem = Episodag("memory.db", tokenizer=tok, embedder=CustomEmbedder())
```

---

## Verifiable Agent Stack

`episodag` is part of the **Verifiable Agent Stack** — five zero-lock-in, locally testable infrastructure primitives covering each boundary of the production agent lifecycle:

| Boundary | Repository | Description |
| --- | --- | --- |
| **Value & Web3** | [`txward`](https://github.com/luoyeETH/txward) | Deterministic x402 payment, EVM calldata & ERC-8004 policy firewall |
| **Tool Contracts** | [`mcp-ratchet`](https://github.com/luoyeETH/mcp-ratchet) | Zero-LLM CI contract lockfile, rug-pull scanner & context-tax gate for MCP servers |
| **Inference & Streaming** | [`routevcr`](https://github.com/luoyeETH/routevcr) | Single-binary Go multi-model router, budget breaker & deterministic SSE VCR proxy |
| **State & Context** | [`episodag`](https://github.com/luoyeETH/episodag) | Local-first SQLite causal-episodic memory, deterministic context compiler & MCP server |
| **Eval & Observability** | [`trajgauge`](https://github.com/luoyeETH/trajgauge) | Deterministic agent trajectory evaluator, structural divergence differ & CI profiler |

---

## License

MIT — Copyright (c) 2026 [luoyeETH](https://github.com/luoyeETH). See [LICENSE](./LICENSE).
