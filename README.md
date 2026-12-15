# episodag

[![CI](https://github.com/luoyeETH/episodag/actions/workflows/ci.yml/badge.svg)](https://github.com/luoyeETH/episodag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/runtime%20deps-0%20(stdlib%20only)-2ea44f)](./pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

**Deterministic SQLite Causal-Episodic Memory & Context Compiler (+ Built-in MCP Server).**

Local-first agent memory with typed causal provenance, bi-temporal belief revision, Git-like memory branching, and deterministic token-budget context compilation — **zero external databases, zero mandatory LLM or API keys, 100% pure Python stdlib core**.

---

## Why `episodag`?

Most agent memory layers treat memory as a flat vector bucket or require cloud APIs and external graph databases on every write. When an agent makes a bad decision, you cannot explain *why* a stale fact entered the prompt, *which* observation caused a belief update, or *reproduce* the exact context window under a strict token budget.

`episodag` models agent state as a local-first SQLite **Causal-Episodic DAG** paired with a **deterministic context compiler**:

- **4 Explicit Memory Layers**: `working` scratchpad, append-only `episodic` event log, bi-temporal `semantic` belief nodes (`valid_from` / `valid_to` + `recorded_at`), and typed causal DAG edges (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`).
- **Cycle-Free Causal Provenance & `explain()`**: Enforces acyclicity on causal lineage edges, detects contradicting semantic beliefs automatically, closes superseded beliefs with `valid_to` while preserving full audit history, and traces minimal causal chains.
- **Deterministic Token-Budget Context Compiler**: Combines SQLite FTS5 BM25 + zero-dep TF-IDF cosine (plus optional pluggable `Embedder` & `Tokenizer` protocols) multiplicatively with causal proximity, layer-aware temporal decay, confidence, and pin priority — packing under a hard `used_tokens <= max_tokens` ceiling with exact 0/1 knapsack DP and returning a SHA-256 **`ProvenanceReceipt`** explaining every included and evicted candidate (`budget_exceeded`, `superseded`, `low_score`, `branch_excluded`, `not_yet_valid`, `layer_excluded`).
- **Git-Like Memory Branching**: `fork`, `checkout`, `diff`, `merge` (with semantic contradiction & causal cycle detection across `fail_on_conflict`, `ours`, `theirs`, and `latest_timestamp`), and atomic `snapshot` / `rollback` for safe speculative planning.
- **Built-in Zero-Dep MCP Server**: Mount directly into Claude Code, Cursor, or Codex via `episodag serve-mcp` over `stdio` JSON-RPC 2.0 (supporting both newline-delimited JSON and `Content-Length` framing).

---

## Architecture

```mermaid
flowchart LR
    Agent["Agent / IDE Client"] -->|"Python SDK / CLI / MCP stdio"| Facade["Episodag Engine"]

    subgraph Store["SQLite WAL + FTS5 Store"]
        Working["Working Scratchpad"]
        Episodic["Episodic Event Log"]
        Semantic["Bi-Temporal Semantic Beliefs"]
        DAG["Typed Causal DAG Edges"]
        Snaps["Branches & Immutable Snapshots"]
    end

    Facade -->|"Ingest & Reconcile"| Store
    Facade -->|"Cycle Check & explain()"| Graph["CausalGraph"]
    Facade -->|"fork / diff / merge / rollback"| Branch["BranchManager"]

    Store -->|"FTS5 BM25 + Pinned + Causal Seeds"| Scorer["HybridScorer (BM25 + TF-IDF + Optional Embedder)"]
    Graph -->|"Hop Proximity & Ancestors"| Scorer
    Scorer -->|"Deterministic Tie-Break by node_id"| Compiler["ContextCompiler (0/1 Knapsack / Greedy)"]
    Compiler -->|"Strict <= max_tokens"| Bundle["ContextBundle + ProvenanceReceipt (SHA-256)"]
```

---

## Comparison

| Capability | `episodag` | Mem0 | Graphiti | Flat Vector RAG |
| --- | --- | --- | --- | --- |
| External DB required | **None (single SQLite file)** | Vector DB / cloud | Neo4j / FalkorDB | Vector DB |
| LLM call required on every write | **No (zero API keys)** | Yes | Yes | Optional |
| Bi-temporal `as_of` time travel | **Yes (`valid_from`/`valid_to` + `recorded_at`)** | No | Yes | No |
| Cycle-enforced causal DAG & `explain()` | **Yes** | No | Partial | No |
| Deterministic token-budget compiler (`<= max_tokens`) | **Yes (0/1 knapsack + SHA-256 hash)** | Top-K only | Top-K only | Top-K only |
| Exact inclusion/eviction `ProvenanceReceipt` | **Yes** | No | No | No |
| Git-like `fork` / `diff` / `merge` / `rollback` | **Yes (with conflict detection)** | No | No | No |
| Built-in zero-dep `stdio` MCP server | **Yes (7 tools)** | Separate | Separate | No |

---

## Installation

Requires **Python 3.11+** (tested on 3.11, 3.12, and 3.13) with SQLite FTS5 enabled (bundled with standard Python builds). Zero third-party runtime dependencies.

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

### 1. Python SDK

```python
from episodag import Episodag, MergeStrategy

with Episodag("agent_memory.db") as mem:
    # Pin an operational invariant
    mem.add_belief(
        "Never execute destructive DDL on primary during incident mitigation.",
        subject="ops.policy",
        predicate="ddl_guard",
        value="read-only",
        pinned=True,
        valid_from="2026-01-01T00:00:00Z",
        recorded_at="2026-01-01T00:00:00Z",
    )

    # Record initial belief and causal incident chain
    mem.add_belief(
        "Primary DB write region is us-east-1.",
        subject="db.region",
        predicate="is",
        value="us-east-1",
        valid_from="2026-01-01T00:00:00Z",
        recorded_at="2026-01-01T00:00:00Z",
    )
    incident = mem.add_episode(
        "Observed 950ms p99 write latency on us-east-1 primary.",
        valid_from="2026-01-10T09:00:00Z",
        recorded_at="2026-01-10T09:00:00Z",
    )

    # Automatic contradiction detection closes the old belief with valid_to while keeping audit history
    current = mem.add_belief(
        "Primary DB write region is eu-central-1.",
        subject="db.region",
        predicate="is",
        value="eu-central-1",
        valid_from="2026-01-10T09:05:00Z",
        recorded_at="2026-01-10T09:05:00Z",
        derived_from=[incident.node_id],
    )

    # Bi-temporal time travel
    before = mem.list_nodes(subject="db.region", as_of="2026-01-10T08:00:00Z")
    after = mem.list_nodes(subject="db.region", as_of="2026-01-10T09:30:00Z")
    assert [n.value for n in before] == ["us-east-1"]
    assert [n.value for n in after] == ["eu-central-1"]

    # Causal explanation
    explanation = mem.explain(current.node_id)
    print(explanation.summary)

    # Deterministic token-bounded compilation with exact provenance receipt
    bundle = mem.compile(
        "primary db region latency",
        max_tokens=64,
        as_of="2026-01-10T09:30:00Z",
    )
    assert bundle.used_tokens <= 64
    print(bundle.text)
    print("Receipt hash:", bundle.receipt.determinism_hash)
    print("Evicted:", bundle.receipt.evicted_by_reason())
```

### 2. CLI Workflow

```bash
$ episodag init --db agent.db
Initialized episodag store at agent.db (schema v2, branch=main)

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
```

Available CLI commands: `init`, `ingest`, `link`, `compile`, `explain`, `branch` (`list`, `fork`, `checkout`, `snapshot`, `snapshots`, `rollback`, `delete`), `diff`, `merge`, `gc`, `stats`, `serve-mcp`, and `demo`. Every command accepts `--json` for scripting and returns non-zero exit codes on `CycleError` or `MergeConflictError`.

---

## Built-in MCP Server (`stdio`)

Mount `episodag` directly into **Claude Code**, **Cursor**, or **Codex** with zero external MCP SDK dependencies:

```json
{
  "mcpServers": {
    "episodag": {
      "command": "episodag",
      "args": ["serve-mcp", "--db", "/path/to/episodag.db"]
    }
  }
}
```

Or without global installation:

```json
{
  "mcpServers": {
    "episodag": {
      "command": "python3",
      "args": ["-m", "episodag", "serve-mcp", "--db", "/path/to/episodag.db"],
      "env": {
        "PYTHONPATH": "/path/to/episodag/src"
      }
    }
  }
}
```

### Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `memory_ingest` | Store a working, episodic, or bi-temporal semantic node with optional causal links & auto-supersession |
| `memory_link` | Add a typed edge (`caused_by`, `supports`, `contradicts`, `supersedes`, `derived_from`) with cycle enforcement |
| `memory_compile` | Deterministically compile a token-bounded context bundle + `ProvenanceReceipt` |
| `memory_explain` | Trace minimal causal chain, supporting/contradicting evidence, and supersession history |
| `memory_branch` | Execute `list`, `fork`, `checkout`, `snapshot`, `list_snapshots`, `rollback`, `merge`, or `delete` |
| `memory_diff` | Diff two branches including semantic contradiction & cycle conflict preview |
| `memory_stats` | Inspect schema version, branch count, layer distribution, edge counts, and DB size |

---

## Benchmarks (10,000 Nodes + 5,000 Causal Edges)

Reproducible on-disk SQLite WAL + FTS5 benchmark (`PYTHONPATH=src python3 benchmarks/bench_compile.py`, Python 3.13.5, SQLite 3.46.1, seed `42`, `max_tokens=512`, 100 timed queries):

| Metric | Measured Result |
| --- | --- |
| Batch ingest (10,000 nodes + FTS5 triggers) | **557.93 ms** (`17,923.5 nodes/sec`) |
| Causal DAG edge batch load (5,000 edges) | **51.87 ms** |
| Full branch `fork()` (10,000 nodes + 5,000 edges) | **199.76 ms** |
| On-disk SQLite database size (10k nodes + 10k fork) | **17.99 MB** |
| `compile()` latency — `knapsack` (p50 / p95 / p99) | **28.54 ms** / **34.91 ms** / **42.73 ms** |
| `compile()` latency — `greedy` (p50 / p95 / p99) | **26.02 ms** / **31.92 ms** / **37.56 ms** |
| Determinism verification (`determinism_hash` repeat match) | **100 / 100 identical** |
| Token ceiling invariant (`used_tokens <= 512`) | **100 / 100 passed** |

---

## Examples & Tests

```bash
# Run all 20 unit, invariant, branching, CLI, and real subprocess MCP tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run all 4 end-to-end Python examples
python3 examples/01_belief_revision_and_explain.py
python3 examples/02_speculative_branching.py
python3 examples/03_mcp_stdio_client.py
python3 examples/04_custom_embedder_hook.py
```

---

## Pluggable `Tokenizer` & `Embedder` Protocols

`episodag` ships with a fast zero-dependency subword tokenizer (`DefaultTokenizer`) and hybrid BM25 + TF-IDF scorer, while exposing minimal PEP 544 protocols for custom implementations:

```python
from collections.abc import Sequence
from episodag import Episodag

class CustomEmbedder:
    model_name = "my-embedder-v1"
    def embed(self, text: str) -> Sequence[float]:
        ...  # Vectors are cached automatically in SQLite node_embeddings

class CustomTokenizer:
    def count_tokens(self, text: str) -> int:
        ...  # e.g., wrap tiktoken or your target model's tokenizer

mem = Episodag("memory.db", tokenizer=CustomTokenizer(), embedder=CustomEmbedder())
```

---

## Verifiable Agent Stack

`episodag` is part of the **Verifiable Agent Stack** — five zero-lock-in, locally testable infrastructure primitives covering each boundary of the production agent lifecycle:

| Boundary | Repository | Description |
| --- | --- | --- |
| **Value & Web3** | [`txward`](https://github.com/luoyeETH/txward) | Deterministic x402 payment, EVM calldata & ERC-8004 policy firewall |
| **Tool Contracts** | [`mcp-ratchet`](https://github.com/luoyeETH/mcp-ratchet) | Zero-LLM CI contract lockfile, rug-pull scanner & context-tax gate for MCP servers |
| **Inference & Streaming** | [`routevcr`](https://github.com/luoyeETH/routevcr) | Single-binary Go multi-model router, budget breaker & deterministic SSE VCR proxy |
| **State & Context** | [`episodag`](https://github.com/luoyeETH/episodag) | Deterministic SQLite causal-episodic memory & token-budget context compiler (+ MCP server) |
| **Eval & Observability** | [`trajgauge`](https://github.com/luoyeETH/trajgauge) | Deterministic agent trajectory evaluator, structural divergence differ & CI profiler |

---

## License

MIT — Copyright (c) 2026 [luoyeETH](https://github.com/luoyeETH). See [LICENSE](./LICENSE).
