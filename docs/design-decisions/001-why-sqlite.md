# ADR 001: Why Single-File SQLite (WAL + FTS5) Instead of External Databases

- **Status:** Accepted
- **Date:** 2026-11-08 (revisited 2026-12-15 for `v0.4.2` positioning)
- **Applies to:** `src/episodag/storage.py`

---

## Context

`episodag` exists to give AI coding agents (Claude Code, Codex, Cursor, and custom local agents) **persistent, cross-model, auditable memory** on a developer's machine.

Most agent memory frameworks push users immediately into running external infrastructure:
- A cloud SaaS memory API (vendor lock-in, privacy exposure, recurring billing, offline failure), or
- A Docker Compose stack combining PostgreSQL/pgvector, Neo4j/FalkorDB, and a vector database (high setup friction, broken local portability, non-deterministic network dependencies).

If mounting persistent memory into Claude Code or Codex requires spinning up Docker containers, provisioning API keys, and administering multiple databases, developers will fall back to ad-hoc `MEMORY.md` files.

## Decision

Use **a single local SQLite file** accessed via Python's built-in `sqlite3` module, configured with **WAL mode** and an **external-content FTS5 virtual table** (`nodes_fts`) maintained by SQLite triggers, with zero third-party runtime dependencies.

Specifically:
- `PRAGMA journal_mode = WAL` + `PRAGMA busy_timeout = 5000` allow concurrent readers (e.g., an agent compiling context while a CLI/dashboard inspects stats) and safe serialized writes across multiple MCP client processes pointing at the same `.db` file.
- `PRAGMA foreign_keys = ON` enforces referential integrity across `branches`, `nodes`, `edges`, and `snapshots`.
- Explicit transaction management (`BEGIN` / `SAVEPOINT` / `COMMIT` / `ROLLBACK`) ensures compound operations—such as inserting a belief, adding causal links, detecting contradictions, closing superseded `valid_to` timestamps, or rolling back a branch—succeed or fail atomically.
- Versioned schema migrations (`schema_migrations` table, currently `SCHEMA_VERSION = 2`) guarantee safe forward upgrades across releases.
- Optional embedding vectors (when a user plugs in an `Embedder`) are cached right inside the same file (`node_embeddings`), avoiding a second storage engine.

## Alternatives Considered

| Option | Why Not Chosen |
| --- | --- |
| **PostgreSQL + `pgvector`** | Requires a running daemon, credentials, and external driver (`psycopg`). Kills zero-setup local portability and complicates cross-agent sharing via a simple file path. |
| **Neo4j / FalkorDB** | Purpose-built for billion-edge graph traversals, but heavyweight for personal/project agent memory (1k–100k nodes) and adds JVM/Docker operational overhead. |
| **Dedicated Vector DB (Qdrant / Milvus / Chroma)** | Treats memory as flat semantic chunks, making bi-temporal SQL queries, foreign-key causal integrity, atomic branch rollbacks, and exact eviction auditing awkward or impossible without a second relational store. |
| **Plain Markdown / JSONL files** | Easy to inspect, but lacks ACID transactions across concurrent MCP processes, indexed bi-temporal range queries, FTS5 BM25 ranking, and referential integrity for causal graphs. |

## Consequences

### Positive
- **Zero-install friction**: `episodag` runs on any machine with Python 3.11+—no Docker, no background daemons, no API keys.
- **Trivial portability & Git-friendly backup**: Copying, backing up, or transferring an agent's complete memory is copying one file (or exporting deterministic SQLite snapshots).
- **Strong local performance**: Verified on-disk benchmark (`benchmarks/bench_compile.py`) achieves **~17,900 nodes/sec** batch ingest, **~28.5 ms p50 / ~34.9 ms p95** compile latency at 10,000 nodes + 5,000 causal edges, and **~18 MB** disk footprint (including a full 10k-node fork).
- **Atomic invariants**: Cycle detection, belief supersession, and branch rollbacks execute inside a single ACID boundary.

### Trade-Offs & Boundaries
- **Single-writer concurrency**: SQLite WAL serializes concurrent writers. This is ideal for a developer running 1–4 local agents (Claude Code + Codex + Cursor), but **not** suited for high-QPS multi-tenant cloud services.
- **Default FTS5 CJK limitation**: SQLite's built-in `porter unicode61` tokenizer does not segment Chinese/Japanese/Korean text out of the box (tracked as a `v0.5.0` fix in `docs/limitations.md` and `docs/roadmap.md`).
- **No built-in ANN index**: Cosine search over cached `node_embeddings` scans candidates in Python. At local agent memory scale (up to tens of thousands of nodes filtered by branch/scope/recency), this is fast; million-scale vector search is explicitly out of scope.
