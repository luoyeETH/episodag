# Known Limitations & Explicit Non-Goals

Engineering credibility depends on being transparent about what a system **cannot** do today, where it underperforms, and which trade-offs are intentional. This document catalogs the real, code-verified limitations of `episodag v0.7.0` alongside features we deliberately choose **not** to build.

---

## 1. Current Limitations (`v0.7.0`)

*(Resolved in `v0.5.0`: post-render strict token budgets, CJK FTS5 + TF-IDF indexing, query-level `explain`, and reproducible local memory quality benchmarks. Resolved in `v0.6.0`: first-class `checkpoint` / `handoff` / `resume`, streamlined `remember` / `recall` / `forget` / `history` / `explain` MCP & CLI tools, and live Claude Code → Codex handoff demo. Resolved in `v0.7.0`: Schema v5 4-level hierarchical scopes with `SCOPE_OVERRIDDEN` precedence, source-trust anti-poisoning guardrails (`TRUST_BLOCKED`), `verify()` / `conflicts()`, and pluggable offline `MemoryExtractor` plugins.)*

| Area | Current Behavior in `v0.7.0` | Impact | Planned Mitigation |
| --- | --- | --- | --- |
| **Pure-Lexical Default Recall** | Without a user-supplied `Embedder`, retrieval relies on BM25 + TF-IDF + causal proximity. | Fails when a query uses pure paraphrases or synonyms with zero lexical overlap and no causal link to the target memory. | **Intentional core trade-off**: Core stays zero-dep and offline-first; plug in any local or remote `Embedder` via the `Embedder` protocol (vectors auto-cache in SQLite). |
| **Estimated vs. Exact Tokenizer Without `tiktoken`** | `DefaultTokenizer` uses calibrated pure-stdlib heuristics (`mode="estimated"`) for English, CJK, code, JSON, and Emoji. | Exact BPE token counts for a specific model (GPT-4o / Claude) can differ by ~5–15% unless an exact tokenizer is plugged in. | **Resolved via optional adapter**: Pass `TiktokenTokenizer` (`pip install 'episodag[tiktoken]'`) or any custom `Tokenizer` (`CallableTokenizer`) for model-exact counting. |
| **Heuristic Contradiction Detection** | `beliefs_contradict()` in `graph.py` detects structured `(subject, predicate, value)` mismatches within the same `(scope, scope_id)` and English antonym/negation flips. | Free-form prose contradictions without matching `subject`/`predicate` (or non-English negation) are not auto-superseded. | **Intentional core trade-off**: Keep deterministic structured reconciliation in core; attach optional LLM-backed `MemoryExtractor` via `CallableExtractor` while trust guardrails protect `explicit_user_statement` rules. |
| **No Visual Web Dashboard Yet** | All inspection runs through CLI (`explain`, `history`, `conflicts`, `diff`, `stats`), Python SDK, and MCP tools. | Developers exploring large causal graphs or conflict queues rely on terminal/JSON views rather than an interactive graph canvas. | **Next in `v0.8.0`**: Local-only browser UI (`episodag dashboard`) with Knowledge Graph, Timeline, Branch diff, Playground, and Conflicts queue. |
| **Full-Copy Branching & Snapshots** | `fork()` and `snapshot()` copy all rows of the source branch in SQLite (`O(N)` per fork/snapshot) rather than using copy-on-write Merkle pages. | Fast at personal/project scale (~200 ms for 10,000 nodes), but creating hundreds of forks/snapshots on large stores grows disk usage linearly. | **Acceptable for local-first scale** (`1k`–`100k` nodes); `gc --vacuum` reclaims pruned data. Structural CoW deduplication may be evaluated post-`v0.9.0` if real workloads demand it. |
| **Single-Writer SQLite Concurrency** | SQLite WAL allows concurrent readers but serializes writers (`busy_timeout = 5000` ms). | Works smoothly for 1–4 local agents (Claude Code, Codex, Cursor) sharing one DB, but will contend under high-QPS multi-process write bursts. | **Intentional architectural boundary**: See [ADR 001](./design-decisions/001-why-sqlite.md). |
| **No External Cloud Baseline Runs in CI** | `benchmarks/eval_memory.py` compares against local zero-API baselines (`concat_recent`, `sqlite_fts5`, `flat_vector`) and includes loaders for `LongMemEval`/`LoCoMo`. | Live scores against Mem0 / Zep / Graphiti require external services and API keys and are not auto-run in CI. | **Transparent trade-off**: Opt-in external harnesses welcome under `benchmarks/external/`; local metrics stay 100% reproducible. |

---

## 2. Explicit Non-Goals (What We Will Not Build)

To keep `episodag` sharp, lightweight, and faithful to **local-first, model-agnostic, Git-for-AI-memory** principles, the following are explicitly **out of scope**:

- **No native iOS / mobile client**: `episodag` is developer and agent infrastructure (CLI, Python SDK, MCP Server, and an eventual local browser dashboard).
- **No custom or hosted LLM**: Memory infrastructure must remain completely model-agnostic; core operations must always work offline with zero model dependencies.
- **No custom vector database engine**: `episodag` stores optional cached embeddings in SQLite and delegates specialized billion-scale ANN workloads to dedicated vector databases.
- **No cloud SaaS subscription or mandatory hosted sync**: Your memory belongs on your local disk as a portable SQLite file; any future backup/sync (`v0.9.0`) will be portable and user-controlled.
- **No multi-tenant RBAC / enterprise permission system**: Designed for individual developers and local agent workflows, not centralized multi-organization governance.
- **No complex distributed consensus architecture**: No Raft clusters, sharded brokers, or multi-region replication daemons.
- **No full-featured AI chat client**: `episodag` plugs *into* Claude Code, Codex, Cursor, and custom agents via MCP—it does not try to replace them.
