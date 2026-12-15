# Benchmarks & Memory Evaluation

`episodag` separates evaluation into two complementary suites:

1. **Systems & Determinism Benchmark (Shipped in `v0.4.2`)**: Measures ingestion throughput, causal graph load time, branch fork latency, on-disk SQLite footprint, compilation latency percentiles (`p50`/`p95`/`p99`), token-ceiling enforcement, and byte-level `determinism_hash` stability at 10,000 nodes.
2. **Memory Quality & Retrieval Benchmark (Planned for `v0.5.0`)**: Measures retrieval accuracy, temporal precision, contradiction handling, and token efficiency against transparent baselines on coding-agent scenarios and public memory benchmarks.

> **Transparency principle:** Reproducible numbers matter more than cherry-picked wins. Every benchmark script lives in `benchmarks/`, runs from a single command with fixed random seeds, and publishes metrics openly—including scenarios where `episodag` loses to embedding-heavy or LLM-augmented baselines.

---

## 1. Current Systems Benchmark (`v0.4.2`)

### Reproduce Locally

```bash
PYTHONPATH=src python3 benchmarks/bench_compile.py
# Or emit machine-readable JSON:
PYTHONPATH=src python3 benchmarks/bench_compile.py --json
```

### Verified Baseline Results

- **Environment:** Python 3.13.5, SQLite 3.46.1, on-disk WAL + FTS5 temp store
- **Workload:** `10,000` mixed nodes (`working`, `episodic`, `semantic`, plus `8` pinned invariants), `5,000` acyclic causal DAG edges, `seed=42`, `max_tokens=512`, `100` timed compile queries after 5 warmup queries

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Batch ingest (`10,000` nodes + FTS5 triggers) | **557.93 ms** | `17,923.5 nodes/sec` inside one transaction |
| Causal DAG edge batch load (`5,000` edges) | **51.87 ms** | Acyclic `caused_by` / `derived_from` / `supports` |
| Full branch `fork()` (`10,000` nodes + `5,000` edges) | **199.76 ms** | Full isolated branch copy in SQLite |
| On-disk SQLite DB size (`10k` main + `10k` fork) | **17.99 MB** | Includes FTS5 index and all composite indexes |
| `compile()` latency — `knapsack` (`p50` / `p95` / `p99`) | **28.54 ms** / **34.91 ms** / **42.73 ms** | Exact 0/1 DP + batch causal lookup |
| `compile()` latency — `greedy` (`p50` / `p95` / `p99`) | **26.02 ms** / **31.92 ms** / **37.56 ms** | Score-ordered packing |
| Determinism check (`determinism_hash` + `bundle.text`) | **100 / 100 identical** | Repeat compile under same `as_of` |
| Content-token ceiling invariant (`used_tokens <= 512`) | **100 / 100 passed** | Content tokens only in `v0.4.2` (see [ADR 003](../design-decisions/003-token-budget-strategy.md)) |

### What This Benchmark Does *Not* Measure Yet

- It does **not** measure rendered-text token compliance (`tokenizer.count_tokens(bundle.text) <= max_tokens`), which is scheduled for `v0.5.0`.
- It does **not** measure retrieval quality (`Recall@K`, `Precision@K`, temporal/contradiction accuracy).

---

## 2. Planned Memory Quality Evaluation Suite (`v0.5.0`)

To validate that causal-episodic structure and bi-temporal supersession actually improve agent context quality under fixed token budgets, `v0.5.0` adds `benchmarks/eval_memory.py` covering eight metrics:

### Evaluation Metrics

| Metric | What It Verifies |
| --- | --- |
| **Recall@K** | Fraction of ground-truth required memories retrieved within top-K / compiled bundle |
| **Precision@K** | Fraction of retrieved memories that are actually relevant (penalizes noisy context bloat) |
| **Temporal Accuracy** | Ability to return the *current* fact for present queries and the *historical* fact for `as_of` queries without bleeding superseded state |
| **Contradiction Accuracy** | Ability to suppress outdated beliefs once superseded while keeping scoped exceptions intact |
| **Token Efficiency** | Ground-truth facts recovered per 1,000 rendered tokens under tight budgets (`256`, `512`, `1024`, `2048`) |
| **Determinism** | Rate of identical compiled outputs and `determinism_hash` across repeated runs |
| **P95 Latency** | End-to-end retrieval + compilation p95 latency at 1k / 10k / 50k memories |
| **Memory Footprint** | Peak RSS memory and on-disk SQLite database size |

### Datasets

1. **Coding-Agent Continuity Suite (Bundled, Zero-Download, Deterministic)**:
   - Architecture decision chains (`why SQLite over PostgreSQL`, failed caching attempts, bug root-cause chains).
   - Evolving user preferences & project exceptions (the Jan–Sep Python/Go timeline).
   - Cross-session Claude Code → Codex handoff tasks with tight token budgets (`256`–`1024` tokens).
   - Bilingual English + Chinese/CJK + code + JSON edge cases.
2. **Public Memory Benchmarks (Optional Download Adapters)**:
   - **LongMemEval** adapter (multi-session knowledge updates, temporal reasoning, abstention).
   - **LoCoMo** adapter (long-horizon conversational episodic recall).

### Comparison Baselines

| System | Mode | Local / Zero-API Reproducible? |
| --- | --- | --- |
| **Direct History Concatenation** | Most-recent turns truncated to token budget | Yes (built-in baseline) |
| **Raw SQLite FTS5** | Plain BM25 top-K without causal DAG or supersession | Yes (built-in baseline) |
| **Flat Vector Retrieval** | Dense cosine top-K without bi-temporal filtering | Yes (via pluggable local embedder) |
| **`episodag` (stdlib core)** | BM25 + TF-IDF + Causal DAG + Bi-Temporal + Knapsack | Yes (zero dependencies) |
| **`episodag` (+ optional `Embedder`)** | Hybrid lexical + cached embeddings + Causal DAG + Knapsack | Yes (optional adapter) |
| **Mem0 / Zep (Graphiti)** | External reference comparison (optional harness, requires external services/API keys) | Optional external runner |

Results and exact command invocations will be published directly under `docs/benchmarks/` as each evaluation milestone lands in `v0.5.0`.
