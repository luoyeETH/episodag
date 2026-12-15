# Benchmarks & Memory Evaluation

`episodag` ships two reproducible, zero-API benchmark suites under `benchmarks/`:

1. **Memory Quality & Retrieval Benchmark (`benchmarks/eval_memory.py`, shipped in `v0.5.0`)**: Compares `episodag` against transparent local baselines (`concat_recent`, raw `sqlite_fts5`, `flat_vector`) under identical **strict post-render token ceilings** across 8 metrics (`Recall@K`, `Precision@K`, `Temporal Accuracy`, `Contradiction Accuracy`, `Token Efficiency`, `Determinism`, `P95 Latency`, and `Memory Footprint`).
2. **Systems Scale & Determinism Benchmark (`benchmarks/bench_compile.py`)**: Measures 10,000-node ingestion, 5,000-edge causal DAG loading, full branch `fork()`, on-disk SQLite footprint, compile latency percentiles (`p50`/`p95`/`p99`), byte-level `determinism_hash` stability, and `100/100` strict post-render token compliance.

> **Transparency principle:** Reproducible numbers matter more than cherry-picked wins. Every benchmark runs locally from a single command with fixed random seeds and publishes both wins and losses openly (for instance, raw `sqlite_fts5` is faster at `2.65 ms` p95 because it skips causal traversal, bi-temporal filtering, and knapsack packing, while scoring `0.0%` on temporal and contradiction accuracy).

---

## 1. Memory Quality Evaluation (`v0.5.0`)

### Reproduce Locally

```bash
# Run bundled bilingual coding-agent continuity benchmark (204 nodes, 20 queries)
PYTHONPATH=src python3 benchmarks/eval_memory.py

# Machine-readable JSON output
PYTHONPATH=src python3 benchmarks/eval_memory.py --json

# Run against external public datasets (LongMemEval / LoCoMo JSON files)
PYTHONPATH=src python3 benchmarks/eval_memory.py --dataset longmemeval --data-path /path/to/longmemeval.json
PYTHONPATH=src python3 benchmarks/eval_memory.py --dataset locomo --data-path /path/to/locomo10.json
```

### Verified Baseline Results (`coding-agent-continuity-v1`)

- **Environment:** Python 3.13.5, SQLite 3.46.1, `DefaultTokenizer`, strict rendered-text budget verification on every method
- **Dataset:** `benchmarks/datasets/coding_continuity.json` (`24` structured scenario memories + `180` deterministic distractor episodes = `204` nodes, `20` queries spanning causal rationale, bi-temporal `as_of`, belief supersession/contradictions, Chinese/CJK queries, tight budgets, and Claude Code → Codex handoff)
- **Footprint:** `66.2 ms` ingest, `260.0 KB` SQLite DB, `0.59 MB` peak Python heap (`tracemalloc`)

| Method | Recall@K | Prec@K | Temporal Acc | Contradiction Acc | Causal Recall | CJK Recall | Gold / 1k Tokens | Determinism | Budget OK | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `concat_recent` | 5.8% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.67 | 20/20 | 20/20 | 44.41 |
| `sqlite_fts5` | 87.5% | 29.8% | 0.0% | 0.0% | 66.7% | 83.3% | 5.80 | 20/20 | 20/20 | **2.65** |
| `flat_vector` | 87.5% | 24.4% | 0.0% | 0.0% | 66.7% | 83.3% | 5.31 | 20/20 | 20/20 | 59.29 |
| `episodag_greedy` | **97.5%** | **33.8%** | **100.0%** | **90.0%** | **83.3%** | **100.0%** | **6.65** | 20/20 | 20/20 | 17.77 |
| `episodag_knapsack` | **97.5%** | 33.3% | **100.0%** | **90.0%** | **83.3%** | **100.0%** | 6.59 | 20/20 | 20/20 | 22.00 |

### Key Observations

1. **Temporal & Contradiction Accuracy**: Raw `sqlite_fts5` and `flat_vector` achieve high raw recall (`87.5%`) yet score **`0.0%`** on both temporal time-travel and contradiction accuracy because they return superseded beliefs (`MySQL`, `PostgreSQL`, `HS256`, `us-east-1`) alongside current facts. `episodag` achieves **`100.0%`** temporal accuracy and **`90.0%`** contradiction accuracy while keeping full audit history.
2. **Where Baselines Win**: Raw `sqlite_fts5` is ~7–8x lower latency (`2.65 ms` vs `17.8–22.0 ms`) because it runs a single SQLite lookup without causal expansion, scoring decomposition, or 0/1 knapsack packing.
3. **Why Scoring Benchmarks Matter**: Building this benchmark directly exposed two real defects in `v0.4.2` (over-aggressive `0.05` temporal decay floor and fast-saturating BM25 scaling); fixing them lifted `episodag_knapsack` `Recall@K` from `56.7%` → **`97.5%`** and `Contradiction Accuracy` from `20.0%` → **`90.0%`**.

---

## 2. Systems Scale Benchmark (`10,000` Nodes + `5,000` Causal Edges)

### Reproduce Locally

```bash
PYTHONPATH=src python3 benchmarks/bench_compile.py
# Or emit JSON:
PYTHONPATH=src python3 benchmarks/bench_compile.py --json
```

### Verified `v0.5.0` Results (Strict Rendered-Text Budget Mode)

- **Environment:** Python 3.13.5, SQLite 3.46.1, on-disk WAL + FTS5 Schema v3
- **Workload:** `10,000` mixed nodes (`working`, `episodic`, `semantic`, plus `8` pinned invariants), `5,000` acyclic causal DAG edges, `seed=42`, `max_tokens=512`, `budget_mode="exact"`, `100` timed queries after 5 warmup queries

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Batch ingest (`10,000` nodes + FTS5 triggers) | **827.23 ms** | `12,088.5 nodes/sec` inside one transaction |
| Causal DAG edge batch load (`5,000` edges) | **70.33 ms** | Acyclic `caused_by` / `derived_from` / `supports` |
| Full branch `fork()` (`10,000` nodes + `5,000` edges) | **200.21 ms** | Full isolated branch copy in SQLite |
| On-disk SQLite DB size (`10k` main + `10k` fork) | **18.03 MB** | Includes Schema v3 FTS5 + all composite indexes |
| `compile()` latency — `knapsack` (`p50` / `p95` / `p99`) | **35.91 ms** / **45.68 ms** / **53.51 ms** | Exact 0/1 DP + post-render recount + batch causal lookup |
| `compile()` latency — `greedy` (`p50` / `p95` / `p99`) | **35.65 ms** / **44.52 ms** / **46.97 ms** | Score-ordered packing + post-render recount |
| Determinism check (`determinism_hash` + `bundle.text`) | **100 / 100 identical** | Repeat compile under same `as_of` |
| Strict post-render budget (`count_tokens(bundle.text) <= 512`) | **100 / 100 passed** | Verified independently on final rendered text |

---

## 3. External Baselines (Mem0 / Zep / Graphiti)

Comparing against cloud- or daemon-backed systems (Mem0, Zep/Graphiti) requires external API keys and services and is therefore kept out of the zero-dependency CI runner. Contributions adding opt-in external comparison runners under `benchmarks/external/` are welcome, provided they enforce the same rendered token budget and publish raw JSON outputs.
